"""Document & Planar Shape Perspective Rectification via DLT Homography.

Pipeline:
1. Gaussian denoising & adaptive Canny edge extraction + morphological closing.
2. Largest convex quadrilateral detection (approxPolyDP with minAreaRect fallback).
3. Canonical clockwise corner ordering [TL, TR, BR, BL] & 3x3 Homography matrix H.
4. Bicubic perspective warp onto metric document canvas.
5. Radiometric shadow elimination via morphological background division & optional B&W scan.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # Top-left: smallest x + y
    rect[2] = pts[np.argmax(s)]      # Bottom-right: largest x + y
    rect[1] = pts[np.argmin(diff)]   # Top-right: smallest y - x
    rect[3] = pts[np.argmax(diff)]   # Bottom-left: largest y - x
    return rect


def _detect_document_quad(
    gray: np.ndarray, canny_low: int, canny_high: int
) -> tuple[np.ndarray, np.ndarray, str]:
    """Detect the dominant document quadrilateral from edges and contours."""
    h, w = gray.shape[:2]
    img_area = float(h * w)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)

    # Close small gaps in border edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Pass 1: Direct polygonal approximation on largest contours
    for cnt in contours[:8]:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.08:
            break
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps_factor in (0.018, 0.025, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_quad_points(approx.reshape(4, 2)), closed, "approxPolyDP"

    # Pass 2: Otsu brightness segmentation fallback (great for light paper on dark desk)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cnts2, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts2 = sorted(cnts2, key=cv2.contourArea, reverse=True)
    for cnt in cnts2[:5]:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.08 or area > img_area * 0.96:
            continue
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
        if len(approx) == 4:
            return order_quad_points(approx.reshape(4, 2)), closed, "Otsu+PolyDP"
        box = cv2.boxPoints(cv2.minAreaRect(hull))
        return order_quad_points(box), closed, "minAreaRect"

    # Safe default fallback: 10% inset frame so user can drag corners immediately
    fallback = np.array(
        [[w * 0.12, h * 0.12], [w * 0.88, h * 0.12], [w * 0.88, h * 0.88], [w * 0.12, h * 0.88]],
        dtype=np.float32,
    )
    return fallback, closed, "fallback_inset"


def remove_document_shadow(bgr: np.ndarray) -> np.ndarray:
    """Eliminate uneven illumination gradients via morphological background division."""
    planes = cv2.split(bgr)
    result_planes = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    for plane in planes:
        dilated = cv2.dilate(plane, kernel)
        bg = cv2.medianBlur(dilated, 21)
        # Radiometric ratio: normalized_reflectance = (I / I_bg) * 255
        ratio = (plane.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0
        result_planes.append(np.clip(ratio, 0, 255).astype(np.uint8))
    return cv2.merge(result_planes)


def run_document_rectify(image: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("document-rectify")
    work = resize_max_dim(image, 1200)
    h, w = work.shape[:2]

    canny_low = int(params.get("canny_low", 50))
    canny_high = int(params.get("canny_high", 150))
    enhance_mode = str(params.get("enhance_mode", "de_shadow"))
    crop_margin = int(params.get("auto_crop_margin", 4))
    manual_corners = params.get("manual_corners")

    # Stage 1: Grayscale & Edge Map
    with ctx.stage() as t1:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        auto_quad, edge_map, detect_method = _detect_document_quad(gray, canny_low, canny_high)

    edge_vis = cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)
    ctx.add_step(
        "edges",
        "1. Canny 边缘与形态学闭运算",
        f"高斯降噪后提取边缘（阈值 {canny_low}/{canny_high}），闭运算连接断裂轮廓。",
        edge_vis,
        t1["ms"],
    )

    # Stage 2: Corner Localization (Auto or User-Dragged Override)
    with ctx.stage() as t2:
        if isinstance(manual_corners, list) and len(manual_corners) == 4:
            pts = np.array([[float(p[0]) * w, float(p[1]) * h] for p in manual_corners], dtype=np.float32)
            quad = order_quad_points(pts)
            detect_method = "manual_override"
        else:
            quad = auto_quad

        overlay = work.copy()
        poly = quad.astype(np.int32).reshape((-1, 1, 2))
        # Semi-transparent highlight of detected document region
        mask_vis = overlay.copy()
        cv2.fillPoly(mask_vis, [poly], (212, 182, 6))
        overlay = cv2.addWeighted(mask_vis, 0.22, overlay, 0.78, 0)
        cv2.polylines(overlay, [poly], True, (230, 210, 20), 3, cv2.LINE_AA)
        labels = ["TL", "TR", "BR", "BL"]
        colors = [(60, 220, 255), (80, 235, 130), (80, 145, 255), (225, 110, 255)]
        for idx, (pt, lbl, col) in enumerate(zip(quad, labels, colors)):
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(overlay, (px, py), 10, col, -1, cv2.LINE_AA)
            cv2.circle(overlay, (px, py), 12, (15, 20, 30), 2, cv2.LINE_AA)
            cv2.putText(overlay, f"{idx + 1}:{lbl}", (px + 14, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

    ctx.add_step(
        "quad_detect",
        "2. 四角点定位与排序",
        f"使用 {detect_method} 定位有序四角点 [TL, TR, BR, BL]，支持在交互画布上手动微调。",
        overlay,
        t2["ms"],
    )

    # Stage 3: Compute Homography & Warp Perspective
    with ctx.stage() as t3:
        tl, tr, br, bl = quad
        width_top = float(np.linalg.norm(tr - tl))
        width_bot = float(np.linalg.norm(br - bl))
        max_w = max(64, int(round(max(width_top, width_bot))))

        height_left = float(np.linalg.norm(bl - tl))
        height_right = float(np.linalg.norm(br - tr))
        max_h = max(64, int(round(max(height_left, height_right))))

        dst_quad = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(quad, dst_quad)
        warped = cv2.warpPerspective(work, H, (max_w, max_h), flags=cv2.INTER_CUBIC)
        if crop_margin > 0 and max_w > crop_margin * 4 and max_h > crop_margin * 4:
            warped = warped[crop_margin:-crop_margin, crop_margin:-crop_margin]

    ctx.add_step(
        "rectify",
        "3. 单应矩阵透视矫正",
        f"通过 DLT 求解 3×3 单应性矩阵 H，双三次插值重建 {warped.shape[1]}×{warped.shape[0]} 正视图。",
        warped,
        t3["ms"],
    )

    # Stage 4: Radiometric Shadow Removal / Document Scan Enhancement
    with ctx.stage() as t4:
        if enhance_mode == "de_shadow":
            final_img = remove_document_shadow(warped)
            enh_desc = "形态学闭运算估计背景光照场，执行光照除法消除不均匀阴影。"
        elif enhance_mode == "scan_bw":
            clean = remove_document_shadow(warped)
            g_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
            bw = cv2.adaptiveThreshold(
                g_clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
            )
            final_img = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            enh_desc = "去阴影后执行局部高斯自适应二值化，输出高对比度黑白扫描件。"
        else:
            final_img = warped.copy()
            enh_desc = "保持原始透视矫正色彩，未启用光照/二值增强。"

    ctx.add_step("enhance", "4. 光照均衡与扫描件增强", enh_desc, final_img, t4["ms"])

    norm_corners = [[round(float(p[0]) / w, 4), round(float(p[1]) / h, 4)] for p in quad]
    quad_area_ratio = round(float(cv2.contourArea(quad)) / float(w * h) * 100.0, 1)
    aspect_ratio = round(warped.shape[1] / max(1, warped.shape[0]), 3)

    return ctx.finalize(
        summary=f"成功完成透视矫正（定位策略：{detect_method}），输出尺寸 {final_img.shape[1]}×{final_img.shape[0]}。",
        output_image=final_img,
        input_preview=work,
        verdict=VerdictInfo(
            label="RECTIFIED",
            level="success",
            detail=f"检测模式: {detect_method} · 有效纸张占比 {quad_area_ratio}%",
        ),
        metrics=[
            MetricItem(key="method", label="角点定位策略", value=detect_method, highlight="info"),
            MetricItem(key="out_size", label="矫正输出分辨率", value=f"{final_img.shape[1]}×{final_img.shape[0]}", unit="px"),
            MetricItem(key="area_ratio", label="文档面积占比", value=f"{quad_area_ratio}", unit="%"),
            MetricItem(key="aspect", label="估算宽高比", value=f"{aspect_ratio}"),
        ],
        extra={
            "corners": norm_corners,
            "homography_matrix": [[round(float(v), 5) for v in row] for row in H.tolist()],
        },
    )
