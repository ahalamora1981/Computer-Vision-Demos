"""Industrial Visual Inspection (AOI) via Alignment, Radiometric Norm & SSIM Diff.

Pipeline:
1. Geometric alignment of inspected sample to golden template (ORB + RANSAC, optional ECC sub-pixel refine).
2. Overlap-masked radiometric mean/std illumination normalization.
3. Hybrid structural dissimilarity (1 - SSIM) + weighted absolute residual heatmap.
4. Adaptive thresholding + morphological opening/closing + connected-component defect metrology.
5. PASS / NG automated quality decision & itemized defect table.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def _align_to_template(
    golden: np.ndarray, sample: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Align inspected image onto golden coordinate system, returning (aligned, valid_mask, dx, dy, angle_deg)."""
    h, w = golden.shape[:2]
    sample_rs = cv2.resize(sample, (w, h), interpolation=cv2.INTER_AREA) if sample.shape[:2] != (h, w) else sample.copy()
    if method == "none":
        return sample_rs, np.full((h, w), 255, dtype=np.uint8), 0.0, 0.0, 0.0

    g_gold = cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY)
    g_samp = cv2.cvtColor(sample_rs, cv2.COLOR_BGR2GRAY)

    # Step A: ORB + RANSAC rigid/affine or homography coarse alignment
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(g_samp, None)
    kp2, des2 = orb.detectAndCompute(g_gold, None)

    M_affine = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:300]
        if len(matches) >= 6:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            est, _ = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if est is not None:
                M_affine = est.astype(np.float32)

    # Step B: Optional ECC sub-pixel refinement
    if method == "homography_ecc":
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
            _, M_affine = cv2.findTransformECC(
                g_gold, g_samp, M_affine, cv2.MOTION_EUCLIDEAN, criteria, None, 3
            )
        except cv2.error:
            pass

    aligned = cv2.warpAffine(sample_rs, M_affine, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    valid_mask = cv2.warpAffine(np.full((h, w), 255, dtype=np.uint8), M_affine, (w, h), flags=cv2.INTER_NEAREST)
    # Erode border slightly to suppress interpolation edge artifacts
    valid_mask = cv2.erode(valid_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))

    angle_deg = math.degrees(math.atan2(float(M_affine[1, 0]), float(M_affine[0, 0])))
    dx, dy = float(M_affine[0, 2]), float(M_affine[1, 2])
    return aligned, valid_mask, dx, dy, angle_deg


def run_defect_inspect(golden_img: np.ndarray, sample_img: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("defect-inspect")
    golden = resize_max_dim(golden_img, 960)

    align_method = str(params.get("align_method", "homography"))
    sensitivity = float(params.get("sensitivity", 0.55))
    min_defect_area = int(params.get("min_defect_area", 80))
    morph_kernel = int(params.get("morph_kernel", 5))
    if morph_kernel % 2 == 0:
        morph_kernel += 1
    ng_area_threshold = int(params.get("ng_area_threshold", 120))

    # Stage 1: Geometric Alignment
    with ctx.stage() as t1:
        aligned, valid_mask, dx, dy, angle_deg = _align_to_template(golden, sample_img, align_method)
        # Red-Cyan anaglyph overlap visualization to inspect alignment precision
        align_vis = np.zeros_like(golden)
        align_vis[:, :, 2] = cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY)
        align_vis[:, :, 1] = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        align_vis[:, :, 0] = align_vis[:, :, 1]

    ctx.add_step(
        "alignment",
        "1. 几何模板配准（红青叠合检验）",
        f"采用 {align_method} 消除产线偏移（补偿 Δx={dx:.1f}px, Δy={dy:.1f}px, Δθ={angle_deg:.2f}°），边缘无重影即对齐精准。",
        align_vis,
        t1["ms"],
    )

    # Stage 2: Illumination Normalization + SSIM & Residual Diff Map
    with ctx.stage() as t2:
        g_gold = cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_alig = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Match illumination statistics inside valid overlap mask
        m_bool = valid_mask > 0
        if np.any(m_bool):
            mu_g, sd_g = float(g_gold[m_bool].mean()), float(g_gold[m_bool].std()) + 1e-5
            mu_a, sd_a = float(g_alig[m_bool].mean()), float(g_alig[m_bool].std()) + 1e-5
            g_alig_norm = np.clip((g_alig - mu_a) * (sd_g / sd_a) + mu_g, 0, 255)
        else:
            g_alig_norm = g_alig

        # Light blur to absorb sub-pixel resampling jitter
        b_gold = cv2.GaussianBlur(g_gold, (3, 3), 0.8).astype(np.uint8)
        b_alig = cv2.GaussianBlur(g_alig_norm, (3, 3), 0.8).astype(np.uint8)

        ssim_score, ssim_map = ssim(b_gold, b_alig, full=True, data_range=255)
        ssim_err = np.clip((1.0 - ssim_map) * 255.0, 0, 255).astype(np.float32)
        abs_diff = cv2.absdiff(b_gold, b_alig).astype(np.float32)

        # Color channel diff catches solder-mask/gold-pad defects even when luminance is similar
        col_diff = np.max(cv2.absdiff(golden, aligned), axis=2).astype(np.float32)

        fused_err = 0.55 * ssim_err + 0.25 * abs_diff + 0.20 * col_diff
        fused_err[~m_bool] = 0.0
        err_u8 = np.clip(fused_err * 1.4, 0, 255).astype(np.uint8)
        err_heat = cv2.applyColorMap(err_u8, cv2.COLORMAP_INFERNO)

    ctx.add_step(
        "diff_ssim",
        "2. 光照归一化与 SSIM 结构差异图",
        f"融合 (1 - SSIM) 结构误差与多通道差分（全局 SSIM = {ssim_score:.4f}），高亮异常瑕疵能量。",
        err_heat,
        t2["ms"],
    )

    # Stage 3: Morphological Filtering & Connected-Component Metrology
    with ctx.stage() as t3:
        # Higher sensitivity -> lower threshold
        thresh_val = int(np.clip(115 - sensitivity * 80, 22, 120))
        _, raw_mask = cv2.threshold(err_u8, thresh_val, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, k)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)

        defects: list[dict[str, Any]] = []
        annotated = aligned.copy()
        total_defect_area = 0

        # Highlight defect mask tint
        red_tint = annotated.copy()
        red_tint[clean_mask > 0] = (50, 50, 245)
        annotated = cv2.addWeighted(red_tint, 0.38, annotated, 0.62, 0)

        defect_idx = 0
        for cid in range(1, num_labels):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_defect_area:
                continue
            defect_idx += 1
            total_defect_area += area
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[cid][0]), float(centroids[cid][1])

            aspect = max(bw, bh) / max(1, min(bw, bh))
            kind = "划痕 / 断线" if aspect >= 2.6 else ("缺失 / 孔洞" if area >= 350 else "污渍 / 异物")
            defects.append(
                {
                    "id": f"D{defect_idx}",
                    "kind": kind,
                    "area_px": area,
                    "bbox": [x, y, bw, bh],
                    "center": [round(cx, 1), round(cy, 1)],
                }
            )
            cv2.rectangle(annotated, (x - 4, y - 4), (x + bw + 4, y + bh + 4), (60, 70, 255), 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"D{defect_idx} ({area}px)",
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (85, 225, 255),
                2,
                cv2.LINE_AA,
            )

        is_ng = total_defect_area >= ng_area_threshold or len(defects) > 0 and total_defect_area >= ng_area_threshold
        badge_col = (55, 65, 240) if is_ng else (95, 205, 85)
        cv2.rectangle(annotated, (12, 12), (245, 52), (16, 20, 28), -1)
        cv2.rectangle(annotated, (12, 12), (245, 52), badge_col, 2)
        cv2.putText(
            annotated,
            f"AOI: {'NG' if is_ng else 'PASS'} ({len(defects)} defects)",
            (24, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            badge_col,
            2,
            cv2.LINE_AA,
        )

    ctx.add_step(
        "defect_mask",
        "3. 形态学过滤与缺陷掩码",
        f"阈值 {thresh_val} 分割 + {morph_kernel}×{morph_kernel} 形态学去噪，过滤面积 < {min_defect_area} px² 的微小扰动。",
        cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR),
        t3["ms"],
    )
    ctx.add_step(
        "qc_report",
        "4. 连通域测量与 OK/NG 判定",
        f"检出 {len(defects)} 处有效瑕疵，累计面积 {total_defect_area} px²，产线判定：{'NG（不良品）' if is_ng else 'PASS（良品）'}。",
        annotated,
        0.5,
    )

    verdict = VerdictInfo(
        label="NG · 检出缺陷" if is_ng else "PASS · 质检合格",
        level="danger" if is_ng else "success",
        score=round(float(ssim_score) * 100.0, 2),
        detail=f"共检出 {len(defects)} 处缺陷，总面积 {total_defect_area} px²（判定门槛 {ng_area_threshold} px²）",
    )

    return ctx.finalize(
        summary=f"工业质检完成：{'NG' if is_ng else 'PASS'}，检出 {len(defects)} 处瑕疵（全局 SSIM {ssim_score:.4f}）。",
        output_image=annotated,
        input_preview=golden,
        verdict=verdict,
        metrics=[
            MetricItem(key="qc", label="质检判定", value="NG" if is_ng else "PASS", highlight="danger" if is_ng else "success"),
            MetricItem(key="count", label="检出缺陷数", value=str(len(defects)), unit="处", highlight="danger" if defects else "success"),
            MetricItem(key="area", label="总缺陷面积", value=str(total_defect_area), unit="px²"),
            MetricItem(key="ssim", label="全局 SSIM 相似度", value=f"{ssim_score:.4f}"),
            MetricItem(key="shift", label="对齐补偿偏移", value=f"({dx:.1f}, {dy:.1f})px · {angle_deg:.2f}°"),
        ],
        extra={"defects": defects},
    )
