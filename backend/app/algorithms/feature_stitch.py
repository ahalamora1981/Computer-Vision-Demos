"""Feature Matching & Seamless Panorama Stitching (SIFT / AKAZE / ORB + RANSAC).

Pipeline:
1. Local invariant keypoint & descriptor extraction on Left / Right views.
2. KNN matching with Lowe's ratio test to suppress ambiguous descriptors.
3. RANSAC homography estimation with explicit Inliers (green) vs Outliers (red) inspection.
4. Perspective warping onto unified canvas + distance-transform feather blending & auto crop.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def _create_detector(name: str):
    key = name.upper()
    if key == "SIFT":
        return cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2
    if key == "ASIFT":
        if hasattr(cv2, "AffineFeature_create"):
            return cv2.AffineFeature_create(cv2.SIFT_create(nfeatures=1200)), cv2.NORM_L2
        return cv2.SIFT_create(nfeatures=2500), cv2.NORM_L2
    if key == "AKAZE" and hasattr(cv2, "AKAZE_create"):
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    return cv2.ORB_create(nfeatures=2500), cv2.NORM_HAMMING


def _draw_inlier_outlier_matches(
    img1: np.ndarray,
    kp1: list[cv2.KeyPoint],
    img2: np.ndarray,
    kp2: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    inlier_mask: np.ndarray,
    max_draw: int = 120,
) -> np.ndarray:
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1 : w1 + w2] = img2

    # Subsample evenly so lines remain crisp and inspectable
    indices = np.linspace(0, len(matches) - 1, min(len(matches), max_draw), dtype=int) if matches else []
    # Draw outliers first (red), then inliers on top (green)
    for is_inlier_pass in (False, True):
        for idx in indices:
            is_in = bool(inlier_mask[idx])
            if is_in != is_inlier_pass:
                continue
            m = matches[idx]
            p1 = (int(kp1[m.queryIdx].pt[0]), int(kp1[m.queryIdx].pt[1]))
            p2 = (int(kp2[m.trainIdx].pt[0]) + w1, int(kp2[m.trainIdx].pt[1]))
            color = (75, 220, 120) if is_in else (65, 75, 235)
            thick = 2 if is_in else 1
            cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)
    return canvas


def _feather_blend(base: np.ndarray, warped: np.ndarray, mask_base: np.ndarray, mask_warped: np.ndarray) -> np.ndarray:
    """Distance-transform feather blending in overlapping regions to remove seam lines."""
    dist1 = cv2.distanceTransform(mask_base, cv2.DIST_L2, 5).astype(np.float32)
    dist2 = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5).astype(np.float32)
    total = dist1 + dist2 + 1e-6
    w1 = (dist1 / total)[..., None]
    w2 = (dist2 / total)[..., None]
    blended = base.astype(np.float32) * w1 + warped.astype(np.float32) * w2
    return np.clip(blended, 0, 255).astype(np.uint8)


def _crop_black_borders(img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(valid_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return img[y1:y2, x1:x2]


def run_feature_stitch(image_left: np.ndarray, image_right: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("feature-stitch")
    img1 = resize_max_dim(image_left, 960)
    img2 = resize_max_dim(image_right, 960)

    detector_name = str(params.get("detector", "SIFT")).upper()
    ratio_thresh = float(params.get("ratio_thresh", 0.75))
    ransac_thresh = float(params.get("ransac_reproj_thresh", 4.0))
    blend_mode = str(params.get("blend_mode", "feather"))

    # Stage 1: Feature Detection & Description
    with ctx.stage() as t1:
        det, norm_type = _create_detector(detector_name)
        g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        kp1, des1 = det.detectAndCompute(g1, None)
        kp2, des2 = det.detectAndCompute(g2, None)

        kp_vis1 = cv2.drawKeypoints(img1, kp1[:400], None, color=(235, 200, 30), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        kp_vis2 = cv2.drawKeypoints(img2, kp2[:400], None, color=(120, 235, 110), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        h_max = max(kp_vis1.shape[0], kp_vis2.shape[0])
        kp_side = np.zeros((h_max, kp_vis1.shape[1] + kp_vis2.shape[1], 3), dtype=np.uint8)
        kp_side[: kp_vis1.shape[0], : kp_vis1.shape[1]] = kp_vis1
        kp_side[: kp_vis2.shape[0], kp_vis1.shape[1] :] = kp_vis2

    ctx.add_step(
        "keypoints",
        f"1. {detector_name} 特征点提取",
        f"左图提取 {len(kp1)} 个特征点，右图提取 {len(kp2)} 个特征点（展示高响应子集）。",
        kp_side,
        t1["ms"],
    )

    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        raise ValueError("特征点数量不足，无法完成匹配与全景拼接。")

    # Stage 2: KNN Matching + Lowe's Ratio Test
    with ctx.stage() as t2:
        matcher = cv2.BFMatcher(norm_type)
        knn_matches = matcher.knnMatch(des2, des1, k=2)
        good_matches: list[cv2.DMatch] = []
        for pair in knn_matches:
            if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
                good_matches.append(pair[0])

    if len(good_matches) < 4:
        raise ValueError(f"通过 Lowe's Ratio Test 的有效匹配点过少（{len(good_matches)} < 4），请调大 ratio_thresh 或换用 SIFT。")

    # Stage 3: RANSAC Homography (maps Right -> Left)
    with ctx.stage() as t3:
        src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
        if H is None or mask is None:
            raise ValueError("RANSAC 单应矩阵求解失败，两图可能缺乏重叠区域。")
        inliers = mask.ravel().astype(bool)
        inlier_count = int(inliers.sum())
        inlier_rate = round(inlier_count / max(1, len(good_matches)) * 100.0, 1)

        # Compute mean reprojection error on inliers
        if inlier_count > 0:
            proj = cv2.perspectiveTransform(src_pts[inliers], H)
            reproj_err = float(np.mean(np.linalg.norm(proj - dst_pts[inliers], axis=2)))
        else:
            reproj_err = 99.9

        # Visualize inliers (green) vs outliers (red) with left on left, right on right
        swapped_matches = [cv2.DMatch(_queryIdx=m.trainIdx, _trainIdx=m.queryIdx, _distance=m.distance) for m in good_matches]
        ransac_vis = _draw_inlier_outlier_matches(img1, kp1, img2, kp2, swapped_matches, inliers)

    ctx.add_step(
        "ransac_inliers",
        "2. Lowe Ratio + RANSAC 内外点筛选",
        f"绿线为 {inlier_count} 组 RANSAC 内点（Inliers），红线为剔除的 {len(good_matches) - inlier_count} 组外点（Outliers）。",
        ransac_vis,
        t2["ms"] + t3["ms"],
    )

    # Stage 4: Warp & Blend Panorama
    with ctx.stage() as t4:
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
        warped_corners2 = cv2.perspectiveTransform(corners2, H)
        corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
        all_corners = np.concatenate((corners1, warped_corners2), axis=0)

        x_min, y_min = np.floor(all_corners.min(axis=0).ravel()).astype(int)
        x_max, y_max = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

        # Guard against degenerate extreme warps
        out_w = int(np.clip(x_max - x_min, w1, max(w1, w2) * 3))
        out_h = int(np.clip(y_max - y_min, h1, max(h1, h2) * 2))

        T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
        H_shift = T @ H

        warped2 = cv2.warpPerspective(img2, H_shift, (out_w, out_h), flags=cv2.INTER_LINEAR)
        mask2 = cv2.warpPerspective(np.full((h2, w2), 255, dtype=np.uint8), H_shift, (out_w, out_h))

        base1 = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        mask1 = np.zeros((out_h, out_w), dtype=np.uint8)
        ox, oy = max(0, -x_min), max(0, -y_min)
        ey, ex = min(out_h, oy + h1), min(out_w, ox + w1)
        base1[oy:ey, ox:ex] = img1[: ey - oy, : ex - ox]
        mask1[oy:ey, ox:ex] = 255

        if blend_mode == "feather":
            pano = _feather_blend(base1, warped2, mask1, mask2)
            blend_desc = "距离变换羽化融合（Feather Blending）平滑过渡重叠接缝并自动裁边。"
        else:
            pano = warped2.copy()
            pano[mask1 > 0] = base1[mask1 > 0]
            blend_desc = "直接叠加配准（未羽化，便于观察原始接缝位置）。"

        combined_mask = cv2.bitwise_or(mask1, mask2)
        pano_cropped = _crop_black_borders(pano, combined_mask)

    ctx.add_step("warp_blend", "3. 透视配准与羽化融合", blend_desc, pano_cropped, t4["ms"])

    # Side-by-side input preview for comparison slider
    h_pre = max(img1.shape[0], img2.shape[0])
    pair_preview = np.zeros((h_pre, img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
    pair_preview[: img1.shape[0], : img1.shape[1]] = img1
    pair_preview[: img2.shape[0], img1.shape[1] :] = img2

    level = "success" if inlier_rate >= 45.0 else "warning"
    return ctx.finalize(
        summary=f"{detector_name} 匹配 {len(good_matches)} 组特征，RANSAC 保留 {inlier_count} 组内点（内点率 {inlier_rate}%），完成全景拼接。",
        output_image=pano_cropped,
        input_preview=pair_preview,
        verdict=VerdictInfo(
            label="STITCHED" if level == "success" else "LOW INLIERS",
            level=level,
            score=inlier_rate,
            detail=f"内点率 {inlier_rate}% · 平均重投影误差 {reproj_err:.2f} px",
        ),
        metrics=[
            MetricItem(key="kps", label="左右特征点数", value=f"{len(kp1)} / {len(kp2)}"),
            MetricItem(key="good", label="Ratio Test 留存", value=str(len(good_matches))),
            MetricItem(key="inliers", label="RANSAC 内点 / 内点率", value=f"{inlier_count} ({inlier_rate}%)", highlight="success" if inlier_rate >= 45 else "warning"),
            MetricItem(key="reproj", label="平均重投影误差", value=f"{reproj_err:.2f}", unit="px"),
            MetricItem(key="pano_size", label="全景图分辨率", value=f"{pano_cropped.shape[1]}×{pano_cropped.shape[0]}", unit="px"),
        ],
        extra={
            "homography_matrix": [[round(float(v), 5) for v in row] for row in H.tolist()],
        },
    )
