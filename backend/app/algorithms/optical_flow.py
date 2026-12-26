"""Dense (Farneback) & Sparse (Lucas-Kanade) Optical Flow Motion Analysis.

Supports both dual-frame REST analysis (with white-box pipeline steps) and
stateful real-time WebSocket webcam streaming.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def _draw_hsv_wheel_legend(canvas: np.ndarray, radius: int = 34) -> None:
    """Stamp a compact HSV direction color wheel in the bottom-right corner."""
    h, w = canvas.shape[:2]
    size = radius * 2 + 4
    if h < size + 20 or w < size + 20:
        return
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy)
    ang = (np.degrees(np.arctan2(yy, xx)) + 360.0) % 360.0
    hsv = np.zeros((radius * 2 + 1, radius * 2 + 1, 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((dist / radius) * 255.0, 0, 255).astype(np.uint8)
    wheel = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    y0 = h - (radius * 2 + 1) - 14
    x0 = w - (radius * 2 + 1) - 14
    mask = dist <= radius
    roi = canvas[y0 : y0 + wheel.shape[0], x0 : x0 + wheel.shape[1]]
    roi[mask] = wheel[mask]
    cv2.circle(canvas, (x0 + radius, y0 + radius), radius, (220, 230, 240), 1, cv2.LINE_AA)


def compute_flow_frame(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    *,
    mode: str = "dense_hsv",
    winsize: int = 15,
    motion_gain: float = 3.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute dense Farneback or sparse Lucas-Kanade flow between two frames."""
    h, w = curr_bgr.shape[:2]
    prev_rs = cv2.resize(prev_bgr, (w, h)) if prev_bgr.shape[:2] != (h, w) else prev_bgr
    g1 = cv2.cvtColor(prev_rs, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    if mode == "sparse_tracks":
        pts0 = cv2.goodFeaturesToTrack(g1, maxCorners=180, qualityLevel=0.02, minDistance=12, blockSize=7)
        vis = curr_bgr.copy()
        mags: list[float] = []
        angles: list[float] = []
        tracked = 0
        if pts0 is not None and len(pts0) > 0:
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts0, None, winSize=(winsize, winsize), maxLevel=3)
            good0 = pts0[status.ravel() == 1]
            good1 = pts1[status.ravel() == 1]
            tracked = len(good1)
            for p0, p1 in zip(good0, good1):
                x0, y0 = float(p0[0][0]), float(p0[0][1])
                x1, y1 = float(p1[0][0]), float(p1[0][1])
                dx, dy = x1 - x0, y1 - y0
                mag = math.hypot(dx, dy)
                mags.append(mag)
                if mag > 0.6:
                    angles.append(math.degrees(math.atan2(dy, dx)) % 360.0)
                    ex = int(x0 + dx * min(motion_gain, 5.0))
                    ey = int(y0 + dy * min(motion_gain, 5.0))
                    cv2.arrowedLine(vis, (int(x0), int(y0)), (ex, ey), (60, 235, 255), 2, cv2.LINE_AA, tipLength=0.28)
                    cv2.circle(vis, (int(x1), int(y1)), 3, (95, 245, 130), -1, cv2.LINE_AA)
        mean_mag = round(float(np.mean(mags)) if mags else 0.0, 2)
        active_pct = round(sum(1 for m in mags if m > 1.2) / max(1, len(mags)) * 100.0, 1)
        dom_angle = round(float(np.median(angles)) if angles else 0.0, 1)
        return vis, {
            "mean_magnitude": mean_mag,
            "active_ratio": active_pct,
            "dominant_angle": dom_angle,
            "tracked_points": tracked,
        }

    # Dense Farneback Optical Flow
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, winsize, 3, 5, 1.2, 0)
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)

    mean_mag = round(float(np.mean(mag)), 2)
    active_mask = mag > 1.2
    active_pct = round(float(np.mean(active_mask)) * 100.0, 1)
    dom_angle = round(float(np.median(ang[active_mask])) if np.any(active_mask) else 0.0, 1)

    if mode == "dense_arrows":
        vis = curr_bgr.copy()
        step = max(16, min(w, h) // 24)
        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                dx, dy = float(fx[y, x]), float(fy[y, x])
                m = math.hypot(dx, dy)
                if m > 0.7:
                    ex = int(np.clip(x + dx * motion_gain, 0, w - 1))
                    ey = int(np.clip(y + dy * motion_gain, 0, h - 1))
                    cv2.arrowedLine(vis, (x, y), (ex, ey), (60, 230, 255), 1, cv2.LINE_AA, tipLength=0.3)
    elif mode == "motion_heatmap":
        norm_m = np.clip(mag * (motion_gain * 10.0), 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(norm_m, cv2.COLORMAP_TURBO)
        vis = cv2.addWeighted(curr_bgr, 0.45, heat, 0.55, 0)
    else:
        # Classic HSV wheel dense flow visualization
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 0] = (ang / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag * (motion_gain * 12.0), 0, 255).astype(np.uint8)
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        vis = cv2.addWeighted(curr_bgr, 0.30, flow_bgr, 0.70, 0)
        _draw_hsv_wheel_legend(vis)

    return vis, {
        "mean_magnitude": mean_mag,
        "active_ratio": active_pct,
        "dominant_angle": dom_angle,
        "tracked_points": int(np.sum(active_mask)),
    }


def run_optical_flow(frame_t0: np.ndarray, frame_t1: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("optical-flow")
    f0 = resize_max_dim(frame_t0, 840)
    f1 = resize_max_dim(frame_t1, 840)
    if f0.shape[:2] != f1.shape[:2]:
        f1 = cv2.resize(f1, (f0.shape[1], f0.shape[0]), interpolation=cv2.INTER_AREA)

    mode = str(params.get("mode", "dense_hsv"))
    winsize = int(params.get("winsize", 15))
    if winsize % 2 == 0:
        winsize += 1
    motion_gain = float(params.get("motion_gain", 3.5))

    # Step 1: Frame temporal difference preview
    with ctx.stage() as t1:
        diff = cv2.absdiff(f0, f1)
        diff_vis = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    ctx.add_step(
        "frame_diff",
        "1. 帧间时间差分（|I(t₁) - I(t₀)|）",
        "展示两帧间的像素级变化区域，作为光流矢量场的运动先验参考。",
        diff_vis,
        t1["ms"],
    )

    # Step 2: Primary Selected Flow Mode
    with ctx.stage() as t2:
        primary_vis, stats = compute_flow_frame(f0, f1, mode=mode, winsize=winsize, motion_gain=motion_gain)
    ctx.add_step(
        "primary_flow",
        f"2. 光流场计算（{mode}）",
        f"窗口 {winsize}×{winsize}，增益 ×{motion_gain:.1f}；平均运动幅值 {stats['mean_magnitude']} px，主方向 {stats['dominant_angle']}°。",
        primary_vis,
        t2["ms"],
    )

    # Step 3: Complementary view (arrows or sparse tracks) for rich inspection
    comp_mode = "dense_arrows" if mode != "dense_arrows" else "dense_hsv"
    with ctx.stage() as t3:
        comp_vis, _ = compute_flow_frame(f0, f1, mode=comp_mode, winsize=winsize, motion_gain=motion_gain)
    ctx.add_step(
        "complementary_flow",
        f"3. 辅助视图（{comp_mode}）",
        "提供矢量箭头场与 HSV 色轮方向场互补观察视角（色相=方向，亮度=速率）。",
        comp_vis,
        t3["ms"],
    )

    return ctx.finalize(
        summary=f"光流分析完成（{mode}）：平均位移 {stats['mean_magnitude']} px，活跃运动区域占比 {stats['active_ratio']}%。",
        output_image=primary_vis,
        input_preview=f1,
        verdict=VerdictInfo(
            label=f"MOTION ACTIVE · {stats['active_ratio']}%",
            level="info" if stats["active_ratio"] > 5 else "success",
            detail=f"主运动方向 {stats['dominant_angle']}° · 平均幅值 {stats['mean_magnitude']} px/frame",
        ),
        metrics=[
            MetricItem(key="mag", label="平均运动幅值", value=f"{stats['mean_magnitude']}", unit="px", highlight="info"),
            MetricItem(key="active", label="活跃运动占比", value=f"{stats['active_ratio']}", unit="%"),
            MetricItem(key="angle", label="主运动方向角", value=f"{stats['dominant_angle']}", unit="°"),
            MetricItem(key="pts", label="活跃追踪像素/角点", value=str(stats["tracked_points"])),
        ],
    )
