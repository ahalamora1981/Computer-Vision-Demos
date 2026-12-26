"""Image Quality Assessment (Sharpness / Exposure) & Low-Light Enhancement.

Pipeline:
1. Multi-metric sharpness evaluation: Laplacian variance, Tenengrad Sobel gradient, FFT HF ratio.
2. Spatial block-wise focus/sharpness heatmap visualization.
3. Radiometric enhancement: LAB-space CLAHE, Multi-Scale Retinex (MSR), Adaptive Gamma, Unsharp Mask.
4. Before / After luminance histogram & contrast improvement telemetry.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def _compute_sharpness_metrics(gray: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    tenengrad = float(np.mean(grad_mag))

    # FFT high-frequency energy fraction
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(small - np.mean(small)))
    mag2 = np.abs(f) ** 2
    yy, xx = np.mgrid[0:256, 0:256]
    r = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    hf_pct = float(mag2[r > 28].sum() / (mag2.sum() + 1e-8) * 100.0)

    # Local sharpness spatial heatmap
    local_energy = cv2.GaussianBlur(np.abs(lap).astype(np.float32), (25, 25), 6.0)
    norm_map = cv2.normalize(local_energy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm_map, cv2.COLORMAP_VIRIDIS)
    return lap_var, tenengrad, hf_pct, heat


def _apply_clahe_lab(bgr: np.ndarray, clip_limit: float) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _apply_msr_retinex(bgr: np.ndarray, sigmas: tuple[float, ...] = (15.0, 60.0, 180.0)) -> np.ndarray:
    """Fast Multi-Scale Retinex illumination recovery with robust percentile stretch."""
    img_f = bgr.astype(np.float32) + 1.0
    retinex = np.zeros_like(img_f)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += np.log10(img_f) - np.log10(np.maximum(blur, 1.0))
    retinex /= float(len(sigmas))

    # Robust 1%-99% percentile normalization per channel to keep colors balanced
    out = np.zeros_like(img_f)
    for c in range(3):
        ch = retinex[:, :, c]
        lo, hi = np.percentile(ch, (1.0, 99.0))
        out[:, :, c] = np.clip((ch - lo) / max(hi - lo, 1e-5) * 255.0, 0, 255)
    # Blend slightly with original chromaticity so it looks natural
    return cv2.addWeighted(out.astype(np.uint8), 0.72, bgr, 0.28, 0)


def _apply_gamma(bgr: np.ndarray, gamma: float) -> np.ndarray:
    inv = 1.0 / max(gamma, 0.1)
    lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(bgr, lut)


def _apply_unsharp(bgr: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.01:
        return bgr
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.6)
    return cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)


def _compute_hist_64(bgr: np.ndarray) -> list[int]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    return [int(v) for v in hist]


def run_quality_enhance(image: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("quality-enhance")
    work = resize_max_dim(image, 1100)

    method = str(params.get("method", "auto_combo"))
    clahe_clip = float(params.get("clahe_clip", 3.0))
    gamma = float(params.get("gamma", 1.5))
    sharpen_amount = float(params.get("sharpen_amount", 0.6))

    # Stage 1: Sharpness & Exposure Diagnostics
    with ctx.stage() as t1:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        lap_var, tenengrad, hf_pct, sharp_heat = _compute_sharpness_metrics(gray)
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        hist_before = _compute_hist_64(work)
        sharp_overlay = cv2.addWeighted(work, 0.52, sharp_heat, 0.48, 0)

    ctx.add_step(
        "sharpness_map",
        "1. 空间清晰度热力图（Laplacian 局部响应）",
        f"高亮边缘与对焦清晰区域：Laplacian 方差={lap_var:.1f}，Tenengrad 梯度={tenengrad:.1f}。",
        sharp_overlay,
        t1["ms"],
    )

    # Stage 2: Illumination & Contrast Enhancement
    with ctx.stage() as t2:
        if method == "clahe":
            enhanced = _apply_clahe_lab(work, clahe_clip)
            enh_label = f"LAB 空间 CLAHE（Clip={clahe_clip:.1f}）"
        elif method == "retinex":
            enhanced = _apply_msr_retinex(work)
            enh_label = "多尺度 Retinex (MSR) 阴影与动态范围恢复"
        elif method == "gamma":
            enhanced = _apply_gamma(work, gamma)
            enh_label = f"非线性 Gamma 校正（γ={gamma:.2f}）"
        else:
            # Auto Combo: adaptively lift shadows if dark, then CLAHE
            auto_g = float(np.clip(120.0 / max(mean_luma, 25.0), 1.0, 2.2)) if mean_luma < 95 else gamma
            step_g = _apply_gamma(work, auto_g)
            enhanced = _apply_clahe_lab(step_g, clahe_clip)
            enh_label = f"自适应 Gamma（γ={auto_g:.2f}）+ LAB CLAHE（Clip={clahe_clip:.1f}）"

    ctx.add_step(
        "enhancement",
        "2. 光照与局部对比度增强",
        f"应用 {enh_label} 恢复暗部细节并抑制高光过曝。",
        enhanced,
        t2["ms"],
    )

    # Stage 3: Unsharp Mask Sharpening & Post Diagnostics
    with ctx.stage() as t3:
        final_img = _apply_unsharp(enhanced, sharpen_amount)
        gray_after = cv2.cvtColor(final_img, cv2.COLOR_BGR2GRAY)
        lap_after, _, _, _ = _compute_sharpness_metrics(gray_after)
        mean_after = float(np.mean(gray_after))
        std_after = float(np.std(gray_after))
        hist_after = _compute_hist_64(final_img)

    ctx.add_step(
        "post_sharpen",
        "3. Unsharp Mask 细节锐化与质检复测",
        f"锐化强度 {sharpen_amount:.2f}，均值亮度 {mean_luma:.0f} → {mean_after:.0f}，对比度标准差 {std_luma:.1f} → {std_after:.1f}。",
        final_img,
        t3["ms"],
    )

    if lap_var < 60:
        q_label, q_level = "BLURRY · 存在模糊/失焦", "danger"
    elif mean_luma < 72:
        q_label, q_level = "LOW-LIGHT · 欠曝已增强", "warning"
    else:
        q_label, q_level = "SHARP · 清晰度良好", "success"

    contrast_gain = round((std_after - std_luma) / max(std_luma, 1.0) * 100.0, 1)

    return ctx.finalize(
        summary=f"质量诊断：{q_label}（Laplacian={lap_var:.1f}），增强后对比度变化 {contrast_gain:+.1f}%。",
        output_image=final_img,
        input_preview=work,
        verdict=VerdictInfo(
            label=q_label,
            level=q_level,
            detail=f"原图亮度均值 {mean_luma:.1f} → 增强后 {mean_after:.1f} · Laplacian {lap_var:.0f} → {lap_after:.0f}",
        ),
        metrics=[
            MetricItem(key="lap", label="原图 Laplacian 方差", value=f"{lap_var:.1f}", highlight=q_level),
            MetricItem(key="tenengrad", label="Tenengrad 梯度均值", value=f"{tenengrad:.1f}"),
            MetricItem(key="hf", label="FFT 高频能量占比", value=f"{hf_pct:.1f}", unit="%"),
            MetricItem(key="luma", label="平均亮度变化", value=f"{mean_luma:.0f} → {mean_after:.0f}"),
            MetricItem(key="contrast", label="对比度提升", value=f"{contrast_gain:+.1f}", unit="%", highlight="success" if contrast_gain > 0 else "default"),
        ],
        extra={
            "histograms": {
                "before": hist_before,
                "after": hist_after,
            }
        },
    )
