"""Screen Recapture & Moire Pattern Detection via 2D FFT Spectral Analysis.

Pipeline:
1. Optional live Moire pattern synthesizer (demonstration laboratory mode).
2. Grayscale + 2D Hann windowing to suppress edge-discontinuity spectral leakage.
3. Centered 2D FFT log-magnitude spectrum with mid/high-frequency annular band analysis.
4. Axial-leakage-masked local peak SNR detection + RGB chromatic high-frequency dispersion.
5. Band-pass IFFT spatial heatmap localization & composite recapture risk scoring.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, median_filter

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo


def inject_synthetic_moire(
    img: np.ndarray, freq: float = 0.21, angle_deg: float = 30.0, strength: float = 0.35
) -> np.ndarray:
    """Synthesize physical LCD screen sub-pixel interference moire on any input photo."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = math.radians(angle_deg)
    u = xx * math.cos(rad) + yy * math.sin(rad)
    v = -xx * math.sin(rad) + yy * math.cos(rad)

    wave_r = np.sin(2.0 * math.pi * freq * u)
    wave_g = np.sin(2.0 * math.pi * (freq * 1.015) * u + 2.094)
    wave_b = np.sin(2.0 * math.pi * (freq * 0.985) * u + 4.188)
    grid_v = 0.50 * np.sin(2.0 * math.pi * (freq * 1.32) * v)
    beat = 0.68 + 0.32 * np.sin(2.0 * math.pi * 0.011 * (xx * 0.72 + yy * 0.42))

    pattern = np.stack([wave_b + grid_v, wave_g + grid_v, wave_r + grid_v], axis=-1)
    out = img.astype(np.float32) * (1.0 + strength * 0.58 * beat[..., None] * pattern)
    return np.clip(out, 0, 255).astype(np.uint8)


def run_moire_detect(image: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("moire-detect")
    work = resize_max_dim(image, 768)

    simulate_moire = bool(params.get("simulate_moire", False))
    sim_frequency = float(params.get("sim_frequency", 0.22))
    sim_angle = float(params.get("sim_angle", 32.0))
    sim_strength = float(params.get("sim_strength", 0.36))
    inner_ratio = float(params.get("inner_radius_ratio", 0.12))
    peak_snr_thresh = float(params.get("peak_snr_thresh", 3.4))

    if simulate_moire:
        work = inject_synthetic_moire(work, freq=sim_frequency, angle_deg=sim_angle, strength=sim_strength)

    # Make square power-friendly FFT crop/resize for isotropic frequency coordinates
    fft_n = 512
    sq = cv2.resize(work, (fft_n, fft_n), interpolation=cv2.INTER_AREA)

    # Stage 1: Grayscale + 2D Hann Window
    with ctx.stage() as t1:
        gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = gray - float(np.mean(gray))
        hann_1d = np.hanning(fft_n).astype(np.float32)
        hann_2d = np.outer(hann_1d, hann_1d)
        windowed = gray * hann_2d
        win_vis = cv2.normalize(windowed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    ctx.add_step(
        "windowed_gray",
        "1. 汉宁窗加权灰度图",
        "乘以 2D Hann 窗消除图像边界跳变造成的十字频谱泄漏" + ("（已启用实时摩尔纹注入器）" if simulate_moire else "。"),
        cv2.cvtColor(win_vis, cv2.COLOR_GRAY2BGR),
        t1["ms"],
    )

    # Stage 2: 2D FFT Log-Magnitude Spectrum & Annular Peak Detection
    with ctx.stage() as t2:
        F = np.fft.fftshift(np.fft.fft2(windowed))
        mag = np.log1p(np.abs(F)).astype(np.float32)

        cy, cx = fft_n // 2, fft_n // 2
        yy, xx = np.mgrid[0:fft_n, 0:fft_n]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        r_inner = inner_ratio * (fft_n / 2.0)
        r_outer = 0.94 * (fft_n / 2.0)

        # Annular mid/high-frequency mask excluding central DC & thin horizontal/vertical axis leakage
        axis_guard = 6
        annulus = (
            (dist >= r_inner)
            & (dist <= r_outer)
            & (np.abs(xx - cx) > axis_guard)
            & (np.abs(yy - cy) > axis_guard)
        )

        # Fast SIMD spectral floor estimation via downsampled median + Gaussian smoothing
        # (~15x faster than full-res 19x19 SciPy median_filter while preserving sharp peak SNR)
        mag_small = cv2.resize(mag, (128, 128), interpolation=cv2.INTER_AREA)
        floor_small = median_filter(mag_small, size=7)
        bg_floor = cv2.resize(floor_small, (fft_n, fft_n), interpolation=cv2.INTER_LINEAR)
        residual = mag - bg_floor
        annulus_res = residual[annulus]
        mad = float(np.median(np.abs(annulus_res - np.median(annulus_res)))) + 1e-5
        sigma = 1.4826 * mad
        snr_map = (residual - float(np.median(annulus_res))) / sigma

        # Non-maximum suppression in 15x15 neighborhood
        local_max = (snr_map == maximum_filter(snr_map, size=15)) & annulus & (snr_map >= peak_snr_thresh)
        peak_ys, peak_xs = np.where(local_max)

        # Rank detected periodic peaks by SNR
        peaks = sorted(
            [
                (float(snr_map[py, px]), int(px), int(py))
                for py, px in zip(peak_ys, peak_xs)
            ],
            reverse=True,
        )[:24]

        # Spectral energy metrics
        total_energy = float(np.sum(np.abs(F) ** 2)) + 1e-8
        hf_energy = float(np.sum((np.abs(F)[annulus]) ** 2))
        hf_ratio = (hf_energy / total_energy) * 100.0

        # Render scientific pseudo-color spectrum + annular guide + peak markers
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        spec_vis = cv2.applyColorMap(mag_norm, cv2.COLORMAP_INFERNO)
        cv2.circle(spec_vis, (cx, cy), int(r_inner), (210, 210, 210), 1, cv2.LINE_AA)
        cv2.circle(spec_vis, (cx, cy), int(r_outer), (140, 140, 140), 1, cv2.LINE_AA)
        for snr_val, px, py in peaks[:12]:
            cv2.circle(spec_vis, (px, py), 10, (255, 240, 60), 2, cv2.LINE_AA)
            cv2.putText(spec_vis, f"{snr_val:.1f}σ", (px + 11, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 245, 130), 1, cv2.LINE_AA)

    ctx.add_step(
        "fft_spectrum",
        "2. 2D FFT 对数幅值频谱与尖峰定位",
        f"在中高频环带内（排除 DC 与坐标轴泄露）检测到 {len(peaks)} 个超过 {peak_snr_thresh:.1f}σ 的周期性尖峰。",
        spec_vis,
        t2["ms"],
    )

    # Stage 3: Chromatic High-Frequency Dispersion & Band-pass IFFT Spatial Heatmap
    with ctx.stage() as t3:
        # Subpixel screen recapture introduces high-frequency inter-channel chromatic beat
        b_ch, g_ch, r_ch = cv2.split(sq.astype(np.float32))
        hp_r = r_ch - cv2.GaussianBlur(r_ch, (9, 9), 2.0)
        hp_g = g_ch - cv2.GaussianBlur(g_ch, (9, 9), 2.0)
        hp_b = b_ch - cv2.GaussianBlur(b_ch, (9, 9), 2.0)
        chroma_disp = float(np.mean(np.abs(hp_r - hp_g) + np.abs(hp_g - hp_b)))

        # Reconstruct spatial moire energy map by masking only detected peak neighborhoods in FFT
        peak_mask = np.zeros((fft_n, fft_n), dtype=np.float32)
        if peaks:
            for _, px, py in peaks[:12]:
                cv2.circle(peak_mask, (px, py), 12, 1.0, -1)
            peak_mask = cv2.GaussianBlur(peak_mask, (15, 15), 4.0)
            F_band = F * peak_mask
        else:
            # Show general high-frequency energy map when no peaks found
            F_band = F * annulus.astype(np.float32) * 0.25

        spatial_energy = np.abs(np.fft.ifft2(np.fft.ifftshift(F_band))).astype(np.float32)
        spatial_smooth = cv2.GaussianBlur(spatial_energy, (31, 31), 8.0)
        heat_norm = cv2.normalize(spatial_smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_full = cv2.resize(heat_norm, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_CUBIC)
        heat_color = cv2.applyColorMap(heat_full, cv2.COLORMAP_TURBO)
        heatmap_overlay = cv2.addWeighted(work, 0.58, heat_color, 0.42, 0)

        # Composite risk score (0-100): peak prominence + peak count + chroma dispersion
        max_snr = peaks[0][0] if peaks else 0.0
        top_snr_mean = float(np.mean([p[0] for p in peaks[:6]])) if peaks else 0.0
        peak_score = min(65.0, len(peaks) * 8.5 + max(0.0, top_snr_mean - peak_snr_thresh) * 9.0)
        chroma_score = min(22.0, max(0.0, (chroma_disp - 4.0) * 1.4))
        hf_score = min(13.0, hf_ratio * 0.7)
        risk_score = round(float(np.clip(peak_score + chroma_score + hf_score, 0.0, 99.5)), 1)

        if peaks:
            _, top_x, top_y = peaks[0]
            dom_freq = round(math.hypot(top_x - cx, top_y - cy) / float(fft_n), 3)
            dom_angle = round(math.degrees(math.atan2(top_y - cy, top_x - cx)) % 180.0, 1)
        else:
            dom_freq = 0.0
            dom_angle = 0.0

    ctx.add_step(
        "spatial_heatmap",
        "3. 带通逆变换（IFFT）空间摩尔纹热力图",
        "仅保留检测到的频域周期尖峰并反演回空间域，定位屏幕上摩尔纹能量最强区域。",
        heatmap_overlay,
        t3["ms"],
    )

    if risk_score >= 62.0:
        verdict = VerdictInfo(
            label="RECAPTURED (高度疑似翻拍)",
            level="danger",
            score=risk_score,
            detail=f"检测到 {len(peaks)} 个周期性频谱尖峰（最高 {max_snr:.1f}σ），呈现典型屏幕翻拍摩尔纹特征。",
        )
        summary = f"翻拍风险评分 {risk_score}/100：检测到 {len(peaks)} 个高频周期尖峰，判定为高度疑似屏幕翻拍。"
    elif risk_score >= 35.0:
        verdict = VerdictInfo(
            label="SUSPICIOUS (存在周期纹理)",
            level="warning",
            score=risk_score,
            detail=f"检测到轻微周期性高频响应（{len(peaks)} 个弱峰），可能来自屏幕翻拍或规则建筑/织物纹理。",
        )
        summary = f"翻拍风险评分 {risk_score}/100：存在中等周期性高频纹理响应，建议结合频谱图人工复核。"
    else:
        verdict = VerdictInfo(
            label="AUTHENTIC (正常实拍)",
            level="success",
            score=risk_score,
            detail="频谱分布自然衰减，未发现显著屏幕子像素周期尖峰。",
        )
        summary = f"翻拍风险评分 {risk_score}/100：频域平滑自然，判定为正常实拍图像。"

    # Create a side-by-side composite of FFT Spectrum + Spatial Heatmap as final showcase output
    spec_resized = cv2.resize(spec_vis, (work.shape[1] // 2, work.shape[0]), interpolation=cv2.INTER_AREA)
    heat_resized = cv2.resize(heatmap_overlay, (work.shape[1] - spec_resized.shape[1], work.shape[0]), interpolation=cv2.INTER_AREA)
    cv2.putText(spec_resized, "2D FFT LOG SPECTRUM", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(heat_resized, "IFFT MOIRE HEATMAP", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 248, 255), 2, cv2.LINE_AA)
    combined_out = np.hstack([spec_resized, heat_resized])

    return ctx.finalize(
        summary=summary,
        output_image=combined_out,
        input_preview=work,
        verdict=verdict,
        metrics=[
            MetricItem(key="risk", label="翻拍风险评分", value=f"{risk_score}", unit="/100", highlight=verdict.level),
            MetricItem(key="peaks", label="显著频谱尖峰数", value=str(len(peaks)), unit="个", highlight="danger" if len(peaks) >= 4 else "info"),
            MetricItem(key="max_snr", label="最高峰显著度", value=f"{max_snr:.1f}", unit="σ"),
            MetricItem(key="dom_freq", label="主干扰频率 / 角度", value=f"{dom_freq} cyc/px · {dom_angle}°"),
            MetricItem(key="chroma", label="RGB 高频色散度", value=f"{chroma_disp:.2f}"),
        ],
    )
