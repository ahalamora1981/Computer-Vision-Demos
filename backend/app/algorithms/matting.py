"""AI Salient Object Matting (U2-Netp ONNX) vs Classic OpenCV GrabCut.

Pipeline:
1. Foreground probability estimation via lightweight u2netp.onnx (4.5 MB, pure CPU) OR OpenCV GrabCut.
2. Alpha matte refinement: threshold shaping, morphological edge trim, Gaussian feathering.
3. Multi-mode background compositing (transparent PNG, bokeh blur, solid studio colors, scenic image).
"""

from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.algorithms.pipeline import (
    PipelineContext,
    draw_checkerboard_composite,
    encode_image_b64,
    resize_max_dim,
)
from app.config import MODELS_DIR, SAMPLES_DIR
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo

_U2_LOCK = threading.Lock()
_U2_SESSION: ort.InferenceSession | None = None


def get_u2net_session() -> ort.InferenceSession:
    global _U2_SESSION
    if _U2_SESSION is not None:
        return _U2_SESSION
    with _U2_LOCK:
        if _U2_SESSION is not None:
            return _U2_SESSION
        model_path = MODELS_DIR / "u2netp.onnx"
        if not model_path.exists():
            from scripts.download_models import ensure_model

            ensure_model("u2netp.onnx")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _U2_SESSION = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        return _U2_SESSION


def _infer_u2netp(bgr: np.ndarray) -> np.ndarray:
    """Run U2-Netp ONNX model (320x320 ImageNet-normalized) -> float32 matte [0, 1]."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (arr - mean) / std
    blob = np.transpose(norm, (2, 0, 1))[None, ...]

    sess = get_u2net_session()
    in_name = sess.get_inputs()[0].name
    pred = sess.run(None, {in_name: blob})[0][0, 0]  # d0 fused output [320, 320]
    p_min, p_max = float(pred.min()), float(pred.max())
    pred_norm = (pred - p_min) / max(p_max - p_min, 1e-6)
    return cv2.resize(pred_norm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _infer_grabcut(bgr: np.ndarray) -> np.ndarray:
    """Classic graph-cut foreground extraction (centered prior box) for benchmark comparison."""
    h, w = bgr.shape[:2]
    small = resize_max_dim(bgr, 480)
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), dtype=np.uint8)
    rect = (int(sw * 0.08), int(sh * 0.05), int(sw * 0.84), int(sh * 0.90))
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)


def run_smart_matting(image: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("smart-matting")
    work = resize_max_dim(image, 1024)
    h, w = work.shape[:2]

    engine = str(params.get("engine", "u2netp_onnx"))
    bg_mode = str(params.get("bg_mode", "blur"))
    blur_strength = int(params.get("blur_strength", 29))
    if blur_strength % 2 == 0:
        blur_strength += 1
    edge_feather = int(params.get("edge_feather", 3))
    alpha_threshold = float(params.get("alpha_threshold", 0.35))

    # Stage 1: Salient Foreground Prediction
    with ctx.stage() as t1:
        if engine == "grabcut_classic":
            raw_prob = _infer_grabcut(work)
            engine_title = "传统 OpenCV GrabCut 图割"
        else:
            raw_prob = _infer_u2netp(work)
            engine_title = "U²-Netp 轻量 ONNX 深度学习模型"

        prob_vis = cv2.applyColorMap((raw_prob * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)

    ctx.add_step(
        "salient_infer",
        f"1. 前景显著性预测（{engine_title}）",
        "输出逐像素前景概率场（紫黑为背景，亮黄为高置信前景），可切换 U²-Netp 与传统 GrabCut 对比精度。",
        prob_vis,
        t1["ms"],
    )

    # Stage 2: Alpha Matte Refinement
    with ctx.stage() as t2:
        # Soft sigmoid-like contrast shaping around user threshold
        lo = max(0.0, alpha_threshold - 0.14)
        hi = min(1.0, alpha_threshold + 0.14)
        alpha = np.clip((raw_prob - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        if edge_feather > 0:
            k = edge_feather * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    ctx.add_step(
        "alpha_refine",
        "2. Alpha Matte 精修与边缘羽化",
        f"中心阈值 {alpha_threshold:.2f} 塑形 + {edge_feather}px 高斯边缘羽化，消除硬锯齿白边。",
        cv2.cvtColor(alpha_u8, cv2.COLOR_GRAY2BGR),
        t2["ms"],
    )

    # Stage 3: Compositing & Transparent PNG Export
    with ctx.stage() as t3:
        bgra = np.dstack([work, alpha_u8])
        alpha_f = (alpha_u8.astype(np.float32) / 255.0)[..., None]

        if bg_mode == "transparent":
            final_vis = draw_checkerboard_composite(bgra)
            comp_desc = "透明通道棋盘格预览（下方提供真透明 PNG 一键下载）。"
        elif bg_mode == "blur":
            blurred_bg = cv2.GaussianBlur(work, (blur_strength, blur_strength), 0)
            final_vis = np.clip(work * alpha_f + blurred_bg * (1.0 - alpha_f), 0, 255).astype(np.uint8)
            comp_desc = f"模拟大光圈人像景深虚化（高斯核 {blur_strength}×{blur_strength}）。"
        elif bg_mode == "solid_blue":
            bg = np.full_like(work, (215, 130, 35))
            final_vis = np.clip(work * alpha_f + bg * (1.0 - alpha_f), 0, 255).astype(np.uint8)
            comp_desc = "标准蓝底证件照/棚拍纯色背景替换。"
        elif bg_mode == "solid_white":
            bg = np.full_like(work, (248, 249, 252))
            final_vis = np.clip(work * alpha_f + bg * (1.0 - alpha_f), 0, 255).astype(np.uint8)
            comp_desc = "纯白电商白底图背景替换。"
        else:
            scenic_path = SAMPLES_DIR / "smart-matting" / "bg_scenic.jpg"
            bg = cv2.imread(str(scenic_path)) if scenic_path.exists() else None
            if bg is None:
                bg = np.full_like(work, (90, 65, 40))
            else:
                bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
            final_vis = np.clip(work * alpha_f + bg * (1.0 - alpha_f), 0, 255).astype(np.uint8)
            comp_desc = "自定义虚化城市夜景背景无痕合成。"

        png_data_uri = encode_image_b64(bgra, fmt="png", max_dim=1024)

    ctx.add_step("compose", "3. 背景合成与景深渲染", comp_desc, final_vis, t3["ms"])

    fg_ratio = round(float(np.mean(alpha_u8 > 128)) * 100.0, 1)

    return ctx.finalize(
        summary=f"使用 {engine_title} 完成前景抠图（前景占比 {fg_ratio}%，推理耗时 {t1['ms']} ms）。",
        output_image=final_vis,
        input_preview=work,
        verdict=VerdictInfo(
            label="U²-NETP ONNX" if engine != "grabcut_classic" else "CLASSIC GRABCUT",
            level="success",
            detail=f"前景覆盖 {fg_ratio}% · 核心分割 {t1['ms']} ms · 支持真透明 PNG 下载",
        ),
        metrics=[
            MetricItem(key="engine", label="分割引擎", value="U²-Netp ONNX" if engine != "grabcut_classic" else "GrabCut", highlight="info"),
            MetricItem(key="infer_ms", label="前景分割耗时", value=f"{t1['ms']}", unit="ms"),
            MetricItem(key="fg_ratio", label="前景像素占比", value=f"{fg_ratio}", unit="%"),
            MetricItem(key="resolution", label="输出分辨率", value=f"{w}×{h}", unit="px"),
        ],
        extra={
            "transparent_png": png_data_uri,
        },
    )
