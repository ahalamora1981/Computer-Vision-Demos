"""Unified white-box CV pipeline runner, profiling context, and image codecs."""

from __future__ import annotations

import base64
import time
from contextlib import contextmanager
from typing import Any, Iterator

import cv2
import numpy as np

from app.config import JPEG_QUALITY, MAX_DISPLAY_DIM, MAX_STEP_DIM
from app.schemas import AlgorithmResult, MetricItem, StepResult, VerdictInfo


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes into a BGR uint8 OpenCV matrix."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image file. Please provide a valid JPEG/PNG/WebP image.")
    return img


def resize_max_dim(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Proportionally downscale an image so its longer edge is at most max_dim."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_image_b64(
    img: np.ndarray,
    *,
    fmt: str = "jpeg",
    max_dim: int = MAX_DISPLAY_DIM,
    quality: int = JPEG_QUALITY,
) -> str:
    """Encode BGR/BGRA/Grayscale OpenCV array to a base64 data URI."""
    view = resize_max_dim(img, max_dim)
    if view.ndim == 2:
        view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    if fmt == "png" or (view.ndim == 3 and view.shape[2] == 4):
        ok, buf = cv2.imencode(".png", view)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        mime = "image/jpeg"
    if not ok:
        raise RuntimeError("Failed to encode output image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def draw_checkerboard_composite(bgra: np.ndarray, tile: int = 16) -> np.ndarray:
    """Render a BGRA foreground over a subtle dark optical checkerboard for preview."""
    h, w = bgra.shape[:2]
    yy, xx = np.indices((h, w))
    grid = ((yy // tile) + (xx // tile)) % 2
    checker = np.where(grid[..., None] == 0, 38, 56).astype(np.float32)
    checker = np.repeat(checker, 3, axis=2)
    alpha = (bgra[:, :, 3:4].astype(np.float32)) / 255.0
    rgb = bgra[:, :, :3].astype(np.float32)
    comp = rgb * alpha + checker * (1.0 - alpha)
    return np.clip(comp, 0, 255).astype(np.uint8)


class PipelineContext:
    """Captures intermediate visual artifacts and exact wall-clock latency per stage."""

    def __init__(self, demo_id: str) -> None:
        self.demo_id = demo_id
        self._t0 = time.perf_counter()
        self._stage_start = self._t0
        self.steps: list[StepResult] = []
        self.warnings: list[str] = []

    @contextmanager
    def stage(self) -> Iterator[dict[str, float]]:
        """Measure an algorithm stage duration in milliseconds."""
        timing = {"ms": 0.0}
        t_start = time.perf_counter()
        try:
            yield timing
        finally:
            timing["ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

    def add_step(
        self,
        step_id: str,
        title: str,
        description: str,
        image: np.ndarray,
        duration_ms: float,
        *,
        fmt: str = "jpeg",
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.steps.append(
            StepResult(
                id=step_id,
                title=title,
                description=description,
                duration_ms=round(duration_ms, 2),
                image=encode_image_b64(image, fmt=fmt, max_dim=MAX_STEP_DIM),
                meta=meta or {},
            )
        )

    def finalize(
        self,
        *,
        summary: str,
        output_image: np.ndarray,
        input_preview: np.ndarray | None = None,
        metrics: list[MetricItem] | None = None,
        verdict: VerdictInfo | None = None,
        extra: dict[str, Any] | None = None,
        output_fmt: str = "jpeg",
    ) -> AlgorithmResult:
        total_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)
        return AlgorithmResult(
            demo_id=self.demo_id,
            status="warning" if self.warnings else "ok",
            summary=summary,
            verdict=verdict,
            metrics=metrics or [],
            extra=extra or {},
            output_image=encode_image_b64(output_image, fmt=output_fmt, max_dim=MAX_DISPLAY_DIM),
            input_preview=(
                encode_image_b64(input_preview, fmt="jpeg", max_dim=MAX_DISPLAY_DIM)
                if input_preview is not None
                else None
            ),
            steps=self.steps,
            total_duration_ms=total_ms,
            warnings=self.warnings,
        )
