"""REST API routes for VisionLab CV Workbench."""

from __future__ import annotations

import json
import os
import platform
from typing import Any

import cv2
import onnxruntime as ort
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.algorithms.defect_inspect import run_defect_inspect
from app.algorithms.document_rectify import run_document_rectify
from app.algorithms.feature_stitch import run_feature_stitch
from app.algorithms.matting import run_smart_matting
from app.algorithms.moire_detect import run_moire_detect
from app.algorithms.optical_flow import run_optical_flow
from app.algorithms.pipeline import decode_image_bytes
from app.algorithms.quality_enhance import run_quality_enhance
from app.algorithms.yolo_detect import run_yolo_detect
from app.config import BACKEND_DIR, MODELS_DIR, SAMPLES_DIR
from app.registry import MATH_NOTES, SOURCE_FILE_MAP, get_all_demos, get_demo_map
from app.schemas import AlgorithmResult, DemoMetadata, SourceCodeResponse

router = APIRouter(prefix="/api", tags=["VisionLab API"])


@router.get("/health")
def health_check() -> dict[str, Any]:
    models_status = {}
    for model_name in ("yolov8n.onnx", "u2netp.onnx"):
        p = MODELS_DIR / model_name
        models_status[model_name] = {
            "ready": p.exists() and p.stat().st_size > 1_000_000,
            "size_mb": round(p.stat().st_size / 1e6, 2) if p.exists() else 0.0,
        }
    return {
        "status": "ok",
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "onnx_providers": ort.get_available_providers(),
        "cpu_count": os.cpu_count() or 1,
        "models": models_status,
        "demo_count": len(get_all_demos()),
    }


@router.get("/demos", response_model=list[DemoMetadata])
def list_demos() -> list[DemoMetadata]:
    return get_all_demos()


@router.get("/samples/{demo_id}/{filename}")
def get_sample_image(demo_id: str, filename: str) -> FileResponse:
    demo_map = get_demo_map()
    if demo_id not in demo_map:
        raise HTTPException(status_code=404, detail="Unknown demo_id")
    # Strict filename check (single path segment, no traversal)
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    target = (SAMPLES_DIR / demo_id / filename).resolve()
    if not target.exists() or not str(target).startswith(str(SAMPLES_DIR.resolve())):
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(target)


@router.get("/source/{demo_id}", response_model=SourceCodeResponse)
def get_algorithm_source(demo_id: str) -> SourceCodeResponse:
    if demo_id not in SOURCE_FILE_MAP:
        raise HTTPException(status_code=404, detail=f"No backend source registered for '{demo_id}'")
    path = SOURCE_FILE_MAP[demo_id]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source file missing on disk")
    code = path.read_text(encoding="utf-8")
    rel = str(path.relative_to(BACKEND_DIR.parent)).replace("\\", "/")
    return SourceCodeResponse(
        demo_id=demo_id,
        filename=path.name,
        relative_path=rel,
        language="python",
        line_count=len(code.splitlines()),
        code=code,
        math_notes=MATH_NOTES.get(demo_id, ""),
    )


def _load_sample_bgr(demo_id: str, sample_id: str | None) -> tuple[Any, Any]:
    demo = get_demo_map().get(demo_id)
    if not demo or not demo.samples:
        raise HTTPException(status_code=400, detail="No built-in sample available; please upload an image.")
    chosen = next((s for s in demo.samples if s.id == sample_id), demo.samples[0])
    img1 = cv2.imread(str(SAMPLES_DIR / demo_id / chosen.filename))
    if img1 is None:
        raise HTTPException(status_code=500, detail=f"Failed to load sample image {chosen.filename}")
    img2 = None
    if chosen.filename2:
        img2 = cv2.imread(str(SAMPLES_DIR / demo_id / chosen.filename2))
    return img1, img2


@router.post("/demos/{demo_id}/run", response_model=AlgorithmResult)
async def run_demo(
    demo_id: str,
    params: str = Form(default="{}"),
    sample_id: str | None = Form(default=None),
    image: UploadFile | None = File(default=None),
    image2: UploadFile | None = File(default=None),
) -> AlgorithmResult:
    demo_map = get_demo_map()
    if demo_id not in demo_map:
        raise HTTPException(status_code=404, detail=f"Unknown demo '{demo_id}'")

    try:
        parsed_params: dict[str, Any] = json.loads(params) if params else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in params: {exc}") from exc

    demo = demo_map[demo_id]
    if demo.runtime == "browser_wasm":
        raise HTTPException(status_code=400, detail="This demo runs natively in the browser via MediaPipe WASM.")

    # Resolve primary & secondary images from upload or built-in sample
    img1 = decode_image_bytes(await image.read()) if image is not None else None
    img2 = decode_image_bytes(await image2.read()) if image2 is not None else None
    if img1 is None or (demo.dual_input and img2 is None):
        s1, s2 = _load_sample_bgr(demo_id, sample_id)
        if img1 is None:
            img1 = s1
        if demo.dual_input and img2 is None:
            img2 = s2

    try:
        if demo_id == "document-rectify":
            return run_document_rectify(img1, parsed_params)
        if demo_id == "feature-stitch":
            if img2 is None:
                raise ValueError("全景拼接需要提供左右两张图像。")
            return run_feature_stitch(img1, img2, parsed_params)
        if demo_id == "moire-detect":
            return run_moire_detect(img1, parsed_params)
        if demo_id == "defect-inspect":
            if img2 is None:
                raise ValueError("工业质检需要提供标准模板图与待测图。")
            return run_defect_inspect(img1, img2, parsed_params)
        if demo_id == "quality-enhance":
            return run_quality_enhance(img1, parsed_params)
        if demo_id == "yolo-detect":
            return run_yolo_detect(img1, parsed_params)
        if demo_id == "smart-matting":
            return run_smart_matting(img1, parsed_params)
        if demo_id == "optical-flow":
            if img2 is None:
                raise ValueError("静态光流分析需要提供两帧连续图像。")
            return run_optical_flow(img1, img2, parsed_params)
        raise HTTPException(status_code=404, detail=f"Unsupported demo '{demo_id}'")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Algorithm execution failed: {exc}") from exc
