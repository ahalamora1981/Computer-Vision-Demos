"""Pure ONNX Runtime YOLOv8n Object Detection & Interactive ROI Counter.

Zero PyTorch / Ultralytics runtime dependency:
1. Aspect-preserving Letterbox preprocessing (640x640 NCHW float32).
2. ONNX Runtime CPU inference on yolov8n.onnx (~12.8 MB).
3. Transparent pure-NumPy coordinate un-letterboxing & class-aware vectorized NMS.
4. Normalized ROI box hit-testing for real-time zone counting (REST & WebSocket).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.algorithms.pipeline import PipelineContext, resize_max_dim
from app.config import MODELS_DIR
from app.schemas import AlgorithmResult, MetricItem, VerdictInfo

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

# Deterministic high-contrast BGR palette per class
_PALETTE = [
    (int((i * 67 + 90) % 210 + 45), int((i * 131 + 120) % 210 + 45), int((i * 197 + 60) % 210 + 45))
    for i in range(len(COCO_CLASSES))
]

_SESSION_LOCK = threading.Lock()
_YOLO_SESSION: ort.InferenceSession | None = None


def get_yolo_session() -> ort.InferenceSession:
    global _YOLO_SESSION
    if _YOLO_SESSION is not None:
        return _YOLO_SESSION
    with _SESSION_LOCK:
        if _YOLO_SESSION is not None:
            return _YOLO_SESSION
        model_path = MODELS_DIR / "yolov8n.onnx"
        if not model_path.exists():
            from scripts.download_models import ensure_model

            ensure_model("yolov8n.onnx")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _YOLO_SESSION = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        return _YOLO_SESSION


def letterbox(img: np.ndarray, new_size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize with aspect ratio preserved and pad to square new_size x new_size."""
    h, w = img.shape[:2]
    scale = min(new_size / float(h), new_size / float(w))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - nw) // 2
    pad_h = (new_size - nh) // 2
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Pure NumPy vectorized Non-Maximum Suppression."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def infer_yolo_raw(
    image: np.ndarray,
    *,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    class_filter: set[str] | None = None,
    roi_norm: list[float] | None = None,
) -> dict[str, Any]:
    """Run YOLOv8n ONNX inference and return structured detections + profiling timings."""
    h, w = image.shape[:2]
    t0 = time.perf_counter()
    lb_img, scale, (pad_w, pad_h) = letterbox(image, 640)
    rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    t1 = time.perf_counter()

    sess = get_yolo_session()
    in_name = sess.get_inputs()[0].name
    raw_out = sess.run(None, {in_name: blob})[0]  # shape [1, 84, 8400]
    t2 = time.perf_counter()

    preds = raw_out[0].T  # [8400, 84] -> cx, cy, bw, bh, 80 class scores
    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(preds)), class_ids]

    mask = scores >= conf_thresh
    raw_candidates = int(mask.sum())
    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert cx,cy,w,h -> x1,y1,x2,y2 in original image coordinates
    xyxy = np.empty_like(boxes_xywh)
    xyxy[:, 0] = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / scale, 0, w)
    xyxy[:, 1] = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / scale, 0, h)
    xyxy[:, 2] = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_w) / scale, 0, w)
    xyxy[:, 3] = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_h) / scale, 0, h)

    # Class-aware NMS via coordinate offset trick
    detections: list[dict[str, Any]] = []
    if len(xyxy) > 0:
        offsets = class_ids.astype(np.float32) * 4096.0
        keep_idx = _nms_boxes(xyxy + offsets[:, None], scores, iou_thresh)
        for idx in keep_idx:
            cid = int(class_ids[idx])
            label = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else str(cid)
            if class_filter and label not in class_filter:
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[idx]]
            cx_n = ((x1 + x2) / 2.0) / max(1, w)
            cy_n = ((y1 + y2) / 2.0) / max(1, h)
            in_roi = True
            if roi_norm and len(roi_norm) == 4:
                rx1, ry1, rx2, ry2 = roi_norm
                in_roi = (rx1 <= cx_n <= rx2) and (ry1 <= cy_n <= ry2)
            detections.append(
                {
                    "class_id": cid,
                    "label": label,
                    "confidence": round(float(scores[idx]), 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "bbox_norm": [
                        round(x1 / max(1, w), 4),
                        round(y1 / max(1, h), 4),
                        round(x2 / max(1, w), 4),
                        round(y2 / max(1, h), 4),
                    ],
                    "in_roi": in_roi,
                }
            )
    t3 = time.perf_counter()

    class_counts: dict[str, int] = {}
    roi_count = 0
    for d in detections:
        if d["in_roi"]:
            roi_count += 1
        class_counts[d["label"]] = class_counts.get(d["label"], 0) + 1

    return {
        "detections": detections,
        "raw_candidates": raw_candidates,
        "raw_xyxy": xyxy,
        "letterbox_image": lb_img,
        "roi_count": roi_count,
        "class_counts": class_counts,
        "frame_size": [w, h],
        "timing": {
            "preprocess_ms": round((t1 - t0) * 1000.0, 2),
            "infer_ms": round((t2 - t1) * 1000.0, 2),
            "nms_ms": round((t3 - t2) * 1000.0, 2),
            "total_ms": round((t3 - t0) * 1000.0, 2),
        },
    }


def draw_yolo_overlay(
    image: np.ndarray, detections: list[dict[str, Any]], roi_norm: list[float] | None = None
) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    if roi_norm and len(roi_norm) == 4:
        rx1, ry1, rx2, ry2 = (
            int(roi_norm[0] * w),
            int(roi_norm[1] * h),
            int(roi_norm[2] * w),
            int(roi_norm[3] * h),
        )
        tint = canvas.copy()
        cv2.rectangle(tint, (rx1, ry1), (rx2, ry2), (212, 182, 6), -1)
        canvas = cv2.addWeighted(tint, 0.14, canvas, 0.86, 0)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (230, 210, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, "ROI COUNT ZONE", (rx1 + 8, max(20, ry1 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 220, 40), 2, cv2.LINE_AA)

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cid = det["class_id"]
        col = _PALETTE[cid % len(_PALETTE)]
        if roi_norm and not det["in_roi"]:
            col = (120, 125, 135)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        tag = f"{det['label']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), col, -1)
        cv2.putText(canvas, tag, (x1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 18, 24), 2, cv2.LINE_AA)
    return canvas


def run_yolo_detect(image: np.ndarray, params: dict[str, Any]) -> AlgorithmResult:
    ctx = PipelineContext("yolo-detect")
    work = resize_max_dim(image, 1100)

    conf_thresh = float(params.get("conf_thresh", 0.35))
    iou_thresh = float(params.get("iou_thresh", 0.45))
    roi_enabled = bool(params.get("roi_enabled", False))
    roi_box = params.get("roi_box") if roi_enabled else None
    if roi_enabled and (not isinstance(roi_box, list) or len(roi_box) != 4):
        roi_box = [0.15, 0.15, 0.85, 0.85]

    raw_filter = params.get("class_filter")
    class_filter = set(raw_filter) if isinstance(raw_filter, list) and len(raw_filter) > 0 else None

    res = infer_yolo_raw(
        work,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        class_filter=class_filter,
        roi_norm=roi_box,
    )
    timing = res["timing"]

    # Step 1: Letterbox 640x640 input tensor view
    ctx.add_step(
        "letterbox",
        "1. Letterbox 640×640 等比填充预处理",
        "保持长宽比缩放并以灰度 114 填充至 640×640 NCHW 张量，避免目标几何畸变。",
        res["letterbox_image"],
        timing["preprocess_ms"],
    )

    # Step 2: Pre-NMS candidate boxes visualization
    pre_nms_vis = work.copy()
    for box in res["raw_xyxy"][:180]:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(pre_nms_vis, (x1, y1), (x2, y2), (70, 175, 255), 1)
    ctx.add_step(
        "pre_nms",
        "2. ONNX 原始候选框（NMS 过滤前）",
        f"YOLOv8n CPU 推理耗时 {timing['infer_ms']} ms，超过置信度 {conf_thresh:.2f} 的原始候选框共 {res['raw_candidates']} 个。",
        pre_nms_vis,
        timing["infer_ms"],
    )

    # Step 3: Post-NMS final annotated view
    final_vis = draw_yolo_overlay(work, res["detections"], roi_box)
    ctx.add_step(
        "post_nms",
        "3. 向量化 NMS 去重与 ROI 统计",
        f"IoU 阈值 {iou_thresh:.2f} 抑制重叠框，保留 {len(res['detections'])} 个精准目标（ROI 内 {res['roi_count']} 个）。",
        final_vis,
        timing["nms_ms"],
    )

    top_classes = ", ".join(f"{k}:{v}" for k, v in sorted(res["class_counts"].items(), key=lambda x: -x[1])[:4]) or "无"

    return ctx.finalize(
        summary=f"YOLOv8n ONNX 检出 {len(res['detections'])} 个目标（{top_classes}），纯 CPU 推理仅 {timing['infer_ms']} ms。",
        output_image=final_vis,
        input_preview=work,
        verdict=VerdictInfo(
            label=f"DETECTED · {len(res['detections'])} OBJECTS",
            level="success" if res["detections"] else "info",
            detail=f"ROI 区域计数: {res['roi_count']} · 推理 {timing['infer_ms']}ms + NMS {timing['nms_ms']}ms",
        ),
        metrics=[
            MetricItem(key="total", label="检出目标总数", value=str(len(res["detections"])), unit="个", highlight="info"),
            MetricItem(key="roi", label="ROI 区域内计数", value=str(res["roi_count"]), unit="个", highlight="success"),
            MetricItem(key="infer", label="ONNX CPU 推理耗时", value=f"{timing['infer_ms']}", unit="ms"),
            MetricItem(key="raw", label="NMS 压缩比", value=f"{res['raw_candidates']} → {len(res['detections'])}"),
            MetricItem(key="classes", label="主要类别分布", value=top_classes),
        ],
        extra={
            "detections": res["detections"],
            "class_counts": res["class_counts"],
            "timing": timing,
            "roi_box": roi_box,
        },
    )
