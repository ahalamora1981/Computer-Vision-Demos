"""WebSocket real-time streaming endpoints for YOLO detection & Optical Flow."""

from __future__ import annotations

import json
import time
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.algorithms.optical_flow import compute_flow_frame
from app.algorithms.pipeline import decode_image_bytes, encode_image_b64
from app.algorithms.yolo_detect import infer_yolo_raw

ws_router = APIRouter(tags=["VisionLab WebSocket"])


@ws_router.websocket("/ws/yolo")
async def yolo_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    config: dict[str, Any] = {
        "conf_thresh": 0.35,
        "iou_thresh": 0.45,
        "roi_enabled": True,
        "roi_box": [0.18, 0.15, 0.82, 0.85],
        "class_filter": None,
    }
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    if payload.get("type") == "config":
                        config.update({k: v for k, v in payload.items() if k != "type"})
                        await websocket.send_json({"type": "ack", "config": config})
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid config JSON"})
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            try:
                frame = decode_image_bytes(raw_bytes)
                roi_norm = config.get("roi_box") if config.get("roi_enabled") else None
                raw_filter = config.get("class_filter")
                cls_filter = set(raw_filter) if isinstance(raw_filter, list) and raw_filter else None

                res = infer_yolo_raw(
                    frame,
                    conf_thresh=float(config.get("conf_thresh", 0.35)),
                    iou_thresh=float(config.get("iou_thresh", 0.45)),
                    class_filter=cls_filter,
                    roi_norm=roi_norm,
                )
                await websocket.send_json(
                    {
                        "type": "result",
                        "detections": res["detections"],
                        "roi_count": res["roi_count"],
                        "class_counts": res["class_counts"],
                        "frame_size": res["frame_size"],
                        "timing": res["timing"],
                    }
                )
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return


@ws_router.websocket("/ws/optical-flow")
async def optical_flow_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    config: dict[str, Any] = {
        "mode": "dense_hsv",
        "winsize": 15,
        "motion_gain": 3.5,
    }
    prev_frame = None

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    if payload.get("type") == "config":
                        config.update({k: v for k, v in payload.items() if k != "type"})
                        await websocket.send_json({"type": "ack", "config": config})
                    elif payload.get("type") == "reset":
                        prev_frame = None
                except json.JSONDecodeError:
                    pass
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            try:
                t0 = time.perf_counter()
                curr_frame = decode_image_bytes(raw_bytes)
                if prev_frame is None:
                    prev_frame = curr_frame
                    await websocket.send_json(
                        {
                            "type": "result",
                            "image": encode_image_b64(curr_frame, max_dim=640, quality=80),
                            "metrics": {"mean_magnitude": 0.0, "active_ratio": 0.0, "dominant_angle": 0.0, "tracked_points": 0},
                            "duration_ms": 0.0,
                        }
                    )
                    continue

                winsize = int(config.get("winsize", 15))
                if winsize % 2 == 0:
                    winsize += 1
                vis, stats = compute_flow_frame(
                    prev_frame,
                    curr_frame,
                    mode=str(config.get("mode", "dense_hsv")),
                    winsize=winsize,
                    motion_gain=float(config.get("motion_gain", 3.5)),
                )
                prev_frame = curr_frame
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                await websocket.send_json(
                    {
                        "type": "result",
                        "image": encode_image_b64(vis, max_dim=640, quality=80),
                        "metrics": stats,
                        "duration_ms": dur_ms,
                    }
                )
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return
