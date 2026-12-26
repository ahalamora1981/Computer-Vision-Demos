"""Comprehensive automated test suite for VisionLab CV algorithms, REST API, and WebSockets."""

from __future__ import annotations

import json

import cv2
import pytest
from fastapi.testclient import TestClient

from app.config import SAMPLES_DIR
from app.main import app

client = TestClient(app)


def test_health_and_registry() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["demo_count"] == 9
    assert data["models"]["yolov8n.onnx"]["ready"] is True
    assert data["models"]["u2netp.onnx"]["ready"] is True

    r_demos = client.get("/api/demos")
    assert r_demos.status_code == 200
    demos = r_demos.json()
    assert len(demos) == 9
    ids = {d["id"] for d in demos}
    assert ids == {
        "document-rectify",
        "feature-stitch",
        "moire-detect",
        "defect-inspect",
        "quality-enhance",
        "yolo-detect",
        "face-hand-3d",
        "smart-matting",
        "optical-flow",
    }


def test_source_code_inspector_and_security() -> None:
    r = client.get("/api/source/moire-detect")
    assert r.status_code == 200
    payload = r.json()
    assert payload["filename"] == "moire_detect.py"
    assert "fftshift" in payload["code"]
    assert payload["line_count"] > 50

    # Path traversal / unregistered demo must be blocked (never leak files)
    assert client.get("/api/source/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/api/source/nonexistent").status_code == 404
    assert client.get("/api/samples/moire-detect/..%2F..%2Fpyproject.toml").status_code in (400, 404)


def test_document_rectify_auto_and_manual_corners() -> None:
    r = client.post("/api/demos/document-rectify/run", data={"sample_id": "spec_sheet", "params": json.dumps({"enhance_mode": "de_shadow"})})
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "ok"
    assert len(res["steps"]) == 4
    assert len(res["extra"]["corners"]) == 4
    assert len(res["extra"]["homography_matrix"]) == 3

    # Manual corner override must reflect manual_override strategy
    manual = [[0.2, 0.1], [0.8, 0.15], [0.85, 0.85], [0.15, 0.8]]
    r2 = client.post(
        "/api/demos/document-rectify/run",
        data={"sample_id": "spec_sheet", "params": json.dumps({"enhance_mode": "scan_bw", "manual_corners": manual})},
    )
    assert r2.status_code == 200
    res2 = r2.json()
    assert any(m["value"] == "manual_override" for m in res2["metrics"])


@pytest.mark.parametrize("detector", ["SIFT", "ASIFT", "ORB"])
def test_feature_stitch_detectors(detector: str) -> None:
    r = client.post(
        "/api/demos/feature-stitch/run",
        data={"sample_id": "skyline", "params": json.dumps({"detector": detector, "blend_mode": "feather"})},
    )
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "ok"
    assert len(res["steps"]) == 3
    assert len(res["extra"]["homography_matrix"]) == 3


def test_feature_stitch_real_harbor_pair() -> None:
    r = client.post(
        "/api/demos/feature-stitch/run",
        data={"sample_id": "harbor", "params": json.dumps({"detector": "SIFT", "blend_mode": "feather"})},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_moire_detect_clean_vs_recapture_and_simulator() -> None:
    r_clean = client.post(
        "/api/demos/moire-detect/run",
        data={"sample_id": "clean", "params": json.dumps({"simulate_moire": False})},
    )
    assert r_clean.status_code == 200
    clean_score = r_clean.json()["verdict"]["score"]

    r_recap = client.post(
        "/api/demos/moire-detect/run",
        data={"sample_id": "recapture", "params": json.dumps({"simulate_moire": False})},
    )
    assert r_recap.status_code == 200
    recap_score = r_recap.json()["verdict"]["score"]
    assert recap_score > clean_score + 20.0
    assert recap_score >= 60.0

    # Simulator injected onto clean photo must dramatically boost risk score
    r_sim = client.post(
        "/api/demos/moire-detect/run",
        data={"sample_id": "clean", "params": json.dumps({"simulate_moire": True, "sim_strength": 0.42})},
    )
    assert r_sim.status_code == 200
    sim_score = r_sim.json()["verdict"]["score"]
    assert sim_score > clean_score + 25.0


def test_defect_inspect_pcb_and_flange() -> None:
    for sid in ("pcb_aoi", "cnc_flange"):
        r = client.post(
            "/api/demos/defect-inspect/run",
            data={"sample_id": sid, "params": json.dumps({"align_method": "homography", "sensitivity": 0.55})},
        )
        assert r.status_code == 200
        res = r.json()
        assert res["verdict"]["level"] == "danger"  # NG expected on defective sample
        assert len(res["extra"]["defects"]) >= 2


@pytest.mark.parametrize("method", ["auto_combo", "clahe", "retinex", "gamma"])
def test_quality_enhance_methods(method: str) -> None:
    r = client.post(
        "/api/demos/quality-enhance/run",
        data={"sample_id": "lowlight", "params": json.dumps({"method": method})},
    )
    assert r.status_code == 200
    res = r.json()
    assert len(res["extra"]["histograms"]["before"]) == 64
    assert len(res["extra"]["histograms"]["after"]) == 64


def test_yolo_detect_rest_and_websocket() -> None:
    r = client.post(
        "/api/demos/yolo-detect/run",
        data={"sample_id": "street_bus", "params": json.dumps({"conf_thresh": 0.30, "roi_enabled": True})},
    )
    assert r.status_code == 200
    res = r.json()
    dets = res["extra"]["detections"]
    assert len(dets) >= 2
    labels = {d["label"] for d in dets}
    assert "bus" in labels or "person" in labels

    # WebSocket streaming round-trip
    img_bytes = (SAMPLES_DIR / "yolo-detect" / "street_bus.jpg").read_bytes()
    with client.websocket_connect("/ws/yolo") as ws:
        ws.send_text(json.dumps({"type": "config", "conf_thresh": 0.35, "roi_enabled": True}))
        ack = ws.receive_json()
        assert ack["type"] == "ack"
        ws.send_bytes(img_bytes)
        msg = ws.receive_json()
        assert msg["type"] == "result"
        assert len(msg["detections"]) >= 2
        assert msg["timing"]["infer_ms"] > 0


@pytest.mark.parametrize("engine", ["u2netp_onnx", "grabcut_classic"])
def test_smart_matting_engines(engine: str) -> None:
    r = client.post(
        "/api/demos/smart-matting/run",
        data={"sample_id": "portrait", "params": json.dumps({"engine": engine, "bg_mode": "transparent"})},
    )
    assert r.status_code == 200
    res = r.json()
    assert res["extra"]["transparent_png"].startswith("data:image/png;base64,")


def test_optical_flow_rest_and_websocket() -> None:
    for mode in ("dense_hsv", "dense_arrows", "motion_heatmap", "sparse_tracks"):
        r = client.post(
            "/api/demos/optical-flow/run",
            data={"sample_id": "turbine_motion", "params": json.dumps({"mode": mode})},
        )
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    f0 = (SAMPLES_DIR / "optical-flow" / "motion_frame_t0.jpg").read_bytes()
    f1 = (SAMPLES_DIR / "optical-flow" / "motion_frame_t1.jpg").read_bytes()
    with client.websocket_connect("/ws/optical-flow") as ws:
        ws.send_text(json.dumps({"type": "config", "mode": "dense_hsv"}))
        assert ws.receive_json()["type"] == "ack"
        ws.send_bytes(f0)
        first = ws.receive_json()
        assert first["type"] == "result"
        ws.send_bytes(f1)
        second = ws.receive_json()
        assert second["type"] == "result"
        assert second["metrics"]["mean_magnitude"] > 0.2
