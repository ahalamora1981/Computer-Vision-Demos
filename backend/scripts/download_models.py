"""Download and verify lightweight ONNX models for VisionLab."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import onnxruntime as ort

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SPECS: dict[str, dict] = {
    "yolov8n.onnx": {
        "min_bytes": 5_000_000,
        "urls": [
            "https://huggingface.co/SpotLab/YOLOv8Detection/resolve/main/yolov8n.onnx",
            "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
            "https://github.com/hpc203/yolov8-onnxruntime/raw/main/weights/yolov8n.onnx",
        ],
    },
    "u2netp.onnx": {
        "min_bytes": 3_000_000,
        "urls": [
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
            "https://huggingface.co/British/u2netp/resolve/main/u2netp.onnx",
        ],
    },
}


def verify_onnx(path: Path, min_bytes: int) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size < min_bytes:
        return False, "File missing or smaller than expected"
    try:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        ins = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
        outs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
        return True, f"inputs={ins}, outputs={outs}"
    except Exception as exc:
        return False, f"ONNX load failed: {exc}"


def download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    tmp.replace(dest)


def ensure_model(name: str) -> Path:
    spec = MODEL_SPECS[name]
    dest = MODELS_DIR / name
    ok, info = verify_onnx(dest, spec["min_bytes"])
    if ok:
        print(f"[OK] {name} already verified ({dest.stat().st_size / 1e6:.2f} MB) -> {info}")
        return dest

    last_err = ""
    for url in spec["urls"]:
        print(f"[DL] Trying {name} from {url} ...")
        try:
            download_file(url, dest)
            ok, info = verify_onnx(dest, spec["min_bytes"])
            if ok:
                print(f"[OK] Downloaded & verified {name} ({dest.stat().st_size / 1e6:.2f} MB) -> {info}")
                return dest
            last_err = info
            dest.unlink(missing_ok=True)
        except Exception as exc:
            last_err = str(exc)
            print(f"[WARN] Failed from {url}: {exc}")
            dest.unlink(missing_ok=True)

    raise RuntimeError(f"Could not download verified model {name}: {last_err}")


def main() -> int:
    for name in MODEL_SPECS:
        ensure_model(name)
    print("All ONNX models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
