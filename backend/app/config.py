from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
APP_DIR = BACKEND_DIR / "app"
ALGORITHMS_DIR = APP_DIR / "algorithms"
SAMPLES_DIR = APP_DIR / "assets" / "samples"
MODELS_DIR = BACKEND_DIR / "models"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

MAX_DISPLAY_DIM = 1200
MAX_STEP_DIM = 900
JPEG_QUALITY = 88

MODELS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
