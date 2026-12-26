# VisionLab Production Build & Verification Script (Single-Port Deployment Ready)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "[1/4] Ensuring Python 3.12 environment, sample assets & ONNX models..." -ForegroundColor Cyan
Set-Location "$Root\backend"
uv sync --python 3.12
uv run python scripts/prepare_assets.py
uv run python scripts/download_models.py

Write-Host "[2/4] Running backend pytest suite..." -ForegroundColor Cyan
uv run pytest -v
if ($LASTEXITCODE -ne 0) { throw "Backend pytest suite failed!" }

Write-Host "[3/4] Type-checking & building frontend production bundle..." -ForegroundColor Cyan
Set-Location "$Root\frontend"
npm run build
if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed!" }

Write-Host "[4/4] Production build complete!" -ForegroundColor Green
Write-Host "Run single-process production server with:" -ForegroundColor Yellow
Write-Host "  cd backend; uv run uvicorn app.main:app --host 0.0.0.0 --port 8000" -ForegroundColor White
