# VisionLab One-Click Local Development Launcher (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "[VisionLab] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "uv" -ArgumentList "run", "uvicorn", "app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory "$Root\backend" -PassThru

Write-Host "[VisionLab] Starting Vite frontend on http://127.0.0.1:5173 ..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" -WorkingDirectory "$Root\frontend" -PassThru

Write-Host ""
Write-Host "  Gallery UI : http://127.0.0.1:5173" -ForegroundColor Yellow
Write-Host "  API Docs   : http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "  Press Ctrl+C to stop both services." -ForegroundColor DarkGray

try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (!$backend.HasExited) { Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue }
    if (!$frontend.HasExited) { Stop-Process -Id $frontend.Id -Force -ErrorAction SilentlyContinue }
}
