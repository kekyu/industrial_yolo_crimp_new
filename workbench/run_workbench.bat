@echo off
chcp 65001 >nul
cd /d C:\IndustrialYOLO
if not exist "models\best.onnx" (
  echo [错误] 找不到 models\best.onnx
  echo 先运行 _ssh_export_onnx.py 从远程下载, 或手动把 .onnx 放到 models\ 目录
  pause
  exit /b 1
)
if not exist "workbench\frontend\dist\index.html" (
  echo [提示] 首次运行需要构建前端:
  echo   cd workbench\frontend
  echo   npm install
  echo   npm run build
  pause
  exit /b 1
)
start "CrimpVision 工作台后端" .venv\Scripts\python.exe -m uvicorn workbench.backend.app:app --host 127.0.0.1 --port 8765
timeout /t 4 /nobreak >nul
start "" http://127.0.0.1:8765
