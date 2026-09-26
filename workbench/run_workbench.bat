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
echo 正在启动后端, 等待模型就绪(首次约 4-8 秒)...
rem poll /api/health until HTTP 200 before opening browser (cold start includes ONNX load)
rem NOTE: rem lines must stay ASCII - cmd misparses multibyte rem lines after chcp 65001
for /L %%i in (1,1,60) do (
  ping -n 2 127.0.0.1 >nul
  curl -s -f -o nul --max-time 2 http://127.0.0.1:8765/api/health 2>nul
  if not errorlevel 1 (
    start "" http://127.0.0.1:8765
    exit /b 0
  )
)
echo [错误] 等待后端就绪超时(约 60 秒), 后端可能启动失败
echo 常见原因: 端口 8765 被占用, 或 uvicorn 启动报错
echo 排查: netstat -ano ^| findstr :8765 查看占用进程, 关闭后重新双击本脚本
pause
exit /b 1
