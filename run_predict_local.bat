@echo off
rem 兜底方式: 双击运行 = 用本地 Python 跑 _ssh_predict.py(上传+远程推理+下载结果)
chcp 65001 >nul
C:\develop\Python\python.exe C:\IndustrialYOLO\_ssh_predict.py
pause
