@echo off
rem 粤游通 Windows 一键启动脚本：选择 Python 解释器、补装依赖并启动 Web 服务
chcp 936 >nul
title 粤游通 - 广东旅游规划Agent
cd /d %~dp0

rem 选一个有依赖的解释器：项目内 .venv 优先，其次 miniconda，最后 PATH 里的 python
set "PYEXE="
if exist "%~dp0.venv\Scripts\python.exe" set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not defined PYEXE if exist "%USERPROFILE%\miniconda3\python.exe" set "PYEXE=%USERPROFILE%\miniconda3\python.exe"
if not defined PYEXE set "PYEXE=python"

echo ============================================
echo   粤游通 启动中...
echo   解释器  %PYEXE%
echo   服务起来后自动打开 http://127.0.0.1:8000
echo   关闭本窗口即停止服务
echo ============================================

rem 端口被上次没关干净的服务占着时先清掉，否则 uvicorn 会直接报错退出
netstat -ano | findstr ":8000 " | findstr LISTENING >nul
if not errorlevel 1 (
  echo 端口 8000 已被占用，可能是上次没关干净，正在结束占用进程...
  for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000 " ^| findstr LISTENING') do taskkill /f /pid %%p >nul 2>&1
  timeout /t 1 >nul
)

"%PYEXE%" -c "import requests,fastapi,uvicorn,qrcode" 2>nul
if errorlevel 1 (
  echo 缺少依赖，正在安装，第一次会慢一些...
  "%PYEXE%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo 依赖安装失败，检查网络后手动执行：
    echo   "%PYEXE%" -m pip install -r requirements.txt
    pause
    exit /b 1
  )
)

rem 等几秒再开浏览器，避免先弹一个打不开的页面
start /b "" "%PYEXE%" -c "import time,webbrowser;time.sleep(4);webbrowser.open('http://127.0.0.1:8000')"

"%PYEXE%" main.py web
pause
