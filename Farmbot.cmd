@echo off
setlocal
chcp 65001 >nul
set "FARMBOT_STABLE_ROOT=%~dp0"
set "PYTHONUTF8=1"

if exist "%FARMBOT_STABLE_ROOT%.venv\Scripts\python.exe" (
    set "PYTHONHOME="
    set "PYTHONPATH=%FARMBOT_STABLE_ROOT%src"
    set "EASYOCR_MODULE_PATH=%FARMBOT_STABLE_ROOT%data\.cache\easyocr"
    set "YOLO_CONFIG_DIR=%FARMBOT_STABLE_ROOT%data\.cache\ultralytics"
    "%FARMBOT_STABLE_ROOT%.venv\Scripts\python.exe" -m farmbot.main %*
) else if exist "%FARMBOT_STABLE_ROOT%.runtime\python\python.exe" (
    set "PYTHONHOME=%FARMBOT_STABLE_ROOT%.runtime\python"
    set "PYTHONPATH=%FARMBOT_STABLE_ROOT%src;%FARMBOT_STABLE_ROOT%.deps;%FARMBOT_STABLE_ROOT%.runtime\packages"
    set "PYTHONNOUSERSITE=1"
    set "EASYOCR_MODULE_PATH=%FARMBOT_STABLE_ROOT%.runtime\easyocr"
    set "YOLO_CONFIG_DIR=%FARMBOT_STABLE_ROOT%.runtime\ultralytics"
    "%FARMBOT_STABLE_ROOT%.runtime\python\python.exe" -P -m farmbot.main %*
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo Python bulunamadi. Once kurulumu calistirin:
        echo   powershell -ExecutionPolicy Bypass -File scripts\setup_deps.ps1
        if "%~1"=="" pause
        exit /b 1
    )
    set "PYTHONHOME="
    set "PYTHONPATH=%FARMBOT_STABLE_ROOT%src"
    set "EASYOCR_MODULE_PATH=%FARMBOT_STABLE_ROOT%data\.cache\easyocr"
    set "YOLO_CONFIG_DIR=%FARMBOT_STABLE_ROOT%data\.cache\ultralytics"
    python -m farmbot.main %*
)

set "FARMBOT_STABLE_EXIT=%ERRORLEVEL%"
if "%~1"=="" if not "%FARMBOT_STABLE_EXIT%"=="0" pause
exit /b %FARMBOT_STABLE_EXIT%
