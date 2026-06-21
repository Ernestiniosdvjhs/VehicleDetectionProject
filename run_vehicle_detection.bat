@echo off
title Vehicle Detection System
color 0A

echo ========================================
echo   Vehicle Detection System
echo   Full Pipeline
echo ========================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found!
    echo Please install Python 3.10+
    pause
    exit /b 1
)

:: Activate venv
if exist venv310\Scripts\activate (
    call venv310\Scripts\activate
) else (
    echo [WARNING] Virtual environment not found
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\activate
    pip install -r requirements.txt
)

:: Install dependencies if needed
echo [INFO] Checking dependencies...
pip show ultralytics >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing dependencies...
    pip install -r requirements.txt
)

:: Check data
if not exist data\splits\train.json (
    echo [WARNING] Data not found!
    echo [INFO] Downloading data...
    python scripts\download_data.py
)

:: Run pipeline
echo.
echo [INFO] Starting pipeline...
python run_pipeline.py

pause