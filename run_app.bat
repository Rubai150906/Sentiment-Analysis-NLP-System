@echo off
title SentiMind AI Setup & Runner
cls
echo =====================================================================
echo                SentiMind AI - Auto Setup & Runner
echo =====================================================================
echo [OS Check] Windows System Detected.
echo.

:: 1. Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your system PATH.
    echo Please install Python 3.8+ from https://www.python.org/
    echo Make sure to check the box "Add Python to PATH" during installation.
    echo.
    pause
    exit /b
)

:: 2. Check if virtual environment exists, if not create it
if not exist "venv\" (
    echo [INFO] Virtual environment 'venv' not found. Creating it now...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b
    )
    echo [SUCCESS] Virtual environment 'venv' created successfully.
    echo.
)

:: 3. Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b
)
echo [SUCCESS] Virtual environment activated.
echo.

:: 4. Install requirements
echo [INFO] Installing/Updating required Python packages...
echo (This may take a moment on first run...)
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b
)
echo [SUCCESS] All dependencies verified and installed.
echo.

:: 5. Open browser in a separate thread
echo [INFO] Launching default web browser to http://localhost:5000 ...
start http://localhost:5000

:: 6. Launch Flask App
echo [INFO] Launching SentiMind AI Server...
echo (First boot will download the 66MB dataset and train the baseline model. Please wait...)
echo.
python app.py

pause
