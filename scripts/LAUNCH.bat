@echo off
chcp 65001 >nul
cd /d "%~dp0\.."

echo ========================================
echo   HospitalFlow - Dashboard ML
echo ========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo Python n'est pas installe. Installez Python 3.9+ depuis python.org
    pause
    exit /b 1
)

python start_server.py
pause
