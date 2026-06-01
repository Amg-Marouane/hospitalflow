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

if not exist venv (
    echo Creation de l'environnement virtuel...
    python -m venv venv
    if errorlevel 1 (
        echo Erreur lors de la creation de l'environnement virtuel
        pause
        exit /b 1
    )
)

call venv\Scripts\activate

echo Installation des dependances...
pip install -q -r requirements.txt

if not exist data\buffer mkdir data\buffer
if not exist models mkdir models
if not exist results mkdir results
if not exist logs mkdir logs

echo.
echo Demarrage de l'API sur http://localhost:8000 ...
start "CHU API" cmd /k "cd /d \"%~dp0..\" && call venv\Scripts\activate && uvicorn api_backend:app --host 0.0.0.0 --port 8000 --reload"

echo Attente de l'API (5 secondes)...
timeout /t 5 /nobreak >nul

echo Demarrage du Dashboard sur http://localhost:8501 ...
echo.
streamlit run dashboard_frontend.py --server.port 8501 --server.address 0.0.0.0

echo.
echo Services arretes.
pause
