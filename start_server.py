"""
Script de démarrage unifié — HospitalFlow
Lance l'API (port 8000) puis le Dashboard (port 8501).
"""

import importlib.util
import subprocess
import sys
import time
import webbrowser
import urllib.request
import urllib.error
from pathlib import Path


def create_directories():
    for d in ["data", "data/buffer", "models", "results", "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)


def check_dependencies() -> bool:
    missing = [
        pkg for pkg in ["fastapi", "streamlit", "uvicorn", "xgboost"]
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        print(f"Dependances manquantes : {', '.join(missing)}")
        print("Lancez d'abord : pip install -r requirements.txt")
        return False
    return True


def start_api() -> subprocess.Popen:
    return subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "api_backend:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
    ])


def wait_for_api(max_attempts: int = 30) -> bool:
    for i in range(max_attempts):
        try:
            urllib.request.urlopen("http://localhost:8000/", timeout=1)
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(1)
            print(f"  API : tentative {i + 1}/{max_attempts}...", end="\r")
    print()
    return False


def start_dashboard():
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "dashboard_frontend.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
    ])


def main() -> int:
    print("=" * 50)
    print("  HospitalFlow — Dashboard ML")
    print("=" * 50)

    create_directories()

    if not check_dependencies():
        input("\nAppuyez sur Entree pour quitter...")
        return 1

    print("\nDemarrage de l'API sur http://localhost:8000")
    api_process = start_api()

    print("Attente du demarrage de l'API...")
    if wait_for_api():
        print("API prete.          ")
    else:
        print("Avertissement : API non accessible apres 30 secondes.")

    time.sleep(1)
    webbrowser.open("http://localhost:8501")
    webbrowser.open("http://localhost:8000/docs")

    print("Demarrage du Dashboard sur http://localhost:8501\n")
    try:
        start_dashboard()
    except KeyboardInterrupt:
        pass
    finally:
        print("\nArret de l'API...")
        api_process.terminate()
        try:
            api_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            api_process.kill()

    print("Services arretes.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"\nErreur : {e}")
        input("\nAppuyez sur Entree pour quitter...")
        sys.exit(1)
