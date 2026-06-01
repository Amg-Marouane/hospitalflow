#!/bin/bash
# Script de demarrage — HospitalFlow
set -e

cd "$(dirname "$0")/.."

echo "=========================================="
echo "  HospitalFlow - Dashboard ML"
echo "=========================================="

mkdir -p data/buffer models results logs

if [ ! -f "models/best_model_XGBoost.joblib" ]; then
    echo "Avertissement : modeles non trouves dans models/"
    echo "Entrainement initial : python init_models.py"
fi

case "${MODE:-all}" in
    api)
        echo "Demarrage de l'API sur http://localhost:8000 ..."
        uvicorn api_backend:app --host 0.0.0.0 --port 8000 --reload
        ;;
    dashboard)
        echo "Demarrage du Dashboard sur http://localhost:8501 ..."
        streamlit run dashboard_frontend.py --server.port 8501 --server.address 0.0.0.0
        ;;
    retrain)
        echo "Execution du reentrainement..."
        python retraining_pipeline.py
        ;;
    all)
        echo "Demarrage complet (API + Dashboard)..."
        uvicorn api_backend:app --host 0.0.0.0 --port 8000 &
        API_PID=$!
        echo "  API demarree (PID: $API_PID) sur http://localhost:8000"
        sleep 3
        echo "  Dashboard sur http://localhost:8501"
        streamlit run dashboard_frontend.py --server.port 8501 --server.address 0.0.0.0
        kill "$API_PID" 2>/dev/null
        ;;
    *)
        echo "Usage: MODE=[api|dashboard|retrain|all] ./scripts/start.sh"
        exit 1
        ;;
esac
