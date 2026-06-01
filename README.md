# HospitalFlow — Prédiction des Admissions Hospitalières

Système de machine learning pour la prédiction des flux de patients, des ressources nécessaires et des besoins en personnel hospitalier.

---

## Aperçu

Ce projet fournit une solution complète de prédiction hospitalière combinant :

- **5 modèles ML comparatifs** (XGBoost, Random Forest, Gradient Boosting, Ridge, Lasso)
- **API REST** (FastAPI) pour servir les prédictions en temps réel
- **Dashboard interactif** (Streamlit) pour la visualisation et la gestion
- **Réentraînement automatique** sur nouvelles données collectées
- **Déploiement Docker** prêt pour la production

### Cibles de prédiction

| Cible | Description |
|-------|-------------|
| `Nb_Patients` | Nombre de patients attendus par service |
| `Chambres_Requises` | Chambres/lits nécessaires |
| `Infirmières_Requises` | Personnel soignant requis |

### Facteurs d'entrée

- **Temporels** : jour de la semaine, mois (encodage cyclique sin/cos)
- **Météo** : température, humidité, indice de pollution AQI
- **Événements** : grèves, jours fériés, épidémies de grippe, vagues de chaleur
- **Service** : Urgences, Cardiologie, Pneumologie, Neurologie, Orthopédie, Pédiatrie, Oncologie

---

## Structure du projet

```
hospitalflow/
├── api_backend.py          # API REST FastAPI (port 8000)
├── dashboard_frontend.py   # Dashboard Streamlit (port 8501)
├── model_chu_structure.py  # Pipeline ML complet (5 modèles)
├── retraining_pipeline.py  # Réentraînement automatique incrémental
├── init_models.py          # Initialisation et entraînement initial
├── start_server.py         # Script de démarrage unifié
│
├── notebooks/              # Analyse exploratoire & expérimentations
│   ├── CHU_Prediction_Structure.ipynb   # Workflow ML complet (13 sections)
│   ├── XGB_model.ipynb                  # Expérimentations XGBoost
│   └── model_prediction.ipynb           # Notebook de prédiction
│
├── data/
│   ├── raw/                             # Données d'entraînement (ne pas modifier)
│   │   ├── CHU_Paris_Centre_dataset.csv
│   │   └── CHU_Paris_Centre_dataset.xlsx
│   └── buffer/                          # Buffer de nouvelles données (runtime)
│
├── models/                 # Modèles entraînés (.joblib) — généré, non versionné
├── results/                # Visualisations & métriques — généré, non versionné
├── logs/                   # Logs d'exécution — non versionné
│
├── tests/
│   └── test_integration.py # Tests d'intégration API (7 endpoints)
│
├── scripts/
│   ├── LAUNCH.bat          # Démarrage Windows (double-clic)
│   ├── run_dashboard.bat   # Dashboard seul (Windows)
│   └── start.sh            # Démarrage Linux/macOS
│
├── docs/
│   ├── dashboard.md        # Référence API & Dashboard
│   ├── ml_structure.md     # Architecture ML & pipeline
│   └── integration.md      # Guide d'intégration systèmes hospitaliers
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Démarrage rapide

### Prérequis

- Python 3.9+
- pip

### Installation

```bash
# Cloner le dépôt
git clone https://github.com/<votre-compte>/hospitalflow.git
cd hospitalflow

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate      # Linux/macOS
# ou
venv\Scripts\activate         # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### Lancer l'application

**Option 1 — Script unifié (recommandé)**

```bash
python start_server.py
```

Démarre l'API (port 8000) et le Dashboard (port 8501) automatiquement.

**Option 2 — Windows (double-clic)**

```
scripts/LAUNCH.bat
```

**Option 3 — Services séparés**

```bash
# Terminal 1 — API
uvicorn api_backend:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Dashboard
streamlit run dashboard_frontend.py --server.port 8501
```

**Option 4 — Docker**

```bash
docker-compose up --build
```

### Accès

| Service | URL |
|---------|-----|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| Documentation API (Swagger) | http://localhost:8000/docs |

---

## Entraîner les modèles

Si les modèles ne sont pas encore générés (dossier `models/` vide) :

```bash
python init_models.py
```

Les modèles seront sauvegardés dans `models/` et les métriques dans `results/`.

---

## API — Endpoints principaux

### Prédiction journalière

```bash
POST /predict
Content-Type: application/json

{
  "date": "2025-01-15T08:00:00",
  "service": "Urgences",
  "temperature": 5.0,
  "humidite": 80.0,
  "jour_semaine": 2,
  "mois": 1,
  "est_weekend": false,
  "est_ferie": false,
  "en_greve": false,
  "facteur_grippe": 1.5,
  "facteur_chaleur": 1.0,
  "indice_pollution": 60
}
```

**Réponse :**
```json
{
  "date": "2025-01-15T08:00:00",
  "service": "Urgences",
  "patients_prevus": 247,
  "patients_min": 198,
  "patients_max": 296,
  "confiance": 0.87,
  "ressources": {
    "lits_requis": 99,
    "chambres_requises": 62,
    "medecins_requis": 20,
    "infirmieres_requises": 86,
    "temps_attente_estime": 524
  },
  "alertes": ["⚠️ Manque de lits: 99 requis, 80 disponibles"],
  "recommandations": ["Activer le personnel de renfort"]
}
```

### Prédiction hebdomadaire

```bash
POST /predict/week?start_date=2025-01-13T00:00:00&service=Urgences
```

### Autres endpoints

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/` | GET | Statut de l'API |
| `/services` | GET | Liste des services disponibles |
| `/predict` | POST | Prédiction journalière |
| `/predict/week` | POST | Prédiction sur 7 jours |
| `/data/collect` | POST | Soumettre une observation réelle |
| `/data/buffer/status` | GET | Statut du buffer de réentraînement |
| `/model/retrain` | POST | Déclencher le réentraînement |
| `/model/status` | GET | État des modèles chargés |
| `/model/reload` | POST | Recharger les modèles depuis le disque |

---

## Architecture ML

### Pipeline

```
DataLoader → FeatureEngineer → Preprocessor → ModelTrainer → ModelEvaluator
```

### Modèles comparés

| Modèle | Description |
|--------|-------------|
| **XGBoost** | Gradient boosting optimisé (modèle principal) |
| Random Forest | Ensemble de 100 arbres |
| Gradient Boosting | Boosting scikit-learn |
| Ridge | Régression linéaire L2 |
| Lasso | Régression linéaire L1 |

### Features engineering

- **Encodage cyclique** : `sin(2π × jour/7)`, `cos(2π × jour/7)` pour conserver la périodicité
- **One-hot encoding** : service hospitalier
- **Normalisation** : StandardScaler sur variables continues

### Validation

- `TimeSeriesSplit` (5 folds) — respecte l'ordre temporel, pas de data leakage
- Métriques : RMSE, MAE, R²

---

## Réentraînement automatique

Le système collecte automatiquement les observations réelles via `/data/collect` dans un buffer. Quand le buffer atteint **100 échantillons**, le réentraînement peut être déclenché :

```bash
POST /model/retrain
```

Le nouveau modèle remplace l'ancien uniquement si le RMSE s'améliore de plus de 5%. L'ancien modèle est sauvegardé automatiquement dans `models/backup_*/`.

---

## Configuration

Copier `.env.example` en `.env` et ajuster les valeurs :

```bash
cp .env.example .env
```

Variables clés :

| Variable | Défaut | Description |
|----------|--------|-------------|
| `API_HOST` | `0.0.0.0` | Hôte de l'API |
| `API_PORT` | `8000` | Port de l'API |
| `DASHBOARD_PORT` | `8501` | Port du dashboard |
| `MIN_SAMPLES_RETRAIN` | `100` | Seuil de réentraînement |
| `RMSE_IMPROVEMENT_THRESHOLD` | `0.05` | Seuil d'amélioration (5%) |

---

## Tests

```bash
# Installer pytest si besoin
pip install pytest

# Lancer les tests (API doit être démarrée)
python -m pytest tests/test_integration.py -v
```

Les 7 tests couvrent : health check, prédiction, prédiction hebdomadaire, collecte de données, statut du buffer, réentraînement, statut des modèles.

---

## Déploiement Docker

```bash
# Construction et démarrage
docker-compose up --build -d

# Vérification
docker-compose ps
docker-compose logs -f

# Arrêt
docker-compose down
```

Les services exposent :
- `api` → port 8000
- `dashboard` → port 8501

---

## Stack technique

| Couche | Technologies |
|--------|-------------|
| ML | scikit-learn, XGBoost, joblib |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit, Plotly |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Déploiement | Docker, Docker Compose, Gunicorn |
| Notebooks | Jupyter |

---

## Documentation complémentaire

- [docs/dashboard.md](docs/dashboard.md) — Référence API & fonctionnalités du dashboard
- [docs/ml_structure.md](docs/ml_structure.md) — Architecture ML & structure des notebooks
- [docs/integration.md](docs/integration.md) — Guide d'intégration aux systèmes hospitaliers (React, WordPress, IS)

---

## Licence

Projet académique / usage interne — HospitalFlow.
