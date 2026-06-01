# HospitalFlow — Dashboard Prédiction des Admissions

Système complet de prédiction des admissions hospitalières avec ML et dashboard intégré.

---

## 📁 Structure du Projet

```
hospitalflow/
│
├── CHU_Paris_Centre_dataset.csv        # Données d'entraînement
│
├── CHU_Prediction_Structure.ipynb        # Notebook ML (créé précédemment)
├── model_chu_structure.py               # Script ML modulaire
│
├── api_backend.py                      # 🆕 API FastAPI
├── dashboard_frontend.py                # 🆕 Dashboard Streamlit
├── retraining_pipeline.py               # 🆕 Réentraînement automatique
│
├── GUIDE_INTEGRATION.md                # 🆕 Guide complet d'intégration
├── README_DASHBOARD.md                 # 🆕 Ce fichier
│
├── Dockerfile                          # 🆕 Conteneurisation
├── docker-compose.yml                   # 🆕 Orchestration Docker
├── start.sh                             # 🆕 Script de démarrage
│
├── requirements.txt                     # Dépendances Python
│
├── data/                               # Données (créé automatiquement)
├── models/                             # Modèles sauvegardés
├── results/                            # Résultats et visualisations
└── logs/                               # Logs d'exécution
```

---

## 🚀 Démarrage Rapide

### Option 1: Docker (Recommandé)

```bash
# 1. Construire les images
docker-compose build

# 2. Démarrer les services
docker-compose up -d

# 3. Accéder aux services
# API:      http://localhost:8000
# Dashboard: http://localhost:8501
# Docs API: http://localhost:8000/docs
```

### Option 2: Manuel (Développement)

```bash
# 1. Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Entraîner les modèles (première fois)
python model_chu_structure.py

# 4. Démarrer l'API (Terminal 1)
uvicorn api_backend:app --reload

# 5. Démarrer le Dashboard (Terminal 2)
streamlit run dashboard_frontend.py
```

---

## 🎯 Fonctionnalités

### 🤖 Prédiction ML
- **Cibles**: Nombre de patients, chambres, personnel requis
- **Modèles**: XGBoost, Random Forest, Gradient Boosting
- **Features**: Temporelles (cycliques), météo, événements, grèves
- **Validation**: TimeSeriesSplit pour séries temporelles

### 📊 Dashboard Interactif
- **Prédictions quotidiennes** avec intervalles de confiance
- **Analyse hebdomadaire** et heatmap de charge
- **Gestion des ressources** (lits, personnel, équipements)
- **Alertes automatiques** en cas de surcharge prévue
- **Comparaison prédictions vs réel**

### 🔄 Réentraînement Automatique
- **Buffer de données** pour collecter les nouvelles observations
- **Seuil configurable** (défaut: 100 échantillons)
- **Déclenchement automatique** ou manuel
- **Backup des modèles** avant mise à jour
- **Historique des réentraînements**

---

## 📡 API Endpoints

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/` | GET | Statut de l'API |
| `/predict` | POST | Prédiction pour une date/service |
| `/predict/week` | POST | Prédictions pour une semaine |
| `/services` | GET | Liste des services |
| `/data/collect` | POST | Ajouter donnée réelle |
| `/data/buffer/status` | GET | Statut du buffer |
| `/model/retrain` | POST | Déclencher réentraînement |
| `/model/status` | GET | Statut des modèles |
| `/health` | GET | Health check |

### Exemple d'appel API

```bash
# Prédiction

curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2024-01-15T00:00:00",
    "service": "Urgences",
    "temperature": 5,
    "humidite": 80,
    "jour_semaine": 0,
    "mois": 1,
    "est_weekend": false
  }'
```

Réponse:
```json
{
  "date": "2024-01-15T00:00:00",
  "service": "Urgences",
  "patients_prevus": 245,
  "patients_min": 196,
  "patients_max": 294,
  "confiance": 0.87,
  "ressources": {
    "patients_prevus": 245,
    "chambres_requises": 61,
    "lits_requis": 98,
    "infirmieres_requises": 86,
    "medecins_requis": 20,
    "brancardiers_requis": 37,
    "salles_examens_requises": 49,
    "temps_attente_estime": 48
  },
  "alertes": ["⚠️ Manque de lits: 98 requis, 80 disponibles"],
  "recommandations": ["Activer le personnel de renfort"]
}
```

---

## 🎨 Intégration dans le Site Web

### Widget HTML/JavaScript

```html
<div id="chu-widget"></div>
<script>
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    date: new Date().toISOString(),
    service: 'Urgences',
    jour_semaine: new Date().getDay(),
    mois: new Date().getMonth() + 1
  })
})
.then(r => r.json())
.then(data => {
  document.getElementById('chu-widget').innerHTML = `
    <div class="chu-card">
      <h3>Prévisions aujourd'hui</h3>
      <p>Patients attendus: ${data.patients_prevus}</p>
      <p>Lits requis: ${data.ressources.lits_requis}</p>
    </div>
  `;
});
</script>
```

Voir `GUIDE_INTEGRATION.md` pour les détails complets (React, WordPress, etc.).

---

## 🔄 Workflow Réentraînement

```
1. Chaque jour → Saisie des données réelles dans le dashboard
     ↓
2. Données stockées dans data/new_data_buffer.csv
     ↓
3. Quand ≥100 échantillons accumulés
     ↓
4. Déclenchement réentraînement (auto ou manuel)
     ↓
5. Entraînement avec anciennes + nouvelles données
     ↓
6. Évaluation et comparaison des modèles
     ↓
7. Si meilleur RMSE → Mise à jour des modèles en production
     ↓
8. Prédictions plus précises !
```

---

## 🔧 Configuration

### Variables d'Environnement

```bash
# .env
MODE=api              # api, dashboard, retrain
API_PORT=8000
DASHBOARD_PORT=8501
MIN_SAMPLES_RETRAIN=100
MODEL_PATH=models/
DATA_PATH=data/
LOG_LEVEL=INFO
```

### Configuration par Service

```python
# Dans ModelConfig (api_backend.py)
class ModelConfig:
    target_column: str = 'Nb_Patients'
    test_size: float = 0.2
    n_splits_cv: int = 5
    min_samples_retrain: int = 100
```

---

## 🐛 Dépannage

### Problèmes Courants

**Erreur: Modèle non trouvé**
```bash
# Solution: Entraîner les modèles
python model_chu_structure.py
```

**Erreur: Port déjà utilisé**
```bash
# Trouver et arrêter le processus
lsof -i :8000  # ou netstat -ano | findstr :8000 (Windows)
kill -9 <PID>
```

**Erreur: CORS en production**
```python
# Dans api_backend.py, ajouter votre domaine
allow_origins=["https://votre-hopital.fr"]
```

### Logs

```bash
# Voir les logs
tail -f logs/retraining.log
docker-compose logs -f api
```

---

## 📊 Performance

### Recommandations

| Métrique | Valeur Actuelle | Objectif |
|----------|----------------|----------|
| RMSE Patients | ~15-20 | <15 |
| MAE Patients | ~12-15 | <10 |
| R² | ~0.85-0.90 | >0.90 |
| Latence API | <100ms | <50ms |

### Optimisation

- Utiliser Gunicorn avec 4+ workers en production
- Activer le caching Redis pour les prédictions fréquentes
- Compresser les modèles avec joblib (compress=3)

---

## 🔒 Sécurité

### Production

- [ ] HTTPS avec certificat valide
- [ ] Authentification JWT activée
- [ ] Restrictions IP (réseau interne)
- [ ] Logs d'audit activés
- [ ] Backup quotidien des modèles

Voir `GUIDE_INTEGRATION.md` section "Sécurité".

---

## 📚 Documentation

- `GUIDE_INTEGRATION.md` - Intégration complète dans site web
- `CHU_Prediction_Structure.ipynb` - Notebook ML détaillé
- `api_backend.py` - Documentation inline des endpoints
- `http://localhost:8000/docs` - Documentation API auto-générée (Swagger)

---

## 🤝 Support

Pour toute question ou problème:
1. Consulter `GUIDE_INTEGRATION.md`
2. Vérifier les logs dans `logs/`
3. Tester l'API avec `/docs`

---

## 📝 Licence

HospitalFlow - Usage interne uniquement.

---

**Dernière mise à jour**: 2024
**Version**: 1.0.0
