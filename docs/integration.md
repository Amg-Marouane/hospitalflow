# HospitalFlow — Guide d'Intégration

Guide complet pour intégrer le modèle ML dans le site web de l'hôpital.

---

## 📋 Table des Matières

1. [Architecture Globale](#architecture-globale)
2. [Prérequis](#prérequis)
3. [Installation](#installation)
4. [Déploiement Backend](#déploiement-backend)
5. [Intégration Frontend](#intégration-frontend)
6. [Mise à Jour des Données](#mise-à-jour-des-données)
7. [Sécurité](#sécurité)
8. [Monitoring](#monitoring)

---

## 🏗️ Architecture Globale

```
┌─────────────────────────────────────────────────────────────────┐
│                         UTILISATEURS                           │
│  (Médecins, Infirmiers, Planificateurs, Administrateurs)        │
└──────────────────────┬──────────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────────┐
│                    FRONTEND                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │   React     │  │  Streamlit   │  │  Site Web Hôpital    │   │
│  │   (SPA)     │  │  (Interne)   │  │  (Intégration)      │   │
│  └─────────────┘  └──────────────┘  └──────────────────────┘   │
└──────────────────────┬──────────────────────────────────────────┘
                       │ HTTP / HTTPS
┌──────────────────────▼──────────────────────────────────────────┐
│                    API BACKEND                                  │
│  ┌────────────────────────────────────────────────────────┐    │
│  │              FastAPI (Port 8000)                       │    │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐    │    │
│  │  │  Prédiction │  │   Données    │  │  Modèles    │    │    │
│  │  │    /predict │  │   /data      │  │  /model     │    │    │
│  │  └─────────────┘  └──────────────┘  └─────────────┘    │    │
│  └────────────────────────────────────────────────────────┘    │
└──────────────────────┬──────────────────────────────────────────┘
                       │
       ┌───────────────┼───────────────┐
       │               │               │
┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
│   Modèles   │ │   Données   │ │   Logs      │
│  ML (.joblib)│ │  CSV/DB     │ │  Fichiers   │
└─────────────┘ └─────────────┘ └─────────────┘
```

---

## ✅ Prérequis

### Serveur Requis
- **CPU**: 4+ cœurs
- **RAM**: 8GB+ (16GB recommandé)
- **Stockage**: 50GB SSD
- **OS**: Linux (Ubuntu 20.04+) ou Windows Server 2019+

### Logiciels
- Python 3.9+
- Node.js 16+ (si React frontend)
- Nginx ou Apache (reverse proxy)
- PostgreSQL ou MySQL (optionnel, pour stockage structuré)

---

## 🚀 Installation

### Étape 1: Cloner/Transférer le Projet

```bash
# Créer le répertoire du projet
mkdir -p /opt/chu-dashboard
cd /opt/chu-dashboard

# Transférer les fichiers du projet
# (scp, git clone, ou copie directe)
```

### Étape 2: Environnement Python

```bash
# Créer environnement virtuel
python3 -m venv venv
source venv/bin/activate  # Linux
# ou: venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Ajouter les dépendances API
pip install fastapi uvicorn streamlit plotly requests
```

### Étape 3: Structure des Répertoires

```bash
mkdir -p data models results logs
chmod 755 data models results logs
```

---

## 🔧 Déploiement Backend (API)

### Option A: Démarrage Manuel (Développement)

```bash
# Terminal 1: Démarrer l'API
python api_backend.py

# L'API sera accessible sur http://localhost:8000

# Terminal 2: Démarrer le dashboard (optionnel)
streamlit run dashboard_frontend.py
```

### Option B: Déploiement Production avec Gunicorn

```bash
# Installer gunicorn
pip install gunicorn

# Créer fichier de configuration gunicorn
cat > gunicorn.conf.py << 'EOF'
bind = "0.0.0.0:8000"
workers = 4
worker_class = "uvicorn.workers.UvicornWorker"
timeout = 120
keepalive = 5
errorlog = "logs/gunicorn_error.log"
accesslog = "logs/gunicorn_access.log"
EOF

# Démarrer
nohup gunicorn api_backend:app -c gunicorn.conf.py &
```

### Option C: Docker (Recommandé pour Production)

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data models results logs

EXPOSE 8000

CMD ["uvicorn", "api_backend:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./logs:/app/logs
    environment:
      - PYTHONUNBUFFERED=1
    restart: unless-stopped

  dashboard:
    build: .
    command: streamlit run dashboard_frontend.py --server.port 8501 --server.address 0.0.0.0
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    depends_on:
      - api
    restart: unless-stopped
```

```bash
# Démarrer avec Docker Compose
docker-compose up -d
```

---

## 🎨 Intégration Frontend

### Option 1: Dashboard Streamlit (Rapide)

Streamlit est parfait pour un dashboard interne:

```bash
streamlit run dashboard_frontend.py --server.port 8501
```

Accessible sur: `http://localhost:8501`

### Option 2: Intégration dans le Site Web Existant

#### A. Intégration React/Vue/Angular

```javascript
// Exemple React: src/components/PredictionWidget.jsx
import React, { useState, useEffect } from 'react';

const API_URL = 'http://localhost:8000';

const PredictionWidget = () => {
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);

  const fetchPrediction = async () => {
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          date: new Date().toISOString(),
          service: 'Urgences',
          temperature: 15,
          humidite: 70,
          jour_semaine: new Date().getDay(),
          mois: new Date().getMonth() + 1
        })
      });
      const data = await response.json();
      setPrediction(data);
    } catch (error) {
      console.error('Erreur:', error);
    }
    setLoading(false);
  };

  return (
    <div className="prediction-widget">
      <h2>Prédiction du Jour</h2>
      <button onClick={fetchPrediction} disabled={loading}>
        {loading ? 'Chargement...' : 'Obtenir Prédiction'}
      </button>
      {prediction && (
        <div className="prediction-results">
          <p>Patients prévus: {prediction.patients_prevus}</p>
          <p>Confiance: {(prediction.confiance * 100).toFixed(1)}%</p>
          {/* ... */}
        </div>
      )}
    </div>
  );
};

export default PredictionWidget;
```

#### B. Intégration HTML/JavaScript Simple

```html
<!-- Intégration dans une page existante -->
<div id="chu-prediction-widget"></div>

<script>
const API_URL = 'http://localhost:8000';

async function loadPrediction() {
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        date: new Date().toISOString(),
        service: 'Urgences',
        temperature: 15,
        humidite: 70,
        jour_semaine: new Date().getDay(),
        mois: new Date().getMonth() + 1,
        est_weekend: [0,6].includes(new Date().getDay())
      })
    });
    
    const data = await response.json();
    
    document.getElementById('chu-prediction-widget').innerHTML = `
      <div class="chu-card">
        <h3>🏥 Prévisions aujourd'hui</h3>
        <div class="chu-metrics">
          <div class="chu-metric">
            <span class="chu-value">${data.patients_prevus}</span>
            <span class="chu-label">Patients attendus</span>
          </div>
          <div class="chu-metric">
            <span class="chu-value">${data.ressources.lits_requis}</span>
            <span class="chu-label">Lits requis</span>
          </div>
        </div>
        ${data.alertes.length > 0 ? `
          <div class="chu-alerts">
            ${data.alertes.map(a => `<div class="chu-alert">${a}</div>`).join('')}
          </div>
        ` : ''}
      </div>
    `;
  } catch (error) {
    console.error('Erreur:', error);
    document.getElementById('chu-prediction-widget').innerHTML = `
      <div class="chu-error">Service de prédiction temporairement indisponible</div>
    `;
  }
}

// Charger au démarrage
loadPrediction();
// Rafraîchir toutes les heures
setInterval(loadPrediction, 3600000);
</script>

<style>
.chu-card {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  padding: 20px;
  border-radius: 10px;
  font-family: Arial, sans-serif;
}
.chu-metrics {
  display: flex;
  gap: 20px;
  margin: 15px 0;
}
.chu-metric {
  text-align: center;
}
.chu-value {
  display: block;
  font-size: 2em;
  font-weight: bold;
}
.chu-label {
  font-size: 0.9em;
  opacity: 0.9;
}
.chu-alert {
  background: rgba(255,0,0,0.3);
  padding: 10px;
  border-radius: 5px;
  margin: 5px 0;
}
</style>
```

#### C. Intégration WordPress

```php
// shortcode-chu-prediction.php
// Ajouter dans functions.php du thème ou plugin

function chu_prediction_shortcode() {
    ob_start();
    ?>
    <div id="chu-prediction-container"></div>
    <script>
    // Même code JavaScript qu'au-dessus
    </script>
    <?php
    return ob_get_clean();
}
add_shortcode('chu_prediction', 'chu_prediction_shortcode');
```

Dans l'éditeur WordPress:
```
[chu_prediction]
```

---

## 🔄 Mise à Jour des Données (Réentraînement)

### Flux de Données

```
1. Données quotidiennes saisies dans le dashboard
2. Stockage temporaire dans data/new_data_buffer.csv
3. Quand ≥100 échantillons accumulés
4. Déclenchement automatique ou manuel du réentraînement
5. Le modèle est mis à jour avec les nouvelles données
6. Les prédictions deviennent plus précises
```

### Méthodes de Collecte

#### A. Saisie Manuelle (Dashboard)
- Via l'onglet "Mise à Jour des Données" du dashboard Streamlit

#### B. Import Automatique (SI Hôpital)

```python
# connect_his.py - Connexion au SI Hospitalier
import pandas as pd
from sqlalchemy import create_engine

def import_from_his():
    """Importe les données depuis le SI de l'hôpital"""
    # Configuration connexion BD hospitalière
    engine = create_engine('postgresql://user:pass@hopital-db:5432/his')

    query = """
    SELECT
        date_admission as Date,
        service,
        COUNT(*) as Nb_Patients,
        AVG(delai_attente) as Delai_Attente_Min
    FROM admissions
    WHERE date_admission >= CURRENT_DATE - INTERVAL '1 day'
    GROUP BY date_admission, service
    """

    df = pd.read_sql(query, engine)
    df.to_csv('data/his_export.csv', index=False)
    return df

# Exécuter quotidiennement (cron)
if __name__ == "__main__":
    import_from_his()
```

#### C. API pour Alimentation Externe

```python
# Endpoint pour recevoir données d'autres systèmes

@app.post("/data/external")
def receive_external_data(data: dict):
    """
    Reçoit les données d'un autre système (SI, IoT, etc.)
    """
    # Validation
    required_fields = ['date', 'service', 'nb_patients']
    if not all(field in data for field in required_fields):
        raise HTTPException(400, "Champs manquants")

    # Ajouter au buffer
    data_collector.add_data_point(NewDataPoint(**data))

    return {"status": "received", "buffer_size": data_collector.get_buffer_size()}
```

### Planification Automatique

```bash
# Crontab - Exécuter tous les jours à 3h du matin
0 3 * * * cd /opt/chu-dashboard && /opt/chu-dashboard/venv/bin/python retraining_pipeline.py >> logs/cron.log 2>&1
```

Ou utiliser le planificateur intégré:

```python
# scheduler.py
from apscheduler.schedulers.background import BackgroundScheduler
from retraining_pipeline import run_scheduled_retraining

scheduler = BackgroundScheduler()
scheduler.add_job(
    run_scheduled_retraining,
    'cron',
    hour=3,  # Tous les jours à 3h
    minute=0
)
scheduler.start()
```

---

## 🔒 Sécurité

### 1. Authentification JWT

```python
# Ajouter dans api_backend.py
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

@app.post("/predict")
def predict(
    request: PredictionRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    # Vérifier le token JWT
    token = credentials.credentials
    if not verify_token(token):
        raise HTTPException(401, "Non autorisé")
    # ... suite
```

### 2. HTTPS avec Nginx

```nginx
# /etc/nginx/sites-available/chu-dashboard
server {
    listen 443 ssl;
    server_name prediction.chu-paris.fr;

    ssl_certificate /etc/letsencrypt/live/prediction.chu-paris.fr/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/prediction.chu-paris.fr/privkey.pem;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /dashboard/ {
        proxy_pass http://localhost:8501/;
        proxy_set_header Host $host;
    }
}
```

### 3. Restrictions IP

```python
# Dans api_backend.py
from fastapi import Request

ALLOWED_IPS = ['10.0.0.0/8', '172.16.0.0/12']  # Réseaux internes

@app.middleware("http")
async def ip_filter(request: Request, call_next):
    client_ip = request.client.host
    if not is_ip_allowed(client_ip, ALLOWED_IPS):
        return JSONResponse(status_code=403, content={"detail": "IP non autorisée"})
    return await call_next(request)
```

---

## 📊 Monitoring

### Logs et Alertes

```python
# monitoring.py
import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration

sentry_sdk.init(
    dsn="https://xxx@sentry.io/yyy",
    integrations=[LoggingIntegration()],
    traces_sample_rate=1.0,
)

# Les erreurs seront automatiquement envoyées à Sentry
```

### Health Check

```python
@app.get("/health")
def health_check():
    """Endpoint pour monitoring (UptimeRobot, etc.)"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "models_loaded": len(model_manager.models),
        "api_version": "1.0.0"
    }
```

### Métriques avec Prometheus

```python
# prometheus_metrics.py
from prometheus_client import Counter, Histogram, generate_latest

prediction_requests = Counter('prediction_requests_total', 'Total predictions')
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction latency')

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

---

## 🎯 Checklist de Déploiement

- [ ] Serveur configuré avec Python 3.9+
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] Modèles ML chargés dans `models/`
- [ ] API démarrée et accessible
- [ ] Dashboard Streamlit testé
- [ ] Intégration front-end validée
- [ ] HTTPS configuré
- [ ] Authentification mise en place
- [ ] Sauvegardes automatiques configurées
- [ ] Monitoring actif
- [ ] Documentation utilisateur rédigée

---

## 📞 Support

En cas de problème:
1. Vérifier les logs: `tail -f logs/gunicorn_error.log`
2. Vérifier l'API: `curl http://localhost:8000/health`
3. Vérifier les modèles: `ls -la models/`
4. Redémarrer les services: `docker-compose restart`

---

## 📚 Ressources Supplémentaires

- Documentation FastAPI: https://fastapi.tiangolo.com/
- Documentation Streamlit: https://docs.streamlit.io/
- Sécurité APIs: https://oauth.net/2/
- Déploiement Docker: https://docs.docker.com/
