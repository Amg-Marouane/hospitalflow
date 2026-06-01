"""
Backend API — HospitalFlow
FastAPI + MLflow pour servir les prédictions
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
import json
from typing import List, Dict, Optional
import uvicorn
from enum import Enum

app = FastAPI(
    title="HospitalFlow - API Prédiction",
    description="API pour prédiction des admissions et ressources hospitalières",
    version="1.0.0"
)

# CORS pour le frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifier l'URL du frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# MODÈLES DE DONNÉES (Pydantic)
# ============================================================================

class Service(str, Enum):
    """Services hospitaliers"""
    URGENCES = "Urgences"
    CARDIOLOGIE = "Cardiologie"
    PNEUMOLOGIE = "Pneumologie"
    NEUROLOGIE = "Neurologie"
    ORTHOPEDIE = "Orthopédie"
    PEDIATRIE = "Pédiatrie"
    ONCOLOGIE = "Oncologie"

class PredictionRequest(BaseModel):
    """Requête de prédiction"""
    date: datetime
    service: Service
    temperature: float = 15.0
    humidite: float = 70.0
    jour_semaine: int  # 0=Lundi, 6=Dimanche
    mois: int          # 1-12
    est_weekend: bool = False
    est_ferie: bool = False
    en_greve: bool = False
    facteur_grippe: float = 1.0
    facteur_chaleur: float = 1.0
    indice_pollution: int = 50

class ResourcePrediction(BaseModel):
    """Prédiction des ressources nécessaires"""
    patients_prevus: int
    chambres_requises: int
    lits_requis: int
    infirmieres_requises: int
    medecins_requis: int
    brancardiers_requis: int
    salles_examens_requises: int
    temps_attente_estime: int  # minutes

class PredictionResponse(BaseModel):
    """Réponse de prédiction"""
    date: datetime
    service: str
    patients_prevus: int
    patients_min: int
    patients_max: int
    confiance: float  # 0-1
    ressources: ResourcePrediction
    alertes: List[str]
    recommandations: List[str]

class NewDataPoint(BaseModel):
    """Nouvelle donnée pour réentraînement"""
    date: datetime
    service: Service
    nb_patients_reel: int
    chambres_occupees: int
    lits_occupees: int
    infirmieres_presentes: int
    medecins_presentes: int
    delai_attente_moyen: float
    temperature: float
    humidite: float
    est_greve: bool = False
    evenement_special: Optional[str] = None

class RetrainingStatus(BaseModel):
    """Statut du réentraînement"""
    en_cours: bool
    dernier_entrainement: Optional[datetime]
    nombre_echantillons: int
    rmse_actuel: Optional[float]
    rmse_precedent: Optional[float]

# ============================================================================
# CHARGEMENT DES MODÈLES
# ============================================================================

class ModelManager:
    """Gestionnaire de modèles ML"""

    def __init__(self):
        self.models = {}
        self.preprocessor = None
        self.feature_engineer = None
        self.dernier_chargement = None
        self.mode_demo = False
        self.load_models()

    def load_models(self):
        """Charge les modèles sauvegardés"""
        try:
            self.models['patients'] = joblib.load('models/best_model_XGBoost.joblib')
            self.models['chambres'] = joblib.load('models/model_chambres.joblib')
            self.models['infirmieres'] = joblib.load('models/model_infirmieres.joblib')
            self.preprocessor = joblib.load('models/preprocessor.joblib')
            self.dernier_chargement = datetime.now()
            self.mode_demo = False
            print("✅ Modèles chargés avec succès")
        except Exception as e:
            print(f"⚠️ Modèles non trouvés: {e}")
            print("🎮 Mode DÉMO activé (prédictions simulées)")
            self._init_dummy_models()

    def _init_dummy_models(self):
        """Modèles factices pour développement"""
        self.models['patients'] = None
        self.models['chambres'] = None
        self.models['infirmieres'] = None
        self.mode_demo = True
        self.dernier_chargement = datetime.now()

    def predict_demo(self, request_data: dict) -> dict:
        """Génère des prédictions simulées pour la démo"""
        import random

        # Facteurs influençant la prédiction
        base_patients = 200
        service_multipliers = {
            'Urgences': 1.2, 'Cardiologie': 0.9, 'Pneumologie': 0.8,
            'Neurologie': 0.7, 'Orthopédie': 0.85, 'Pédiatrie': 0.75,
            'Oncologie': 0.6
        }

        # Calcul simulé
        service_mult = service_multipliers.get(request_data.get('service', 'Urgences'), 1.0)
        weekend_factor = 1.3 if request_data.get('est_weekend') else 1.0
        greve_factor = 0.7 if request_data.get('en_greve') else 1.0

        # Prédiction patients
        prediction = base_patients * service_mult * weekend_factor * greve_factor
        prediction += random.gauss(0, 20)  # Bruit aléatoire

        patients_prevus = max(50, int(prediction))
        confiance = random.uniform(0.75, 0.92)

        return {
            'patients_prevus': patients_prevus,
            'patients_min': int(patients_prevus * 0.8),
            'patients_max': int(patients_prevus * 1.2),
            'confiance': round(confiance, 2)
        }

    def reload(self):
        """Recharge les modèles"""
        self.load_models()

model_manager = ModelManager()

# ============================================================================
# LOGIQUE MÉTIER
# ============================================================================

class ResourceCalculator:
    """Calculateur de ressources basé sur les prédictions"""

    @staticmethod
    def calculate_resources(nb_patients: int, service: str) -> ResourcePrediction:
        """Calcule les ressources nécessaires"""

        # Ratios selon le service (à ajuster selon les données réelles)
        ratios = {
            'Urgences': {'lits': 0.4, 'chambres': 0.25, 'medecins': 0.08,
                        'infirmieres': 0.35, 'brancardiers': 0.15, 'examens': 0.2},
            'Cardiologie': {'lits': 0.5, 'chambres': 0.35, 'medecins': 0.1,
                           'infirmieres': 0.4, 'brancardiers': 0.1, 'examens': 0.3},
            'default': {'lits': 0.35, 'chambres': 0.25, 'medecins': 0.08,
                       'infirmieres': 0.3, 'brancardiers': 0.1, 'examens': 0.15}
        }

        ratio = ratios.get(service, ratios['default'])

        return ResourcePrediction(
            patients_prevus=nb_patients,
            lits_requis=int(np.ceil(nb_patients * ratio['lits'])),
            chambres_requises=int(np.ceil(nb_patients * ratio['chambres'])),
            medecins_requis=int(np.ceil(nb_patients * ratio['medecins'])),
            infirmieres_requises=int(np.ceil(nb_patients * ratio['infirmieres'])),
            brancardiers_requis=int(np.ceil(nb_patients * ratio['brancardiers'])),
            salles_examens_requises=int(np.ceil(nb_patients * ratio['examens'])),
            temps_attente_estime=int(30 + nb_patients * 2)  # Formule simplifiée
        )

    @staticmethod
    def generate_alertes(resources: ResourcePrediction,
                        disponibilites: Dict) -> List[str]:
        """Génère des alertes si besoin > disponibilité"""
        alertes = []

        if resources.lits_requis > disponibilites.get('lits_disponibles', 100):
            alertes.append(f"⚠️ Manque de lits: {resources.lits_requis} requis, "
                          f"{disponibilites.get('lits_disponibles', 0)} disponibles")

        if resources.infirmieres_requises > disponibilites.get('infirmieres', 50):
            alertes.append(f"⚠️ Manque d'infirmières: {resources.infirmieres_requises} requis")

        if resources.temps_attente_estime > 120:
            alertes.append(f"🚨 Temps d'attente critique estimé: {resources.temps_attente_estime}min")

        return alertes

class DataCollector:
    """Collecte et stocke les nouvelles données"""

    def __init__(self, buffer_file='data/new_data_buffer.csv'):
        self.buffer_file = buffer_file
        self._init_buffer()

    def _init_buffer(self):
        """Initialise le fichier buffer"""
        import os
        if not os.path.exists(self.buffer_file):
            pd.DataFrame(columns=[
                'date', 'service', 'nb_patients', 'chambres', 'lits',
                'infirmieres', 'medecins', 'delai_attente'
            ]).to_csv(self.buffer_file, index=False)

    def add_data_point(self, data: NewDataPoint):
        """Ajoute un nouveau point de données"""
        new_row = pd.DataFrame([{
            'date': data.date,
            'service': data.service,
            'nb_patients': data.nb_patients_reel,
            'chambres': data.chambres_occupees,
            'lits': data.lits_occupees,
            'infirmieres': data.infirmieres_presentes,
            'medecins': data.medecins_presentes,
            'delai_attente': data.delai_attente_moyen
        }])

        new_row.to_csv(self.buffer_file, mode='a', header=False, index=False)
        return True

    def get_buffer_size(self) -> int:
        """Retourne le nombre d'échantillons en attente"""
        try:
            df = pd.read_csv(self.buffer_file)
            return len(df)
        except:
            return 0

    def flush_buffer(self):
        """Vide le buffer (appelé après réentraînement)"""
        self._init_buffer()

data_collector = DataCollector()

# ============================================================================
# ENDPOINTS API
# ============================================================================

@app.get("/")
def root():
    """Page d'accueil"""
    return {
        "message": "HospitalFlow API - Prédiction des Admissions",
        "version": "1.0.0",
        "status": "opérationnel",
        "dernier_chargement_modeles": model_manager.dernier_chargement
    }

@app.get("/services")
def get_services():
    """Liste des services disponibles"""
    return {
        "services": [service.value for service in Service],
        "nombre": len(Service)
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Prédit le nombre de patients et les ressources nécessaires
    pour une date et un service donnés
    """
    try:
        # Préparation des features
        features = pd.DataFrame([{
            'Date': request.date,
            'Service': request.service.value,
            'Température_°C': request.temperature,
            'Humidité_%': request.humidite,
            'Num_Jour_Semaine': request.jour_semaine,
            'Mois': request.mois,
            'Est_Weekend': request.est_weekend,
            'Est_Férié': request.est_ferie,
            'En_Grève': request.en_greve,
            'Facteur_Grippe': request.facteur_grippe,
            'Facteur_Chaleur': request.facteur_chaleur,
            'Indice_AQI_Pollution': request.indice_pollution
        }])

        # Prédiction
        if model_manager.mode_demo:
            # Mode démo: utiliser le simulateur
            demo_result = model_manager.predict_demo(request.dict())
            prediction = demo_result['patients_prevus']
            patients_min = demo_result['patients_min']
            patients_max = demo_result['patients_max']
            confiance = demo_result['confiance']
        else:
            # Mode production: utiliser les vrais modèles
            # Note: implémenter le preprocessing et la prédiction réelle ici
            prediction = 200
            patients_min = int(prediction * 0.8)
            patients_max = int(prediction * 1.2)
            confiance = 0.85

        # Intervalle de confiance (±20% pour l'exemple)
        patients_min = int(prediction * 0.8)
        patients_max = int(prediction * 1.2)

        # Calcul des ressources
        resources = ResourceCalculator.calculate_resources(int(prediction),
                                                             request.service.value)

        # Alertes (avec valeurs fictives de disponibilité)
        alertes = ResourceCalculator.generate_alertes(resources, {
            'lits_disponibles': 150,
            'infirmieres': 40
        })

        # Recommandations
        recommandations = []
        if patients_max > 250:
            recommandations.append("Activer le personnel de renfort")
            recommandations.append("Préparer les lits d'overflow")
        if request.est_weekend:
            recommandations.append("Réduire le personnel administratif")

        return PredictionResponse(
            date=request.date,
            service=request.service.value,
            patients_prevus=int(prediction),
            patients_min=patients_min,
            patients_max=patients_max,
            confiance=confiance,
            ressources=resources,
            alertes=alertes,
            recommandations=recommandations
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/week")
def predict_week(start_date: datetime, service: Service):
    """
    Prédit pour toute une semaine
    """
    predictions = []
    for i in range(7):
        date = start_date + timedelta(days=i)
        request = PredictionRequest(
            date=date,
            service=service,
            jour_semaine=date.weekday(),
            mois=date.month
        )
        pred = predict(request)
        predictions.append(pred)

    return {
        "periode": f"{start_date.date()} - {(start_date + timedelta(days=6)).date()}",
        "service": service.value,
        "predictions": predictions,
        "total_patients_prevus": sum(p.patients_prevus for p in predictions)
    }

@app.post("/data/collect")
def collect_new_data(data: NewDataPoint):
    """
    Collecte une nouvelle donnée réelle pour réentraînement futur
    """
    success = data_collector.add_data_point(data)
    buffer_size = data_collector.get_buffer_size()

    return {
        "status": "succès" if success else "échec",
        "données_en_attente": buffer_size,
        "message": f"Donnée ajoutée. {buffer_size} échantillons en attente de réentraînement."
    }

@app.get("/data/buffer/status")
def get_buffer_status():
    """Statut du buffer de données"""
    return {
        "echantillons_en_attente": data_collector.get_buffer_size(),
        "seuil_reentrainement": 100,
        "pret_pour_reentrainement": data_collector.get_buffer_size() >= 100
    }

@app.post("/model/retrain", response_model=RetrainingStatus)
def trigger_retraining(background_tasks: BackgroundTasks):
    """
    Déclenche le réentraînement du modèle avec les nouvelles données
    """
    buffer_size = data_collector.get_buffer_size()

    if buffer_size < 100:
        raise HTTPException(
            status_code=400,
            detail=f"Pas assez de données: {buffer_size}/100 requis"
        )

    # Lancer le réentraînement en arrière-plan
    background_tasks.add_task(_retrain_models)

    return RetrainingStatus(
        en_cours=True,
        dernier_entrainement=datetime.now(),
        nombre_echantillons=buffer_size,
        rmse_actuel=None,
        rmse_precedent=None
    )

def _retrain_models():
    """Fonction de réentraînement (exécutée en arrière-plan)"""
    print("🔄 Réentraînement en cours...")

    # Ici: charger les nouvelles données + anciennes données
    # Réentraîner les modèles
    # Sauvegarder les nouveaux modèles
    # Vider le buffer

    # Simulation
    import time
    time.sleep(10)
    data_collector.flush_buffer()
    model_manager.reload()

    print("✅ Réentraînement terminé")

@app.get("/model/status")
def get_model_status():
    """Statut des modèles"""
    return {
        "modeles_charges": list(model_manager.models.keys()),
        "dernier_chargement": model_manager.dernier_chargement,
        "statut": "prêt" if model_manager.models else "indisponible"
    }

@app.post("/model/reload")
def reload_models():
    """Force le rechargement des modèles"""
    model_manager.reload()
    return {"status": "succès", "modeles": list(model_manager.models.keys())}

# ============================================================================
# DÉMARRAGE
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
