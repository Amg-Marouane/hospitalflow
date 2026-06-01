"""
Script d'initialisation des modèles — HospitalFlow
Crée les modèles initiaux à partir du dataset
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("INITIALISATION DES MODÈLES CHU")
print("="*60)

# Créer les répertoires
Path('models').mkdir(exist_ok=True)
Path('data').mkdir(exist_ok=True)

# Charger les données
print("\n📊 Chargement des données...")
df = pd.read_csv('CHU_Paris_Centre_dataset.csv')
print(f"   Dataset: {df.shape[0]} lignes × {df.shape[1]} colonnes")

# Features temporelles
df['Date'] = pd.to_datetime(df['Date'])
df['jour_sin'] = np.sin(2 * np.pi * df['Num_Jour_Semaine'] / 7)
df['jour_cos'] = np.cos(2 * np.pi * df['Num_Jour_Semaine'] / 7)
df['mois_sin'] = np.sin(2 * np.pi * df['Mois'] / 12)
df['mois_cos'] = np.cos(2 * np.pi * df['Mois'] / 12)
df['days_since_start'] = (df['Date'] - df['Date'].min()).dt.days

# Encoder les catégorielles
le_service = LabelEncoder()
df['Service_encoded'] = le_service.fit_transform(df['Service'].astype(str))

# Sélection des features
feature_cols = [
    'Num_Jour_Semaine', 'Mois', 'Année', 'Est_Weekend', 'Est_Férié',
    'En_Grève', 'Température_°C', 'Humidité_%', 'Indice_AQI_Pollution',
    'Facteur_Grippe', 'Facteur_Chaleur', 'jour_sin', 'jour_cos',
    'mois_sin', 'mois_cos', 'days_since_start', 'Service_encoded'
]

# Filtrer les colonnes existantes
feature_cols = [c for c in feature_cols if c in df.columns]
print(f"\n🔧 Features utilisées: {len(feature_cols)}")

X = df[feature_cols].fillna(df[feature_cols].median())
y_patients = df['Nb_Patients'].values

# Split temporel
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y_patients[:split_idx], y_patients[split_idx:]

# Preprocessing
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n📈 Entraînement: {len(X_train)} échantillons")
print(f"🧪 Test: {len(X_test)} échantillons")

# Modèle Patients (XGBoost)
print("\n🤖 Entraînement modèle Patients (XGBoost)...")
model_patients = XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1
)
model_patients.fit(X_train_scaled, y_train)

# Évaluation
train_score = model_patients.score(X_train_scaled, y_train)
test_score = model_patients.score(X_test_scaled, y_test)
print(f"   Train R²: {train_score:.4f}")
print(f"   Test R²:  {test_score:.4f}")

# Modèle Chambres (Random Forest)
print("\n🤖 Entraînement modèle Chambres...")
y_chambres = (df['Nb_Patients'] * 0.25).astype(int).values  # Approximation
y_chambres_train = y_chambres[:split_idx]

model_chambres = RandomForestRegressor(
    n_estimators=50,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)
model_chambres.fit(X_train_scaled, y_chambres_train)

# Modèle Infirmières
print("\n🤖 Entraînement modèle Infirmières...")
y_infirmieres = (df['Nb_Patients'] * 0.35).astype(int).values
y_infirmieres_train = y_infirmieres[:split_idx]

model_infirmieres = RandomForestRegressor(
    n_estimators=50,
    max_depth=8,
    random_state=43,
    n_jobs=-1
)
model_infirmieres.fit(X_train_scaled, y_infirmieres_train)

# Sauvegarder les modèles
print("\n💾 Sauvegarde des modèles...")
joblib.dump(model_patients, 'models/best_model_XGBoost.joblib')
joblib.dump(model_chambres, 'models/model_chambres.joblib')
joblib.dump(model_infirmieres, 'models/model_infirmieres.joblib')
joblib.dump(scaler, 'models/preprocessor.joblib')
joblib.dump(le_service, 'models/service_encoder.joblib')

# Sauvegarder les noms de features
with open('models/feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_cols))

print("\n✅ Modèles sauvegardés:")
print("   - models/best_model_XGBoost.joblib")
print("   - models/model_chambres.joblib")
print("   - models/model_infirmieres.joblib")
print("   - models/preprocessor.joblib")

# Créer le fichier init pour marquer l'initialisation
with open('models/.initialized', 'w') as f:
    f.write(f"Initialized at: {pd.Timestamp.now()}\n")

print("\n" + "="*60)
print("INITIALISATION TERMINÉE!")
print("="*60)
print("\nVous pouvez maintenant démarrer l'API:")
print("   uvicorn api_backend:app --reload")
print("\nEt le dashboard:")
print("   streamlit run dashboard_frontend.py")
