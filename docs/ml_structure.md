# HospitalFlow — Architecture ML

## Structure du Projet ML

Ce projet a été restructuré avec une architecture professionnelle de Machine Learning.

---

## 📁 Fichiers

### 1. `CHU_Prediction_Structure.ipynb` (Notebook Principal)
Notebook Jupyter bien structuré avec 13 sections :

| Section | Description |
|---------|-------------|
| 1. Configuration et Imports | Setup initial |
| 2. Classe de Configuration | Paramètres centralisés |
| 3. Chargement des Données | Import CSV |
| 4. Exploration Rapide | Analyse des données |
| 5. Ingénierie des Caractéristiques | Features cycliques |
| 6. Pipeline de Preprocessing | Standardisation + Encoding |
| 7. Définition des Modèles | 5 modèles de régression |
| 8. Entraînement et Évaluation | Cross-validation |
| 9. Comparaison des Résultats | Tableaux et graphiques |
| 10. Analyse du Meilleur Modèle | Feature importance |
| 11. Sauvegarde des Modèles | Export joblib |
| 12. Prédiction sur Nouvelles Données | Fonction predict |
| 13. Résumé Final | Récapitulatif |

### 2. `model_chu_structure.py` (Script Python)
Version script du notebook avec classes Python :

```
📦 Classes principales:
├── ModelConfig          → Configuration centralisée
├── DataLoader           → Chargement et validation
├── FeatureEngineer      → Feature engineering
├── Preprocessor         → Pipeline sklearn
├── ModelTrainer         → Entraînement multi-modèles
├── Visualizer           → Graphiques matplotlib
└── CHUPredictionPipeline → Pipeline complet
```

---

## 🏗️ Architecture

### Design Patterns Utilisés

1. **Dataclass pour la configuration** : Paramètres centralisés
2. **Classes avec responsabilité unique** : Chaque classe a un rôle précis
3. **Pipeline sklearn** : Preprocessing reproductible
4. **TimeSeriesSplit** : Validation croisée adaptée aux séries temporelles
5. **Encodage cyclique** : Préservation de la cyclicité (jour/mois)

### Modèles Comparés

| Modèle | Description |
|--------|-------------|
| XGBoost | Gradient boosting optimisé |
| RandomForest | Forêt aléatoire |
| GradientBoosting | Gradient boosting sklearn |
| Ridge | Régression ridge (régularisée) |
| Lasso | Régression lasso (sélection features) |

---

## 📊 Résultats Générés

Après exécution, les fichiers suivants sont créés :

```
📁 models/
├── best_model_[nom].joblib   → Meilleur modèle sauvegardé
└── preprocessor.joblib        → Pipeline de preprocessing

📁 results/
├── metrics.json               → Métriques de tous les modèles
├── model_comparison.png       → Graphique comparatif
├── predictions_analysis.png   → Analyse des prédictions
└── feature_importance.png     → Top features importantes
```

---

## 🚀 Utilisation

### Option 1: Notebook Jupyter

```bash
jupyter notebook CHU_Prediction_Structure.ipynb
```

Exécuter les cellules dans l'ordre (de 1 à 13).

### Option 2: Script Python

```bash
python model_chu_structure.py
```

Ou importer les classes :

```python
from model_chu_structure import CHUPredictionPipeline, ModelConfig

# Configuration
config = ModelConfig(target_column='Nb_Patients')

# Pipeline
pipeline = CHUPredictionPipeline(config)
results = pipeline.run('CHU_Paris_Centre_dataset.csv')
```

### Option 3: Prédiction sur Nouvelles Données

```python
# Charger modèle sauvegardé
import joblib

model = joblib.load('models/best_model_XGBoost.joblib')
preprocessor = joblib.load('models/preprocessor.joblib')

# Préparer nouvelles données
predictions = pipeline.predict(new_data)
```

---

## 🎯 Améliorations par Rapport à l'Ancien Modèle

| Aspect | Ancien | Nouveau |
|--------|--------|---------|
| **Structure** | Code en bloc | Classes Python |
| **Validation** | Simple split | TimeSeriesSplit |
| **Preprocessing** | Manuel | Pipeline sklearn |
| **Modèles** | XGBoost seul | 5 modèles comparés |
| **Features** | Basiques | Encodage cyclique |
| **Sauvegarde** | Non | joblib + JSON |
| **Documentation** | Minimale | Docstrings + README |
| **Réutilisabilité** | Faible | Fonctions modulaires |

---

## 📈 Métriques Calculées

Pour chaque modèle :
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient de détermination)
- **CV RMSE** (Cross-validation sur séries temporelles)

---

## 🔧 Dépendances

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
joblib
```

---

## 💡 Conseils d'Utilisation

1. **Changer le target** : Modifier `target_column` dans `ModelConfig`
2. **Ajouter un modèle** : Éditer `get_models()` dans `ModelTrainer`
3. **Modifier le split** : Ajuster `test_size` dans la configuration
4. **Grid Search** : Remplacer les modèles par des `GridSearchCV`
5. **Features** : Ajouter des colonnes dans `get_feature_columns()`

---

## 📧 Contact

HospitalFlow - Prédiction des Admissions
