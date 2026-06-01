"""
Module de prédiction des admissions hospitalières — HospitalFlow
Architecture professionnelle avec pipelines et modèles comparatifs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import joblib
import json
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso

# XGBoost
from xgboost import XGBRegressor

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


@dataclass
class ModelConfig:
    """Configuration du modèle"""
    target_column: str = 'Nb_Patients'
    date_column: str = 'Date'
    test_size: float = 0.2
    random_state: int = 42
    n_splits_cv: int = 5
    models_dir: str = 'models'
    results_dir: str = 'results'


class DataLoader:
    """Chargement et validation des données"""

    def __init__(self, config: ModelConfig):
        self.config = config

    def load(self, filepath: str) -> pd.DataFrame:
        """Charge le dataset CSV"""
        print(f"Chargement des données depuis: {filepath}")
        df = pd.read_csv(filepath)
        print(f"Dataset chargé: {df.shape[0]} lignes, {df.shape[1]} colonnes")
        return df

    def validate(self, df: pd.DataFrame) -> bool:
        """Valide la structure des données"""
        required = [self.config.target_column, self.config.date_column]
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes: {missing}")
        print("Validation des données: OK")
        return True


class FeatureEngineer:
    """Ingénierie des caractéristiques temporelles et catégorielles"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.label_encoders: Dict[str, LabelEncoder] = {}

    def parse_date(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse et enrichit la colonne date"""
        df = df.copy()
        df[self.config.date_column] = pd.to_datetime(df[self.config.date_column])

        # Caractéristiques temporelles cycliques (sin/cos pour préserver la cyclicité)
        df['day_sin'] = np.sin(2 * np.pi * df['Num_Jour_Semaine'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['Num_Jour_Semaine'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['Mois'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['Mois'] / 12)
        df['week_sin'] = np.sin(2 * np.pi * df['Semaine_Année'] / 53)
        df['week_cos'] = np.cos(2 * np.pi * df['Semaine_Année'] / 53)

        # Features temporelles supplémentaires
        df['days_since_start'] = (df[self.config.date_column] - df[self.config.date_column].min()).dt.days
        df['is_month_start'] = df[self.config.date_column].dt.is_month_start.astype(int)
        df['is_month_end'] = df[self.config.date_column].dt.is_month_end.astype(int)

        return df

    def encode_categorical(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """Encode les variables catégorielles"""
        df = df.copy()
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
        """Classifie les colonnes par type"""
        # Colonnes à exclure
        exclude = [self.config.target_column, self.config.date_column, 'Total_Patients_Jour_CHU',
                   'Événement_Mondial', 'Type_Événement', 'Journée_OMS', 'Hôpital', 'Région',
                   'Type_Établissement', 'Service', 'Jour_Semaine', 'Nom_Mois', 'Saison', 'Periode']

        numeric_cols = []
        categorical_cols = []

        for col in df.columns:
            if col in exclude:
                continue
            if df[col].dtype in ['int64', 'float64']:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)

        return numeric_cols, categorical_cols, exclude


class Preprocessor:
    """Pipeline de préprocessing complet"""

    def __init__(self, numeric_cols: List[str], categorical_cols: List[str]):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.preprocessor = self._build_pipeline()

    def _build_pipeline(self) -> ColumnTransformer:
        """Construit le pipeline de preprocessing"""
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_cols),
                ('cat', categorical_transformer, self.categorical_cols)
            ],
            remainder='drop'
        )

        return preprocessor

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit et transforme les données"""
        return self.preprocessor.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforme les données"""
        return self.preprocessor.transform(X)


class ModelTrainer:
    """Entraînement et évaluation des modèles"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}
        self.best_model: Optional[Any] = None
        self.best_model_name: Optional[str] = None

    def get_models(self) -> Dict[str, Any]:
        """Définit les modèles à comparer"""
        return {
            'XGBoost': XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.config.random_state,
                n_jobs=-1
            ),
            'RandomForest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.config.random_state,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=self.config.random_state
            ),
            'Ridge': Ridge(alpha=1.0, random_state=self.config.random_state),
            'Lasso': Lasso(alpha=0.1, random_state=self.config.random_state, max_iter=2000)
        }

    def evaluate_model(self, model: Any, X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray, model_name: str) -> Dict:
        """Évalue un modèle avec métriques complètes"""
        # Entraînement
        model.fit(X_train, y_train)

        # Prédictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        # Métriques
        metrics = {
            'model_name': model_name,
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'cv_rmse_mean': None,
            'cv_rmse_std': None
        }

        # Cross-validation temporelle
        try:
            tscv = TimeSeriesSplit(n_splits=self.config.n_splits_cv)
            cv_scores = cross_val_score(model, X_train, y_train,
                                        cv=tscv, scoring='neg_root_mean_squared_error',
                                        n_jobs=-1)
            metrics['cv_rmse_mean'] = -cv_scores.mean()
            metrics['cv_rmse_std'] = cv_scores.std()
        except Exception as e:
            print(f"  CV warning pour {model_name}: {e}")

        return metrics, y_pred_test

    def train_all(self, X_train: np.ndarray, X_test: np.ndarray,
                  y_train: np.ndarray, y_test: np.ndarray) -> Dict:
        """Entraîne et compare tous les modèles"""
        print("\n" + "="*60)
        print("ENTRAÎNEMENT DES MODÈLES")
        print("="*60)

        self.models = self.get_models()
        best_score = float('inf')

        for name, model in self.models.items():
            print(f"\nEntraînement: {name}...")
            metrics, predictions = self.evaluate_model(
                model, X_train, X_test, y_train, y_test, name
            )
            self.results[name] = {
                'metrics': metrics,
                'model': model,
                'predictions': predictions
            }

            # Affichage des résultats
            print(f"  Test RMSE: {metrics['test_rmse']:.2f}")
            print(f"  Test MAE:  {metrics['test_mae']:.2f}")
            print(f"  Test R²:   {metrics['test_r2']:.4f}")
            if metrics['cv_rmse_mean']:
                print(f"  CV RMSE:   {metrics['cv_rmse_mean']:.2f} (+/- {metrics['cv_rmse_std']*2:.2f})")

            # Sélection du meilleur modèle (basé sur CV RMSE)
            if metrics['cv_rmse_mean'] and metrics['cv_rmse_mean'] < best_score:
                best_score = metrics['cv_rmse_mean']
                self.best_model = model
                self.best_model_name = name

        print("\n" + "="*60)
        print(f"MEILLEUR MODÈLE: {self.best_model_name}")
        print("="*60)

        return self.results

    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """Extrait l'importance des features du meilleur modèle"""
        if self.best_model is None:
            raise ValueError("Aucun modèle entraîné")

        importance = None
        model = self.best_model

        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)

        if importance is not None:
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importance)],
                'importance': importance
            }).sort_values('importance', ascending=False)
            return importance_df

        return pd.DataFrame()


class Visualizer:
    """Visualisations des résultats"""

    def __init__(self, config: ModelConfig):
        self.config = config
        Path(config.results_dir).mkdir(exist_ok=True)

    def plot_predictions(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
        """Graphique des prédictions vs réel"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.5)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                     'r--', lw=2)
        axes[0].set_xlabel('Valeurs Réelles')
        axes[0].set_ylabel('Prédictions')
        axes[0].set_title(f'Prédictions vs Réel - {model_name}')
        axes[0].grid(True, alpha=0.3)

        # Résidus
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Prédictions')
        axes[1].set_ylabel('Résidus')
        axes[1].set_title('Graphique des Résidus')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.config.results_dir}/predictions_{model_name}.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

    def plot_feature_importance(self, importance_df: pd.DataFrame, top_n: int = 20):
        """Graphique d'importance des features"""
        plt.figure(figsize=(10, 8))
        top_features = importance_df.head(top_n)

        sns.barplot(data=top_features, y='feature', x='importance')
        plt.title(f'Top {top_n} Features Importantes')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig(f"{self.config.results_dir}/feature_importance.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

    def plot_model_comparison(self, results: Dict):
        """Comparaison des modèles"""
        metrics_df = pd.DataFrame([
            {
                'Model': name,
                'RMSE': res['metrics']['test_rmse'],
                'MAE': res['metrics']['test_mae'],
                'R²': res['metrics']['test_r2']
            }
            for name, res in results.items()
        ])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # RMSE
        sns.barplot(data=metrics_df, x='Model', y='RMSE', ax=axes[0])
        axes[0].set_title('RMSE (plus petit = mieux)')
        axes[0].tick_params(axis='x', rotation=45)

        # MAE
        sns.barplot(data=metrics_df, x='Model', y='MAE', ax=axes[1])
        axes[1].set_title('MAE (plus petit = mieux)')
        axes[1].tick_params(axis='x', rotation=45)

        # R²
        sns.barplot(data=metrics_df, x='Model', y='R²', ax=axes[2])
        axes[2].set_title('R² (plus grand = mieux)')
        axes[2].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(f"{self.config.results_dir}/model_comparison.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

        return metrics_df


class CHUPredictionPipeline:
    """Pipeline complet de prédiction CHU"""

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.data_loader = DataLoader(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.model_trainer = ModelTrainer(self.config)
        self.visualizer = Visualizer(self.config)
        self.preprocessor: Optional[Preprocessor] = None
        self.feature_names: List[str] = []

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prépare les données pour l'entraînement"""
        print("\n" + "="*60)
        print("PRÉPARATION DES DONNÉES")
        print("="*60)

        # Validation
        self.data_loader.validate(df)

        # Feature engineering
        df = self.feature_engineer.parse_date(df)

        # Classification des colonnes
        numeric_cols, categorical_cols, exclude = self.feature_engineer.get_feature_columns(df)
        print(f"Features numériques: {len(numeric_cols)}")
        print(f"Features catégorielles: {len(categorical_cols)}")

        # Encode les catégorielles
        df = self.feature_engineer.encode_categorical(df, categorical_cols)

        # Séparation X/y
        X = df[numeric_cols + categorical_cols]
        y = df[self.config.target_column].values

        # Stockage des noms de features
        self.feature_names = numeric_cols + categorical_cols

        # Split temporel (respecte l'ordre chronologique)
        split_idx = int(len(X) * (1 - self.config.test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Preprocessing
        self.preprocessor = Preprocessor(numeric_cols, categorical_cols)
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)

        print(f"Train: {X_train_processed.shape}, Test: {X_test_processed.shape}")

        return X_train_processed, X_test_processed, y_train, y_test

    def run(self, filepath: str) -> Dict:
        """Exécute le pipeline complet"""
        start_time = datetime.now()
        print("="*60)
        print("PIPELINE DE PRÉDICTION CHU PARIS CENTRE")
        print("="*60)
        print(f"Démarré à: {start_time}")

        # Chargement
        df = self.data_loader.load(filepath)

        # Préparation
        X_train, X_test, y_train, y_test = self.prepare_data(df)

        # Entraînement
        results = self.model_trainer.train_all(X_train, X_test, y_train, y_test)

        # Visualisations
        print("\nGénération des visualisations...")
        best_result = results[self.model_trainer.best_model_name]
        self.visualizer.plot_predictions(y_test, best_result['predictions'],
                                          self.model_trainer.best_model_name)

        # Importance des features
        importance_df = self.model_trainer.get_feature_importance(self.feature_names)
        if not importance_df.empty:
            self.visualizer.plot_feature_importance(importance_df)
            print("\nTop 10 features importantes:")
            print(importance_df.head(10).to_string(index=False))

        # Comparaison des modèles
        metrics_df = self.visualizer.plot_model_comparison(results)
        print("\n" + "="*60)
        print("COMPARAISON DES MODÈLES")
        print("="*60)
        print(metrics_df.to_string(index=False))

        # Sauvegarde
        self.save_results(results)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        print("\n" + "="*60)
        print(f"Pipeline terminé en {duration:.2f} secondes")
        print("="*60)

        return results

    def save_results(self, results: Dict):
        """Sauvegarde les modèles et résultats"""
        Path(self.config.models_dir).mkdir(exist_ok=True)

        # Sauvegarde du meilleur modèle
        if self.model_trainer.best_model:
            model_path = f"{self.config.models_dir}/best_model_{self.model_trainer.best_model_name}.joblib"
            joblib.dump(self.model_trainer.best_model, model_path)
            print(f"\nModèle sauvegardé: {model_path}")

        # Sauvegarde du preprocessor
        if self.preprocessor:
            preprocessor_path = f"{self.config.models_dir}/preprocessor.joblib"
            joblib.dump(self.preprocessor.preprocessor, preprocessor_path)

        # Sauvegarde des métriques
        metrics_summary = {
            name: res['metrics'] for name, res in results.items()
        }
        with open(f"{self.config.results_dir}/metrics.json", 'w') as f:
            json.dump(metrics_summary, f, indent=2, default=str)

        print(f"Résultats sauvegardés dans: {self.config.results_dir}/")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Fait des prédictions sur de nouvelles données"""
        if self.model_trainer.best_model is None:
            raise ValueError("Le modèle n'a pas été entraîné")

        df = self.feature_engineer.parse_date(df)
        numeric_cols, categorical_cols, _ = self.feature_engineer.get_feature_columns(df)
        df = self.feature_engineer.encode_categorical(df, categorical_cols)

        X = df[numeric_cols + categorical_cols]
        X_processed = self.preprocessor.transform(X)

        return self.model_trainer.best_model.predict(X_processed)


def main():
    """Point d'entrée principal"""
    # Configuration
    config = ModelConfig(
        target_column='Nb_Patients',
        date_column='Date',
        test_size=0.2,
        random_state=42
    )

    # Pipeline
    pipeline = CHUPredictionPipeline(config)

    # Exécution
    results = pipeline.run('CHU_Paris_Centre_dataset.csv')

    return results


if __name__ == "__main__":
    results = main()
