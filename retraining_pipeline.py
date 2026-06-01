"""
Pipeline de Réentraînement Automatique
Gère l'intégration des nouvelles données et le réentraînement des modèles
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta
from pathlib import Path
import logging
from typing import Dict, Tuple, Optional

# ML
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/retraining.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class RetrainingPipeline:
    """
    Pipeline complet pour le réentraînement incrémental des modèles CHU
    """

    def __init__(self,
                 data_dir: str = 'data',
                 models_dir: str = 'models',
                 min_samples: int = 100,
                 threshold_rmse_improvement: float = 0.05):
        """
        Args:
            data_dir: Répertoire des données
            models_dir: Répertoire des modèles
            min_samples: Nombre minimum d'échantillons pour réentraîner
            threshold_rmse_improvement: Seuil d'amélioration RMSE pour accepter nouveau modèle
        """
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.min_samples = min_samples
        self.threshold_rmse_improvement = threshold_rmse_improvement

        # Fichiers
        self.main_dataset = self.data_dir / 'CHU_Paris_Centre_dataset.csv'
        self.buffer_file = self.data_dir / 'new_data_buffer.csv'
        self.backup_dir = self.models_dir / 'backups'

        # Création des répertoires
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.backup_dir.mkdir(exist_ok=True)
        Path('logs').mkdir(exist_ok=True)

        # Historique des réentraînements
        self.retraining_history = self._load_retraining_history()

    def _load_retraining_history(self) -> pd.DataFrame:
        """Charge l'historique des réentraînements"""
        history_file = self.data_dir / 'retraining_history.csv'
        if history_file.exists():
            return pd.read_csv(history_file)
        return pd.DataFrame(columns=[
            'date', 'modele', 'rmse_avant', 'rmse_apres',
            'nb_echantillons', 'duree_secondes', 'succes'
        ])

    def check_new_data(self) -> Tuple[int, pd.DataFrame]:
        """
        Vérifie s'il y a assez de nouvelles données pour réentraîner

        Returns:
            (nombre_échantillons, dataframe des nouvelles données)
        """
        if not self.buffer_file.exists():
            return 0, pd.DataFrame()

        try:
            new_data = pd.read_csv(self.buffer_file)
            return len(new_data), new_data
        except Exception as e:
            logger.error(f"Erreur lecture buffer: {e}")
            return 0, pd.DataFrame()

    def prepare_training_data(self, new_data: pd.DataFrame) -> pd.DataFrame:
        """
        Prépare les données en combinant anciennes et nouvelles
        """
        logger.info("Préparation des données d'entraînement...")

        # Charger le dataset principal
        if self.main_dataset.exists():
            main_data = pd.read_csv(self.main_dataset)
            logger.info(f"Dataset principal: {len(main_data)} échantillons")
        else:
            main_data = pd.DataFrame()
            logger.warning("Aucun dataset principal trouvé")

        # Standardiser les colonnes
        new_data = self._standardize_columns(new_data)

        # Combiner les datasets
        combined = pd.concat([main_data, new_data], ignore_index=True)

        # Supprimer les doublons (basé sur Date + Service)
        if 'Date' in combined.columns and 'Service' in combined.columns:
            combined = combined.drop_duplicates(subset=['Date', 'Service'], keep='last')

        logger.info(f"Dataset combiné: {len(combined)} échantillons")
        return combined

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardise les noms de colonnes"""
        column_mapping = {
            'nb_patients_reel': 'Nb_Patients',
            'chambres_occupees': 'Chambres_Occupees',
            'lits_occupees': 'Lits_Occupes',
            'infirmieres_presentes': 'Personnel_Disponible',
            'medecins_presentes': 'Medecins_Presents',
            'delai_attente_moyen': 'Delai_Attente_Min'
        }
        return df.rename(columns=column_mapping)

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering pour le réentraînement"""
        df = df.copy()

        # Parse dates
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df['Jour_Semaine_Num'] = df['Date'].dt.dayofweek
            df['Mois'] = df['Date'].dt.month
            df['Annee'] = df['Date'].dt.year
            df['Jour_Annee'] = df['Date'].dt.dayofyear

        # Features cycliques
        if 'Jour_Semaine_Num' in df.columns:
            df['jour_sin'] = np.sin(2 * np.pi * df['Jour_Semaine_Num'] / 7)
            df['jour_cos'] = np.cos(2 * np.pi * df['Jour_Semaine_Num'] / 7)

        if 'Mois' in df.columns:
            df['mois_sin'] = np.sin(2 * np.pi * df['Mois'] / 12)
            df['mois_cos'] = np.cos(2 * np.pi * df['Mois'] / 12)

        return df

    def train_models(self, df: pd.DataFrame, target_col: str = 'Nb_Patients') -> Dict:
        """
        Entraîne tous les modèles et retourne les résultats
        """
        logger.info(f"Entraînement des modèles pour la cible: {target_col}")

        # Préparation des features
        df = self.feature_engineering(df)

        # Sélection des features
        feature_cols = [col for col in df.columns if col not in
                       [target_col, 'Date', 'Service', 'Hôpital']]

        # Filtrer les colonnes existantes
        feature_cols = [col for col in feature_cols if col in df.columns]

        if len(feature_cols) == 0:
            logger.error("Pas de features disponibles pour l'entraînement")
            return {}

        X = df[feature_cols].fillna(df[feature_cols].median())
        y = df[target_col].values

        # Split temporel
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Modèles à tester
        models = {
            'XGBoost': XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1
            ),
            'RandomForest': RandomForestRegressor(
                n_estimators=100, max_depth=10,
                random_state=42, n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=42
            )
        }

        results = {}
        best_model = None
        best_score = float('inf')

        for name, model in models.items():
            try:
                logger.info(f"Entraînement {name}...")

                # Entraînement
                model.fit(X_train, y_train)

                # Évaluation
                y_pred = model.predict(X_test)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)

                # Cross-validation temporelle
                tscv = TimeSeriesSplit(n_splits=5)
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=tscv, scoring='neg_root_mean_squared_error', n_jobs=-1
                )
                cv_rmse = -cv_scores.mean()

                results[name] = {
                    'model': model,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'cv_rmse': cv_rmse,
                    'feature_importance': dict(zip(feature_cols, model.feature_importances_))
                          if hasattr(model, 'feature_importances_') else {}
                }

                logger.info(f"  RMSE: {rmse:.2f}, CV RMSE: {cv_rmse:.2f}, R²: {r2:.4f}")

                # Sélection du meilleur modèle
                if cv_rmse < best_score:
                    best_score = cv_rmse
                    best_model = (name, model)

            except Exception as e:
                logger.error(f"Erreur entraînement {name}: {e}")

        return results, best_model

    def save_models(self, results: Dict, best_model_name: str,
                   combined_data: pd.DataFrame):
        """Sauvegarde les modèles et met à jour le dataset"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Sauvegarder backup des anciens modèles
        try:
            for model_file in self.models_dir.glob("*.joblib"):
                if 'backup' not in model_file.name:
                    backup_path = self.backup_dir / f"{model_file.stem}_{timestamp}{model_file.suffix}"
                    model_file.rename(backup_path)
                    logger.info(f"Backup créé: {backup_path}")
        except Exception as e:
            logger.warning(f"Impossible de créer les backups: {e}")

        # Sauvegarder les nouveaux modèles
        for name, result in results.items():
            if 'model' in result:
                model_path = self.models_dir / f"model_{name.lower()}_{timestamp}.joblib"
                joblib.dump(result['model'], model_path)
                logger.info(f"Modèle sauvegardé: {model_path}")

        # Sauvegarder le meilleur modèle comme 'best'
        if best_model_name and best_model_name in results:
            best_path = self.models_dir / "best_model_XGBoost.joblib"
            joblib.dump(results[best_model_name]['model'], best_path)
            logger.info(f"Meilleur modèle sauvegardé: {best_path}")

        # Mettre à jour le dataset principal
        combined_data.to_csv(self.main_dataset, index=False)
        logger.info(f"Dataset principal mis à jour: {self.main_dataset}")

        # Vider le buffer
        if self.buffer_file.exists():
            self.buffer_file.unlink()
            logger.info("Buffer vidé")

        return True

    def log_retraining(self, model_name: str, rmse_before: float,
                      rmse_after: float, n_samples: int,
                      duration: float, success: bool):
        """Enregistre l'historique des réentraînements"""
        new_entry = pd.DataFrame([{
            'date': datetime.now(),
            'modele': model_name,
            'rmse_avant': rmse_before,
            'rmse_apres': rmse_after,
            'nb_echantillons': n_samples,
            'duree_secondes': duration,
            'succes': success
        }])

        self.retraining_history = pd.concat(
            [self.retraining_history, new_entry], ignore_index=True
        )

        history_file = self.data_dir / 'retraining_history.csv'
        self.retraining_history.to_csv(history_file, index=False)

    def run(self) -> Dict:
        """
        Exécute le pipeline complet de réentraînement

        Returns:
            Statut et résultats du réentraînement
        """
        start_time = datetime.now()
        logger.info("=" * 60)
        logger.info("DÉMARRAGE DU RÉENTRAÎNEMENT")
        logger.info("=" * 60)

        # Vérifier s'il y a assez de données
        n_samples, new_data = self.check_new_data()
        if n_samples < self.min_samples:
            logger.info(f"Pas assez de données: {n_samples}/{self.min_samples}")
            return {
                'status': 'skipped',
                'message': f'Pas assez de données: {n_samples}/{self.min_samples}',
                'samples': n_samples
            }

        logger.info(f"Nouvelles données: {n_samples}")

        try:
            # Préparer les données
            combined_data = self.prepare_training_data(new_data)

            # Vérifier que nous avons bien la colonne cible
            if 'Nb_Patients' not in combined_data.columns:
                raise ValueError("Colonne 'Nb_Patients' non trouvée dans les données")

            # Entraîner les modèles
            results, best_model = self.train_models(combined_data)

            if not results:
                raise ValueError("Aucun modèle n'a pu être entraîné")

            # Sauvegarder les résultats
            best_model_name = best_model[0] if best_model else None
            self.save_models(results, best_model_name, combined_data)

            # Calculer la durée
            duration = (datetime.now() - start_time).total_seconds()

            # Logger
            best_rmse = results[best_model_name]['rmse'] if best_model_name else None
            self.log_retraining(
                model_name=best_model_name or 'none',
                rmse_before=None,  # TODO: calculer depuis l'historique
                rmse_after=best_rmse,
                n_samples=len(combined_data),
                duration=duration,
                success=True
            )

            logger.info("=" * 60)
            logger.info("RÉENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
            logger.info("=" * 60)

            return {
                'status': 'success',
                'message': 'Réentraînement terminé',
                'best_model': best_model_name,
                'rmse': best_rmse,
                'samples_used': len(combined_data),
                'duration': duration,
                'models_trained': list(results.keys())
            }

        except Exception as e:
            logger.error(f"Erreur lors du réentraînement: {e}")

            duration = (datetime.now() - start_time).total_seconds()
            self.log_retraining(
                model_name='error',
                rmse_before=None,
                rmse_after=None,
                n_samples=n_samples,
                duration=duration,
                success=False
            )

            return {
                'status': 'error',
                'message': str(e),
                'samples': n_samples
            }


def run_scheduled_retraining():
    """Fonction pour exécution planifiée (cron)"""
    pipeline = RetrainingPipeline()
    result = pipeline.run()

    # Envoyer notification si succès
    if result['status'] == 'success':
        logger.info(f"Notification: Modèle réentraîné avec succès!")
        logger.info(f"RMSE: {result.get('rmse', 'N/A')}")
        logger.info(f"Échantillons: {result.get('samples_used', 'N/A')}")

    return result


if __name__ == "__main__":
    # Mode interactif
    print("=" * 60)
    print("PIPELINE DE RÉENTRAÎNEMENT - MODE INTERACTIF")
    print("=" * 60)

    pipeline = RetrainingPipeline()

    # Vérifier d'abord les données
    n_samples, _ = pipeline.check_new_data()
    print(f"\n📊 Échantillons en attente: {n_samples}")

    if n_samples >= pipeline.min_samples:
        confirmation = input("\nLancer le réentraînement? (o/n): ")
        if confirmation.lower() == 'o':
            result = pipeline.run()
            print(f"\n✅ Résultat: {result}")
        else:
            print("\n❌ Réentraînement annulé")
    else:
        print(f"\n⏳ Pas assez de données ({n_samples}/{pipeline.min_samples})")
