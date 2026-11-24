"""
Utilitaires généraux pour le projet de détection de toxicité.
Projet Deep Learning - ADIA 2026-2027
"""

import os
from pathlib import Path
from typing import Tuple
import pandas as pd
import joblib

# Chemins principaux du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


def load_dataset_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Charge les trois splits pré-calculés : train, val, test.
    """
    train_path = DATA_DIR / "train.csv"
    val_path = DATA_DIR / "val.csv"
    test_path = DATA_DIR / "test.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError(
            f"Les fichiers de split sont introuvables dans {DATA_DIR}. "
            "Veuillez exécuter le script ou notebook de préparation des données au préalable."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    # Remplacement des valeurs NaN éventuelles dans la colonne text
    for df in (train_df, val_df, test_df):
        df["text"] = df["text"].fillna("")

    return train_df, val_df, test_df


def save_pipeline(model_obj, filepath: str) -> None:
    """Sauvegarde un modèle ou pipeline scikit-learn via joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_obj, path)


def load_pipeline(filepath: str):
    """Charge un modèle ou pipeline sauvegardé avec joblib."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Le fichier {filepath} n'existe pas.")
    return joblib.load(path)

