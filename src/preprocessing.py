"""
Module de prétraitement pour la détection de toxicité.
Projet Deep Learning - ADIA 2026-2027
Membre 1 : Préparation des données et baseline TF-IDF
"""

import re
import html
import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text(text: str, lowercase: bool = True, remove_urls: bool = True) -> str:
    """
    Nettoie et normalise une chaîne de caractères textuelle.
    - Décodage des entités HTML
    - Suppression ou normalisation des URLs et mentions
    - Suppression des caractères de contrôle et normalisation unicode
    - Nettoyage des espaces multiples
    """
    if not isinstance(text, str):
        return ""

    # Décodage HTML (ex: &amp; -> &)
    text = html.unescape(text)

    # Normalisation Unicode (NFKC)
    text = unicodedata.normalize("NFKC", text)

    # Suppression des URLs
    if remove_urls:
        text = re.sub(r"https?://\S+|www\.\S+", " [URL] ", text)

    # Suppression des retours à la ligne superflus et tabulations
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Conversion en minuscules si demandée
    if lowercase:
        text = text.lower()

    # Nettoyage des espaces multiples
    text = re.sub(r"\s+", " ", text).strip()

    return text


def binarize_toxicity(toxicity_score: float, threshold: float = 0.5) -> int:
    """
    Convertit un score continu de toxicité (0.0 à 1.0) en label binaire (0 ou 1).
    Le seuil standard du challenge Kaggle Jigsaw est 0.5.
    """
    try:
        val = float(toxicity_score)
        return 1 if val >= threshold else 0
    except (ValueError, TypeError):
        return 0


def create_stratified_subsample(
    df: pd.DataFrame,
    sample_size: int = 15000,
    label_col: str = "label",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Extrait un sous-échantillon stratifié de taille définie à partir d'un DataFrame.
    Garantit la représentativité des proportions de chaque classe.
    """
    if len(df) <= sample_size:
        return df.copy()

    _, sample_df = train_test_split(
        df,
        test_size=sample_size,
        stratify=df[label_col],
        random_state=random_state,
    )
    return sample_df.reset_index(drop=True)


def split_train_val_test(
    df: pd.DataFrame,
    label_col: str = "label",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    """
    Sépare strictement un DataFrame en trois sous-ensembles (Train, Val, Test)
    de manière stratifiée selon la colonne de label.
    Par défaut : 70% Train, 15% Validation, 15% Test.
    """
    assert abs((train_size + val_size + test_size) - 1.0) < 1e-5, "La somme des proportions doit être égale à 1."

    # Première séparation : Train vs (Val + Test)
    test_and_val_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=test_and_val_size,
        stratify=df[label_col],
        random_state=random_state,
    )

    # Deuxième séparation : Val vs Test
    relative_test_size = test_size / test_and_val_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[label_col],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )

