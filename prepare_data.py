"""
Script de préparation et séparation des données Kaggle pour Membre 1.
Génère le sous-échantillon de 15 000 commentaires et les splits stratifiés Train/Val/Test.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datasets import load_dataset

from src.preprocessing import clean_text, binarize_toxicity, create_stratified_subsample, split_train_val_test
from src.utils import DATA_DIR

def main():
    print("=== Chargement du dataset Kaggle Civil Comments ===")
    ds = load_dataset("google/civil_comments", split="train")
    
    # Conversion en DataFrame
    print("Conversion en DataFrame Pandas...")
    df_raw = ds.to_pandas()
    print(f"Dataset brut : {len(df_raw)} lignes.")
    
    # Création du label binaire
    df_raw["label"] = df_raw["toxicity"].apply(binarize_toxicity)
    
    # Nettoyage textuel
    print("Prétraitement textuel en cours...")
    df_raw["cleaned_text"] = df_raw["text"].apply(clean_text)
    
    # Filtrer les textes vides après nettoyage
    df_raw = df_raw[df_raw["cleaned_text"].str.strip().str.len() > 0].copy()
    
    # ID artificiel pour chaque commentaire
    df_raw["id"] = np.arange(len(df_raw))
    
    # Sélection des colonnes pertinentes
    cols_to_keep = [
        "id", "text", "cleaned_text", "label", "toxicity",
        "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"
    ]
    df_sub = df_raw[cols_to_keep]
    
    # Sous-échantillon stratifié de 15 000 commentaires
    TARGET_SIZE = 15000
    print(f"Sélection du sous-échantillon stratifié de {TARGET_SIZE} commentaires...")
    sample_df = create_stratified_subsample(df_sub, sample_size=TARGET_SIZE, label_col="label", random_state=42)
    
    # Répartition des classes dans l'échantillon
    pos_count = (sample_df["label"] == 1).sum()
    neg_count = (sample_df["label"] == 0).sum()
    pos_pct = (pos_count / len(sample_df)) * 100
    print(f"Échantillon de 15 000 commentaires constitué :")
    print(f" - Non toxiques (0) : {neg_count} ({100 - pos_pct:.2f}%)")
    print(f" - Toxiques (1)     : {pos_count} ({pos_pct:.2f}%)")
    
    # Sauvegarde du sample global
    sample_path = DATA_DIR / "sample_15000.csv"
    sample_df.to_csv(sample_path, index=False, encoding="utf-8")
    print(f"Sauvegardé : {sample_path}")
    
    # Séparation stratifiée Train / Val / Test (70% / 15% / 15%)
    print("Séparation stratifiée Train (70%), Val (15%), Test (15%)...")
    train_df, val_df, test_df = split_train_val_test(
        sample_df,
        label_col="label",
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=42
    )
    
    print(f"Split Train : {len(train_df)} exemples (Toxiques : {(train_df['label'] == 1).sum()})")
    print(f"Split Val   : {len(val_df)} exemples (Toxiques : {(val_df['label'] == 1).sum()})")
    print(f"Split Test  : {len(test_df)} exemples (Toxiques : {(test_df['label'] == 1).sum()})")
    
    # Sauvegarde des splits CSV
    train_df.to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(DATA_DIR / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(DATA_DIR / "test.csv", index=False, encoding="utf-8")
    
    print("Tous les splits ont été sauvegardés avec succès dans data/ !")

if __name__ == "__main__":
    main()

