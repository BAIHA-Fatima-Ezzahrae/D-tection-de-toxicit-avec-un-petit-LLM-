"""
Entraînement et évaluation de la baseline TF-IDF + Logistic Regression.
Projet Deep Learning - ADIA 2026-2027 - Membre 1
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from src.utils import load_dataset_splits, save_pipeline, CHECKPOINTS_DIR, METRICS_DIR, FIGURES_DIR
from src.evaluation import compute_metrics, save_metrics, plot_confusion_matrix, display_classification_report

def main():
    print("=== Chargement des données ===")
    train_df, val_df, test_df = load_dataset_splits()
    
    X_train, y_train = train_df["cleaned_text"], train_df["label"]
    X_val, y_val = val_df["cleaned_text"], val_df["label"]
    X_test, y_test = test_df["cleaned_text"], test_df["label"]
    
    print(f"Tailles des jeux de données : Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # 1. Optimisation / Exploration d'hyperparamètres sur l'ensemble de validation
    print("\n--- Exploration des configurations d'hyperparamètres sur le Validation Set ---")
    c_candidates = [0.1, 1.0, 3.0, 5.0, 10.0]
    best_c = 1.0
    best_val_f1 = -1.0
    val_experiments = []
    
    for c in c_candidates:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=25000,
                min_df=2,
                sublinear_tf=True
            )),
            ("clf", LogisticRegression(
                C=c,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
                solver="saga"
            ))
        ])
        
        pipeline.fit(X_train, y_train)
        y_val_pred = pipeline.predict(X_val)
        y_val_prob = pipeline.predict_proba(X_val)[:, 1]
        
        metrics_val = compute_metrics(y_val, y_val_pred, y_val_prob)
        f1_bin = metrics_val["f1_score"]
        val_experiments.append({"C": c, "f1_score": f1_bin, "accuracy": metrics_val["accuracy"], "recall": metrics_val["recall"], "precision": metrics_val["precision"]})
        print(f"C={c:<4} | Val Accuracy: {metrics_val['accuracy']:.4f} | Recall: {metrics_val['recall']:.4f} | Precision: {metrics_val['precision']:.4f} | F1-Score: {f1_bin:.4f}")
        
        if f1_bin > best_val_f1:
            best_val_f1 = f1_bin
            best_c = c
            
    print(f"\nMeilleur paramètre C retenu : C={best_c} (F1-score validation = {best_val_f1:.4f})")
    
    # 2. Entraînement du modèle final optimal
    print("\n=== Entraînement du modèle optimal final (C=" + str(best_c) + ") ===")
    final_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=25000,
            min_df=2,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            C=best_c,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="saga"
        ))
    ])
    
    final_pipeline.fit(X_train, y_train)
    
    # Sauvegarde du modèle dans checkpoints/
    model_path = CHECKPOINTS_DIR / "tfidf_baseline.joblib"
    save_pipeline(final_pipeline, str(model_path))
    print(f"Modèle sauvegardé dans : {model_path}")
    
    # 3. Évaluation sur l'ensemble de Test
    print("\n=== Évaluation finale sur le Test Set ===")
    y_test_pred = final_pipeline.predict(X_test)
    y_test_prob = final_pipeline.predict_proba(X_test)
    
    metrics_test = compute_metrics(y_test, y_test_pred, y_test_prob)
    
    print("\n--- Métriques de performance (Test Set) ---")
    for k, v in metrics_test.items():
        if k != "confusion_matrix":
            print(f" - {k:<15}: {v}")
    
    print("\n--- Rapport de Classification scikit-learn ---")
    display_classification_report(y_test, y_test_pred)
    
    # Matrice de confusion
    print("Matrice de confusion :")
    print(np.array(metrics_test["confusion_matrix"]))
    
    # 4. Sauvegarde des métriques et graphiques
    metrics_file = METRICS_DIR / "baseline_tfidf.json"
    full_results = {
        "model_name": "TF-IDF + Logistic Regression",
        "best_hyperparameters": {
            "C": best_c,
            "class_weight": "balanced",
            "ngram_range": [1, 2],
            "max_features": 25000,
            "min_df": 2,
            "sublinear_tf": True
        },
        "validation_search": val_experiments,
        "test_metrics": metrics_test
    }
    
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=4, ensure_ascii=False)
    print(f"\nMétriques enregistrées dans : {metrics_file}")
    
    fig_path = FIGURES_DIR / "confusion_matrix_baseline.png"
    plot_confusion_matrix(
        y_test,
        y_test_pred,
        title=f"Matrice de Confusion - Baseline TF-IDF (F1={metrics_test['f1_score']:.4f})",
        save_path=str(fig_path)
    )
    print(f"Matrice de confusion sauvegardée sous forme de graphique : {fig_path}")

if __name__ == "__main__":
    main()

