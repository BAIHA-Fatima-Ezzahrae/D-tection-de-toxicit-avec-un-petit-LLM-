"""
Module d'évaluation pour la détection de toxicité.
Projet Deep Learning - ADIA 2026-2027
Membre 1 : Baseline TF-IDF & Métriques d'évaluation
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Calcule l'ensemble des métriques d'évaluation requises par le cahier des charges :
    - Accuracy
    - Precision (classe positive 1 et macro)
    - Recall (classe positive 1 et macro)
    - F1-score (classe positive 1, macro et weighted)
    - Matrice de confusion
    - ROC-AUC (si les probabilités sont fournies)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    prec_binary = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_binary = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_bin = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec_binary, 4),
        "recall": round(rec_binary, 4),
        "f1_score": round(f1_bin, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_w, 4),
        "confusion_matrix": cm,
    }

    if y_prob is not None:
        try:
            # Si proba binaire à 2 colonnes ou 1 dimension
            if len(y_prob.shape) == 2 and y_prob.shape[1] == 2:
                auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                auc = float(roc_auc_score(y_true, y_prob))
            metrics["roc_auc"] = round(auc, 4)
        except Exception:
            metrics["roc_auc"] = None

    return metrics


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """Sauvegarde les métriques dans un fichier JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names=("Non toxique", "Toxique"),
    title="Matrice de Confusion",
    save_path: Optional[str] = None,
):
    """
    Génère et affiche une matrice de confusion stylisée avec Seaborn.
    Permet également la sauvegarde dans `results/figures/`.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Prédiction", fontsize=11)
    ax.set_ylabel("Vérité terrain", fontsize=11)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def display_classification_report(y_true, y_pred, target_names=("Non toxique", "Toxique")):
    """Affiche le rapport de classification complet scikit-learn."""
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print(report)
    return report

