# Membre 2 — BERT Fine-Tuning

## 1. Présentation

Cette partie du projet est consacrée à la détection des commentaires toxiques en utilisant le modèle **BERT (Bidirectional Encoder Representations from Transformers)**.

L'objectif est de fine-tuner un modèle BERT pour classifier les commentaires en deux catégories :
- **Toxique**
- **Non toxique**

## 2. Travail réalisé

Les étapes réalisées sont :

1. Chargement et préparation des données.
2. Tokenisation des commentaires avec le tokenizer BERT.
3. Fine-tuning du modèle BERT.
4. Évaluation du modèle sur le Test Set.
5. Génération de la matrice de confusion.
6. Visualisation des résultats.
7. Réalisation de prédictions sur de nouveaux commentaires.

## 3. Structure du dossier

```text
Membre_2_BERT/
│
├── checkpoints/
│   └── bert/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
│
├── notebooks/
│   └── 03_bert_finetuning_COMPLET.ipynb
│
└── results/
    ├── figures/
    │   ├── bert_accuracy.png
    │   ├── bert_confusion_matrix.png
    │   ├── bert_data_exploration.png
    │   ├── bert_loss.png
    │   └── bert_validation_f1.png
    │
    ├── metrics/
    │   └── bert_test_metrics.json
    │
    └── predictions.csv
```

## 4. Résultats de l'évaluation

L'évaluation finale sur le Test Set a donné les résultats suivants :

| Métrique | Résultat |
|---|---:|
| Accuracy | 93.64% |
| Precision (Toxique) | 59.89% |
| Recall (Toxique) | 62.22% |
| F1-score (Toxique) | 61.04% |
| ROC-AUC | 92.60% |

## 5. Prédictions

Trois commentaires ont été utilisés pour tester le modèle :

- Commentaire positif : Non toxique.
- Commentaire offensant : Toxique.
- Commentaire neutre : Non toxique.

Les résultats sont sauvegardés dans `results/predictions.csv`.

## 6. Fichiers générés

- `model.safetensors` : modèle BERT fine-tuné.
- `bert_test_metrics.json` : métriques d'évaluation.
- `bert_confusion_matrix.png` : matrice de confusion.
- `predictions.csv` : résultats des prédictions.
- `figures/` : visualisations du projet.

## 7. Conclusion

Le fine-tuning de BERT a permis de développer un modèle de détection de toxicité avec une Accuracy de 93.64% et un ROC-AUC de 92.60%.

Cette partie constitue le module BERT du projet global de détection de toxicité.
