# Documentation du Jeu de Données - Toxic Comment Classification

## 1. Contexte et Source
Ce jeu de données est issu du challenge officiel Kaggle **Jigsaw Unintended Bias in Toxicity Classification** (Civil Comments) hébergé et distribué par Google et la fondation Jigsaw.
- **Source d'origine** : [Kaggle Civil Comments / Jigsaw Toxicity Challenge](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
- **Langue principale** : Anglais
- **Objectif du projet** : Détection binaire automatique de la toxicité dans les commentaires en ligne (`0 = non toxique`, `1 = toxique`).

## 2. Sous-échantillonnage
Conformément aux exigences du cahier des charges (sous-échantillon de 10 000 à 20 000 exemples), un sous-échantillon de **15 000 commentaires** a été extrait de manière **stratifiée** afin de refléter fidèlement la distribution réelle des classes :
- **Taille totale** : 15 000 commentaires
- **Commentaires non toxiques (`0`)** : 13 800 (92.00 %)
- **Commentaires toxiques (`1`)** : 1 200 (8.00 %)
- **Taux de déséquilibre (imbalance ratio)** : ~11.5:1

## 3. Découpage des Données (Splits Stratifiés)
Le jeu de données a été rigoureusement scindé avec une graine aléatoire fixe (`random_state=42`) pour garantir une **stricte reproductibilité** pour tous les membres de l'équipe (Membres 1, 2, 3, 4 et 5) :

| Fichier | Ensemble | Pourcentage | Nombre d'exemples | Toxiques (`1`) | Non toxiques (`0`) |
|---|---|---|---|---|---|
| `train.csv` | Entraînement | 70 % | **10 500** | 840 (8.00 %) | 9 660 (92.00 %) |
| `val.csv` | Validation | 15 % | **2 250** | 180 (8.00 %) | 2 070 (92.00 %) |
| `test.csv` | Test | 15 % | **2 250** | 180 (8.00 %) | 2 070 (92.00 %) |
| `sample_15000.csv` | Échantillon global | 100 % | **15 000** | 1 200 (8.00 %) | 13 800 (92.00 %) |

## 4. Structure des Attributs
Chaque fichier CSV contient les colonnes suivantes :
- `id` : Identifiant unique du commentaire.
- `text` : Texte brut d'origine du commentaire.
- `cleaned_text` : Texte prétraité (minuscules, décodage entités HTML, normalisation unicode NFKC, normalisation URLs, nettoyage des espaces).
- `label` : Variable cible binaire (`1` si `toxicity >= 0.5`, sinon `0`).
- `toxicity` : Score continu d'origine évalué par les annotateurs humains (entre 0.0 et 1.0).
- `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`, `sexual_explicit` : Sous-catégories spécifiques de toxicité fournies à titre indicatif.

## 5. Utilisation par les Membres du Groupe
- **Membre 1** : Baseline TF-IDF + Logistic Regression (entraînement sur `train.csv`, validation sur `val.csv`, évaluation sur `test.csv`).
- **Membre 2** : Fine-tuning de BERT (ex: `bert-base-uncased`) sur les mêmes splits.
- **Membre 3** : Extraction d'embeddings Qwen 0.5B gelé + entraînement de la tête MLP à 2 couches.
- **Membre 4** : Adaptation QLoRA de Qwen 0.5B en 4-bit sur `train.csv`.
- **Membre 5** : Évaluation comparative, analyse d'erreurs et intégration globale sur `test.csv`.

