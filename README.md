# Détection de Toxicité dans les Commentaires avec un Petit LLM

**Filière** : Analytique des Données et Intelligence Artificielle (ADIA)  
**Module** : Deep Learning  
**Année universitaire** : 2026–2027  
**Projet d'équipe** : 5 membres  

---

## 1. Présentation du Projet

Ce projet compare quantitativement et qualitativement quatre approches de Machine Learning et de Deep Learning pour la détection automatique de la toxicité dans les commentaires textuels (classification binaire : non toxique `0` vs toxique `1`) sur un sous-échantillon de **15 000 commentaires** issu du jeu de données Kaggle **Jigsaw Civil Comments** :

1. **Approche 1 (Baseline)** : Extraction TF-IDF (unigrammes + bigrammes) + Régression Logistique avec gestion du déséquilibre.
2. **Approche 2** : Modèle Transformer **BERT** fine-tuné (`bert-base-uncased`).
3. **Approche 3** : Petit LLM **Qwen 0.5B** gelé (*frozen*) avec extraction d'embeddings et entraînement d'une tête MLP à 2 couches (avec étude d'ablation 1 couche vs 2 couches).
4. **Approche 4** : Adaptation légère par quantification et bas rang **QLoRA** sur **Qwen 0.5B**.

---

## 2. Rôles et Répartition des Responsabilités

| Membre | Responsabilité principale | Livrables clés | Statut |
|---|---|---|:---:|
| **Membre 1** | **Préparation des données & Baseline TF-IDF** | `data/*.csv`, `01_data_preparation.ipynb`, `02_tfidf_baseline.ipynb`, `src/` | **RÉALISÉ** |
| **Membre 2** | Fine-tuning de BERT | `03_bert_finetuning.ipynb`, checkpoints BERT | *À venir* |
| **Membre 3** | Qwen 0.5B gelé + tête MLP (2 couches) + Ablation | `04_qwen_frozen_embeddings.ipynb`, tête MLP | *À venir* |
| **Membre 4** | Adaptation QLoRA de Qwen 0.5B (4-bit) | `05_qwen_qlora.ipynb`, adaptateurs LoRA | *À venir* |
| **Membre 5** | Évaluation comparative, analyse des erreurs, intégration | `06_evaluation.ipynb`, rapport final | *À venir* |

---

## 3. Structure du Répertoire

Conforme à la spécification du cahier des charges :

```text
toxicity-detection/
│
├── data/
│   ├── README.md                      # Documentation du dataset et des splits
│   ├── sample_15000.csv               # Échantillon global de 15 000 commentaires
│   ├── train.csv                      # Split Train (70% - 10 500 commentaires)
│   ├── val.csv                        # Split Val (15% - 2 250 commentaires)
│   └── test.csv                       # Split Test (15% - 2 250 commentaires)
│
├── notebooks/
│   ├── 01_data_preparation.ipynb      # EDA, nettoyage et découpage (Membre 1)
│   ├── 02_tfidf_baseline.ipynb        # Modèle baseline TF-IDF & évaluation (Membre 1)
│   ├── 03_bert_finetuning.ipynb       # À réaliser par Membre 2
│   ├── 04_qwen_frozen_embeddings.ipynb# À réaliser par Membre 3
│   ├── 05_qwen_qlora.ipynb            # À réaliser par Membre 4
│   └── 06_evaluation.ipynb            # À réaliser par Membre 5
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Fonctions de nettoyage et tokenisation
│   ├── evaluation.py                  # Calcul des métriques & affichage
│   └── utils.py                       # Helpers de chargement des splits et modèles
│
├── results/
│   ├── metrics/
│   │   └── baseline_tfidf.json        # Métriques officielles de la baseline
│   ├── figures/
│   │   └── confusion_matrix_baseline.png # Graphique de la matrice de confusion
│   └── error_analysis/
│
├── checkpoints/
│   ├── README.md                      # Instructions de stockage des modèles
│   └── tfidf_baseline.joblib          # Pipeline sérialisé scikit-learn
│
├── requirements.txt                   # Dépendances Python verrouillées
├── prepare_data.py                    # Script reproductible de préparation des données
├── train_baseline.py                  # Script d'entraînement de la baseline TF-IDF
└── README.md
```

---

## 4. Données et Stratification (Travail du Membre 1)

- **Source** : Kaggle Jigsaw Unintended Bias in Toxicity Classification (`google/civil_comments`).
- **Sous-échantillon total** : 15 000 commentaires.
- **Répartition des classes** :
  - Non toxiques (`0`) : 13 800 (92.00%)
  - Toxiques (`1`) : 1 200 (8.00%)
  - Déséquilibre : ratio 11.5:1
- **Splits stratifiés** :
  - **Train set** : 10 500 exemples (840 toxiques, 8.00%)
  - **Validation set** : 2 250 exemples (180 toxiques, 8.00%)
  - **Test set** : 2 250 exemples (180 toxiques, 8.00%)

---

## 5. Résultats de la Baseline TF-IDF (Membre 1)

La baseline a été optimisée sur l'ensemble de validation (sélection du coefficient $C=10.0$ avec `class_weight='balanced'` et n-grammes $(1, 2)$) puis évaluée sur l'ensemble de test :

| Métrique | Valeur obtenue sur Test Set |
|---|---|
| **F1-Score (Classe Toxique)** | **0.4217** |
| **Accuracy** | **0.9196** (91.96 %) |
| **Précision** | **0.4962** (49.62 %) |
| **Rappel** | **0.3667** (36.67 %) |
| **F1-Macro** | **0.6892** |
| **F1-Weighted** | **0.9140** |
| **ROC-AUC** | **0.8111** |

### Matrice de Confusion (Test Set, 2 250 commentaires) :
- Vrais Négatifs (Non toxiques corrects) : **2 003**
- Faux Positifs (Non toxiques prédits toxiques) : **67**
- Faux Négatifs (Toxiques manqués) : **114**
- Vrais Positifs (Toxiques détectés) : **66**

---

## 6. Guide d'Exécution

### Installation de l'environnement virtuel :
```bash
python -m venv .venv
# Sur Windows (PowerShell) :
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Reproduire la préparation des données :
```bash
python prepare_data.py
```

### Reproduire l'entraînement de la baseline :
```bash
python train_baseline.py
```

### Ouvrir les notebooks :
```bash
jupyter notebook notebooks/01_data_preparation.ipynb
jupyter notebook notebooks/02_tfidf_baseline.ipynb
```

---

## 7. Consignes pour les Membres Suivants

Les fichiers de données dans `data/` (`train.csv`, `val.csv`, `test.csv`) ainsi que les fonctions de `src/preprocessing.py`, `src/evaluation.py` et `src/utils.py` sont prêts :
- **Membre 2** : Charger `train.csv` et fine-tuner `bert-base-uncased` (sauvegarde dans `checkpoints/bert/` et métriques dans `results/metrics/bert.json`).
- **Membre 3** : Charger `Qwen/Qwen1.5-0.5B`, extraire les embeddings de dernière couche cachée (ou mean pooling), entraîner une tête MLP à 2 couches, puis tester une tête à 1 couche (ablation).
- **Membre 4** : Configurer `BitsAndBytesConfig` (4-bit), appliquer PEFT `LoraConfig` sur `Qwen/Qwen1.5-0.5B`, entraîner et sauvegarder les adaptateurs LoRA.
- **Membre 5** : Récupérer `results/metrics/*.json`, compiler le tableau comparatif final et mener l'analyse des faux positifs / faux négatifs.

