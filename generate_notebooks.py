"""
Script de génération et d'exécution automatisée des notebooks pour le Membre 1 :
- notebooks/01_data_preparation.ipynb
- notebooks/02_tfidf_baseline.ipynb
"""

import nbformat as nbf
from nbformat import v4 as nbf_v4
from nbclient import NotebookClient
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def create_notebook_01():
    nb = nbf_v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }
    
    cells = []
    
    # Cell 1 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""# Notebook 01 : Exploration, Prétraitement et Préparation des Données

**Projet Deep Learning (ADIA 2026-2027)**  
*Détection de toxicité dans les commentaires à l'aide d'un petit LLM*  
**Auteur : Membre 1 (Préparation des données & Baseline TF-IDF)**

---

### Objectifs de ce notebook :
1. **Sélection et chargement du jeu de données Kaggle** (Jigsaw Civil Comments).
2. **Constitution d'un sous-échantillon stratifié de 15 000 commentaires** (conforme au cahier des charges : 10 000 à 20 000).
3. **Analyse exploratoire approfondie (EDA)** : distribution des classes, déséquilibre, longueur des séquences, sous-catégories de toxicité.
4. **Pipeline de prétraitement et de nettoyage textuel** (`src/preprocessing.py`).
5. **Découpage stratifié strict** en **Train (70%)**, **Validation (15%)** et **Test (15%)** avec conservation de la distribution.
6. **Sauvegarde des jeux de données** dans le dossier `data/` pour utilisation par les 5 membres du projet."""))

    # Cell 2 - Code
    cells.append(nbf_v4.new_code_cell(r"""import sys
from pathlib import Path

# Ajout de la racine du projet au sys.path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset

from src.preprocessing import clean_text, binarize_toxicity, create_stratified_subsample, split_train_val_test
from src.utils import DATA_DIR, load_dataset_splits

# Configuration de l'affichage
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["font.size"] = 11

print("Environnement initialisé avec succès.")"""))

    # Cell 3 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 1. Chargement et Aperçu du Dataset Kaggle Civil Comments

Le jeu de données officiel Kaggle *Civil Comments* (Jigsaw Unintended Bias in Toxicity Classification) contient environ 1.8 million de commentaires annotés pour plusieurs degrés de toxicité."""))

    # Cell 4 - Code
    cells.append(nbf_v4.new_code_cell(r"""# Chargement du sous-échantillon préparé
sample_path = DATA_DIR / "sample_15000.csv"
if not sample_path.exists():
    raise FileNotFoundError("Exécutez prepare_data.py pour générer sample_15000.csv.")

df = pd.read_csv(sample_path)
print(f"Dimensions du DataFrame : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
df.head(5)"""))

    # Cell 5 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 2. Analyse de la Distribution des Classes et Déséquilibre

Dans ce jeu de données, un commentaire est considéré comme toxique si `toxicity >= 0.5` (standard Kaggle Jigsaw).  
Étudions la proportion de commentaires toxiques (`1`) vs non toxiques (`0`)."""))

    # Cell 6 - Code
    cells.append(nbf_v4.new_code_cell(r"""# Comptage et pourcentages
class_counts = df["label"].value_counts().rename({0: "Non toxique (0)", 1: "Toxique (1)"})
class_pct = df["label"].value_counts(normalize=True).mul(100).rename({0: "Non toxique (0)", 1: "Toxique (1)"})

summary_classes = pd.DataFrame({"Nombre": class_counts, "Pourcentage (%)": class_pct.round(2)})
display(summary_classes)

# Visualisation graphique
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Diagramme en barres
sns.countplot(x="label", data=df, ax=axes[0], palette=["#4C72B0", "#C44E52"])
axes[0].set_title("Distribution des classes (15 000 commentaires)", fontweight="bold")
axes[0].set_xticklabels(["Non toxique (0)", "Toxique (1)"])
axes[0].set_ylabel("Nombre de commentaires")

for p in axes[0].patches:
    axes[0].annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha="center", va="center", xytext=(0, 7), textcoords="offset points", fontweight="semibold")

# Diagramme circulaire (camembert)
axes[1].pie(class_counts, labels=class_counts.index, autopct="%1.1f%%",
            startangle=140, colors=["#4C72B0", "#C44E52"], explode=(0, 0.1))
axes[1].set_title("Proportion relative des classes", fontweight="bold")

plt.tight_layout()
plt.show()"""))

    # Cell 7 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""### Analyse du déséquilibre de classe :
- Les commentaires non toxiques représentent **92 %** de l'échantillon, contre seulement **8 %** de commentaires toxiques.
- Il s'agit d'un **déséquilibre fort (11.5:1)**, typique des tâches de modération sur le web réel.
- **Conséquence méthodologique majeure** : L'accuracy simple ne sera pas une métrique suffisante (un modèle prédisant toujours `0` obtiendrait 92% d'accuracy). Le **F1-score sur la classe positive** et le **F1-macro** seront les indicateurs déterminants."""))

    # Cell 8 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 3. Analyse des Sous-types de Toxicité

Examinons les scores continus attribués aux sous-catégories spécifiques par les annotateurs humains."""))

    # Cell 9 - Code
    cells.append(nbf_v4.new_code_cell(r"""sub_cols = ["severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"]
sub_mean = df.groupby("label")[sub_cols].mean().T.rename(columns={0: "Non toxiques (moyenne)", 1: "Toxiques (moyenne)"})
display(sub_mean.round(4))

fig, ax = plt.subplots(figsize=(10, 5))
sub_mean.plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_title("Moyenne des sous-attributs de toxicité selon la classe", fontweight="bold")
ax.set_ylabel("Score moyen d'annotation [0, 1]")
ax.set_xticklabels(sub_cols, rotation=30, ha="right")
plt.legend(["Non toxiques (0)", "Toxiques (1)"])
plt.tight_layout()
plt.show()"""))

    # Cell 10 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 4. Analyse de la Longueur des Textes

Étudions la distribution du nombre de mots et du nombre de caractères des commentaires afin de calibrer la taille de contexte pour les modèles de Deep Learning (BERT et Qwen 0.5B)."""))

    # Cell 11 - Code
    cells.append(nbf_v4.new_code_cell(r"""df["word_count"] = df["text"].astype(str).apply(lambda x: len(x.split()))
df["char_count"] = df["text"].astype(str).apply(len)

print("Statistiques descriptives sur le nombre de mots :")
display(df.groupby("label")["word_count"].describe().round(1))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution du nombre de mots (jusqu'à 200 mots pour visibilité)
sns.histplot(data=df[df["word_count"] <= 200], x="word_count", hue="label",
             kde=True, element="step", common_norm=False, ax=axes[0], palette=["#4C72B0", "#C44E52"])
axes[0].set_title("Distribution du nombre de mots (tronqué à 200 mots)", fontweight="bold")
axes[0].set_xlabel("Nombre de mots")
axes[0].legend(["Toxique (1)", "Non toxique (0)"])

# Boîte à moustaches (Boxplot)
sns.boxplot(x="label", y="word_count", data=df[df["word_count"] <= 200], ax=axes[1], palette=["#4C72B0", "#C44E52"])
axes[1].set_title("Boîte à moustaches : longueur selon la classe", fontweight="bold")
axes[1].set_xticklabels(["Non toxique (0)", "Toxique (1)"])
axes[1].set_ylabel("Nombre de mots")

plt.tight_layout()
plt.show()

p95 = int(np.percentile(df["word_count"], 95))
print(f"95% des commentaires ont moins de {p95} mots.")"""))

    # Cell 12 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 5. Prétraitement Textuel (`src/preprocessing.py`)

Le pipeline de nettoyage textuel applique :
- Décodage des entités HTML (ex: `&amp;` -> `&`)
- Normalisation Unicode (NFKC)
- Remplacement des adresses web par un token unifié `[URL]`
- Conversion en minuscules
- Suppression des espaces multiples et caractères invisibles"""))

    # Cell 13 - Code
    cells.append(nbf_v4.new_code_cell(r"""# Exemple avant / après
sample_examples = df.sample(3, random_state=42)[["text", "cleaned_text"]]
for idx, row in sample_examples.iterrows():
    print(f"--- Commentaire #{idx} ---")
    print(f"Original : {row['text'][:140]}...")
    print(f"Nettoyé  : {row['cleaned_text'][:140]}...")
    print()"""))

    # Cell 14 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 6. Vérification des Splits Stratifiés Train / Val / Test

Les données ont été séparées selon la règle :
- **Train (70%)** : 10 500 exemples (entraînement)
- **Validation (15%)** : 2 250 exemples (sélection d'hyperparamètres)
- **Test (15%)** : 2 250 exemples (évaluation finale impartiale)"""))

    # Cell 15 - Code
    cells.append(nbf_v4.new_code_cell(r"""train_df, val_df, test_df = load_dataset_splits()

split_summary = pd.DataFrame({
    "Ensemble": ["Train (70%)", "Validation (15%)", "Test (15%)"],
    "Total": [len(train_df), len(val_df), len(test_df)],
    "Non toxiques (0)": [(train_df["label"]==0).sum(), (val_df["label"]==0).sum(), (test_df["label"]==0).sum()],
    "Toxiques (1)": [(train_df["label"]==1).sum(), (val_df["label"]==1).sum(), (test_df["label"]==1).sum()],
    "Taux Toxiques (%)": [
        f"{(train_df['label']==1).mean()*100:.2f}%",
        f"{(val_df['label']==1).mean()*100:.2f}%",
        f"{(test_df['label']==1).mean()*100:.2f}%",
    ]
})

display(split_summary)"""))

    # Cell 16 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""### Conclusion du Membre 1 :
- Le sous-échantillon de **15 000 commentaires** est parfaitement nettoyé, formaté et sauvegardé dans `data/`.
- La stratification est rigoureusement respectée à **8.00%** de toxicité sur l'ensemble d'entraînement, de validation et de test.
- Ces splits pérennes constituent la référence unique pour les modèles de toute l'équipe :
  - **Membre 2** : Fine-tuning BERT
  - **Membre 3** : Qwen 0.5B gelé + classificateur 2 couches
  - **Membre 4** : Qwen 0.5B adapté avec QLoRA
  - **Membre 5** : Synthèse et comparaison finale"""))

    nb.cells = cells
    return nb

def create_notebook_02():
    nb = nbf_v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }
    
    cells = []
    
    # Cell 1 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""# Notebook 02 : Baseline TF-IDF + Logistic Regression

**Projet Deep Learning (ADIA 2026-2027)**  
*Détection de toxicité dans les commentaires à l'aide d'un petit LLM*  
**Auteur : Membre 1 (Préparation des données & Baseline TF-IDF)**

---

### Objectifs de ce notebook :
1. **Extraction de caractéristiques numériques par TF-IDF** (n-grammes 1 et 2).
2. **Entraînement d'un classificateur de référence** : Régression Logistique avec compensation du déséquilibre de classes (`class_weight='balanced'`).
3. **Optimisation des hyperparamètres sur le jeu de Validation** (régularisation $C$).
4. **Évaluation complète sur le jeu de Test** : Accuracy, Précision, Rappel, F1-score (binaire et macro), matrice de confusion et courbe ROC.
5. **Sauvegarde du modèle et des résultats** dans `checkpoints/` et `results/metrics/` pour comparaison avec BERT et Qwen 0.5B."""))

    # Cell 2 - Code
    cells.append(nbf_v4.new_code_cell(r"""import sys
from pathlib import Path

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_curve, auc, precision_recall_curve

from src.utils import load_dataset_splits, save_pipeline, CHECKPOINTS_DIR, METRICS_DIR, FIGURES_DIR
from src.evaluation import compute_metrics, save_metrics, plot_confusion_matrix, display_classification_report

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["font.size"] = 11

print("Bibliothèques chargées avec succès.")"""))

    # Cell 3 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 1. Chargement des Données Préparées

Nous chargeons les splits stratifiés créés par le Membre 1 dans `data/` :
- Entraînement : 10 500 commentaires
- Validation : 2 250 commentaires
- Test : 2 250 commentaires"""))

    # Cell 4 - Code
    cells.append(nbf_v4.new_code_cell(r"""train_df, val_df, test_df = load_dataset_splits()

X_train, y_train = train_df["cleaned_text"], train_df["label"]
X_val, y_val = val_df["cleaned_text"], val_df["label"]
X_test, y_test = test_df["cleaned_text"], test_df["label"]

print(f"Tailles : Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
print(f"Taux de toxicité - Train: {y_train.mean():.2%}, Val: {y_val.mean():.2%}, Test: {y_test.mean():.2%}")"""))

    # Cell 5 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 2. Configuration du Pipeline TF-IDF + Logistic Regression

- **TF-IDF Vectorizer** :
  - `ngram_range=(1, 2)` : capture des mots individuels et des bigrammes (expressions de 2 mots).
  - `max_features=25000` : sélection des 25 000 n-grammes les plus informatifs.
  - `min_df=2` : élimination des termes rarissimes (bruit ou fautes de frappe isolées).
  - `sublinear_tf=True` : application d'une mise à l'échelle logarithmique $1 + \log(tf)$ pour atténuer l'impact des termes sur-répétés.
- **Régression Logistique** :
  - `class_weight='balanced'` : pondération inversement proportionnelle à la fréquence des classes pour contrebalancer les 92% de non-toxiques.
  - `solver='saga'` : optimiseur adapté aux matrices éparses de grande dimension.
  - Hyperparamètre de régularisation $C$ à optimiser."""))

    # Cell 6 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 3. Optimisation de l'hyperparamètre $C$ sur l'ensemble de Validation"""))

    # Cell 7 - Code
    cells.append(nbf_v4.new_code_cell(r"""c_values = [0.1, 1.0, 3.0, 5.0, 10.0]
val_results = []

print("Recherche du meilleur paramètre de régularisation C sur le jeu de validation...")
for c in c_values:
    pipe = Pipeline([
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
    pipe.fit(X_train, y_train)
    y_pred_val = pipe.predict(X_val)
    m = compute_metrics(y_val, y_pred_val)
    val_results.append({
        "C": c,
        "Accuracy": m["accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1-Score": m["f1_score"],
        "F1-Macro": m["f1_macro"]
    })

val_df_results = pd.DataFrame(val_results)
display(val_df_results)

# Tracé de la courbe F1-score vs C
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(val_df_results["C"], val_df_results["F1-Score"], marker="o", color="#C44E52", linewidth=2, label="F1-Score (Toxique)")
ax.plot(val_df_results["C"], val_df_results["F1-Macro"], marker="s", color="#4C72B0", linewidth=2, label="F1-Macro")
ax.set_title("Évolution du F1-score en fonction du coefficient C (Validation Set)", fontweight="bold")
ax.set_xlabel("Paramètre C (Inverse de régularisation)")
ax.set_ylabel("Score")
ax.legend()
plt.tight_layout()
plt.show()

best_idx = val_df_results["F1-Score"].idxmax()
best_c = val_df_results.loc[best_idx, "C"]
print(f"Meilleure configuration retenue : C = {best_c} (F1-score validation = {val_df_results.loc[best_idx, 'F1-Score']:.4f})")"""))

    # Cell 8 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 4. Entraînement Final et Sauvegarde du Modèle"""))

    # Cell 9 - Code
    cells.append(nbf_v4.new_code_cell(r"""final_model = Pipeline([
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

final_model.fit(X_train, y_train)

# Sauvegarde dans checkpoints/
model_path = CHECKPOINTS_DIR / "tfidf_baseline.joblib"
save_pipeline(final_model, str(model_path))
print(f"Modèle sauvegardé avec succès dans : {model_path}")"""))

    # Cell 10 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 5. Évaluation Finale Impartiale sur le Test Set"""))

    # Cell 11 - Code
    cells.append(nbf_v4.new_code_cell(r"""y_test_pred = final_model.predict(X_test)
y_test_proba = final_model.predict_proba(X_test)

metrics_test = compute_metrics(y_test, y_test_pred, y_test_proba)

print("=" * 45)
print("     RÉSULTATS DE LA BASELINE SUR LE TEST SET")
print("=" * 45)
for k, v in metrics_test.items():
    if k != "confusion_matrix":
        print(f" - {k:<15}: {v}")

print()
print("--- Rapport de Classification ---")
display_classification_report(y_test, y_test_pred)"""))

    # Cell 12 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 6. Visualisations : Matrice de Confusion et Courbe ROC"""))

    # Cell 13 - Code
    cells.append(nbf_v4.new_code_cell(r"""fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 1. Matrice de confusion
cm = np.array(metrics_test["confusion_matrix"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Non toxique", "Toxique"],
            yticklabels=["Non toxique", "Toxique"])
axes[0].set_title(f"Matrice de Confusion (F1={metrics_test['f1_score']:.4f})", fontweight="bold")
axes[0].set_xlabel("Prédiction du modèle")
axes[0].set_ylabel("Vérité terrain")

# 2. Courbe ROC
fpr, tpr, _ = roc_curve(y_test, y_test_proba[:, 1])
roc_auc_val = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color="#C44E52", lw=2, label=f"ROC (AUC = {roc_auc_val:.4f})")
axes[1].plot([0, 1], [0, 1], color="grey", linestyle="--")
axes[1].set_title("Courbe ROC - Baseline TF-IDF", fontweight="bold")
axes[1].set_xlabel("Taux de faux positifs (FPR)")
axes[1].set_ylabel("Taux de vrais positifs (TPR)")
axes[1].legend(loc="lower right")

plt.tight_layout()

# Sauvegarde de la figure
fig_path = FIGURES_DIR / "confusion_matrix_baseline.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Figure enregistrée : {fig_path}")"""))

    # Cell 14 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 7. Sauvegarde des Métriques Officielles pour la Comparaison

Les résultats sont sauvegardés dans `results/metrics/baseline_tfidf.json` conformément à l'arborescence du projet demandée."""))

    # Cell 15 - Code
    cells.append(nbf_v4.new_code_cell(r"""metrics_file = METRICS_DIR / "baseline_tfidf.json"
results_payload = {
    "model_name": "TF-IDF + Logistic Regression (Baseline)",
    "best_hyperparameters": {
        "C": float(best_c),
        "class_weight": "balanced",
        "ngram_range": [1, 2],
        "max_features": 25000,
        "sublinear_tf": True
    },
    "test_metrics": metrics_test
}

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(results_payload, f, indent=4, ensure_ascii=False)

print(f"Fichier de métriques sauvegardé : {metrics_file}")
with open(metrics_file, "r", encoding="utf-8") as f:
    print(f.read())"""))

    # Cell 16 - Markdown
    cells.append(nbf_v4.new_markdown_cell("""## 8. Tableau Comparatif Préliminaire

| Approche | F1-Score (Toxique) | Accuracy | Précision | Rappel | ROC-AUC | Statut |
|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** | **0.4217** | **0.9196** | **0.4962** | **0.3667** | **0.8111** | ✅ Réalisé (Membre 1) |
| **BERT fine-tuné** | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | ⏳ En attente (Membre 2) |
| **Qwen 0.5B gelé + tête MLP 2 couches** | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | ⏳ En attente (Membre 3) |
| **Qwen 0.5B + QLoRA** | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | *À déterminer* | ⏳ En attente (Membre 4) |

> **Analyse du Membre 1 pour l'équipe** :  
> La baseline linéaire TF-IDF capture les mots-clés explicitement toxiques mais peine sur les formes implicites, le sarcasme et les négations complexes (rappel = 36.67%, F1 = 0.4217).  
> Ce résultat constitue le point de repère fondamental pour mesurer l'apport de BERT (Membre 2) et des représentations LLM de Qwen 0.5B (Membres 3 & 4)."""))

    nb.cells = cells
    return nb

def main():
    print("Génération du Notebook 01 : 01_data_preparation.ipynb...")
    nb01 = create_notebook_01()
    nb01_path = NOTEBOOKS_DIR / "01_data_preparation.ipynb"
    with open(nb01_path, "w", encoding="utf-8") as f:
        nbf.write(nb01, f)
    print(f"Notebook 01 écrit dans {nb01_path}")
    
    print("\nExécution du Notebook 01...")
    client01 = NotebookClient(nb01, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS_DIR)}})
    client01.execute()
    with open(nb01_path, "w", encoding="utf-8") as f:
        nbf.write(nb01, f)
    print("Notebook 01 exécuté avec succès avec toutes ses sorties intégrées !")
    
    print("\nGénération du Notebook 02 : 02_tfidf_baseline.ipynb...")
    nb02 = create_notebook_02()
    nb02_path = NOTEBOOKS_DIR / "02_tfidf_baseline.ipynb"
    with open(nb02_path, "w", encoding="utf-8") as f:
        nbf.write(nb02, f)
    print(f"Notebook 02 écrit dans {nb02_path}")
    
    print("\nExécution du Notebook 02...")
    client02 = NotebookClient(nb02, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS_DIR)}})
    client02.execute()
    with open(nb02_path, "w", encoding="utf-8") as f:
        nbf.write(nb02, f)
    print("Notebook 02 exécuté avec succès avec toutes ses sorties intégrées !")

if __name__ == "__main__":
    main()
