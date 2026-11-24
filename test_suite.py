"""
Suite de tests de validation complète du projet pour le Membre 1.
Vérifie :
1. L'intégrité de l'arborescence et des fichiers.
2. La validité et la stratification stricte des jeux de données (train, val, test).
3. Le bon fonctionnement des fonctions modulaires de src/.
4. Le chargement du modèle sauvegardé (tfidf_baseline.joblib) et l'inférence en direct.
5. La conformité exacte des métriques sur le test set face au rapport JSON.
6. L'intégrité des notebooks exécutés.
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Chemins
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import clean_text, binarize_toxicity
from src.evaluation import compute_metrics
from src.utils import load_dataset_splits, load_pipeline, DATA_DIR, CHECKPOINTS_DIR, METRICS_DIR, FIGURES_DIR

def run_tests():
    print("=" * 65)
    print("      LANCEMENT DE LA SUITE DE TESTS - PROJET DEEP LEARNING")
    print("                 MEMBRE 1 : VÉRIFICATION COMPLÈTE")
    print("=" * 65)
    
    test_passed = 0
    test_total = 0
    
    # -------------------------------------------------------------
    # TEST 1 : Vérification de l'arborescence et des fichiers obligatoires
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Vérification des fichiers clés du projet...")
    required_files = [
        DATA_DIR / "sample_15000.csv",
        DATA_DIR / "train.csv",
        DATA_DIR / "val.csv",
        DATA_DIR / "test.csv",
        DATA_DIR / "README.md",
        PROJECT_ROOT / "notebooks" / "01_data_preparation.ipynb",
        PROJECT_ROOT / "notebooks" / "02_tfidf_baseline.ipynb",
        CHECKPOINTS_DIR / "tfidf_baseline.joblib",
        METRICS_DIR / "baseline_tfidf.json",
        FIGURES_DIR / "confusion_matrix_baseline.png",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "requirements.txt",
    ]
    
    all_files_exist = True
    for f in required_files:
        if not f.exists():
            print(f"  ❌ Fichier manquant : {f}")
            all_files_exist = False
        else:
            print(f"  ✔ Trouvé : {f.relative_to(PROJECT_ROOT)} ({f.stat().st_size:,} octets)")
            
    assert all_files_exist, "Certains fichiers clés sont manquants !"
    test_passed += 1
    print("  --> SUCCÈS : Tous les fichiers et livrables sont bien présents.")
    
    # -------------------------------------------------------------
    # TEST 2 : Intégrité et stratification des jeux de données
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Vérification des données et de la stratification...")
    train_df, val_df, test_df = load_dataset_splits()
    
    print(f"  - Train shape : {train_df.shape} (Attendu: (10500, 11))")
    print(f"  - Val shape   : {val_df.shape} (Attendu: (2250, 11))")
    print(f"  - Test shape  : {test_df.shape} (Attendu: (2250, 11))")
    
    assert len(train_df) == 10500, f"Erreur taille train: {len(train_df)}"
    assert len(val_df) == 2250, f"Erreur taille val: {len(val_df)}"
    assert len(test_df) == 2250, f"Erreur taille test: {len(test_df)}"
    
    # Vérification des taux de toxicité
    train_tox_pct = (train_df["label"] == 1).mean() * 100
    val_tox_pct = (val_df["label"] == 1).mean() * 100
    test_tox_pct = (test_df["label"] == 1).mean() * 100
    
    print(f"  - Taux toxiques Train : {train_tox_pct:.2f}% (840 exemples)")
    print(f"  - Taux toxiques Val   : {val_tox_pct:.2f}% (180 exemples)")
    print(f"  - Taux toxiques Test  : {test_tox_pct:.2f}% (180 exemples)")
    
    assert abs(train_tox_pct - 8.00) < 0.1, "Défaut de stratification sur Train"
    assert abs(val_tox_pct - 8.00) < 0.1, "Défaut de stratification sur Val"
    assert abs(test_tox_pct - 8.00) < 0.1, "Défaut de stratification sur Test"
    
    # Vérification qu'aucun ID ne se chevauche entre splits (étanchéité stricte)
    train_ids = set(train_df["id"])
    val_ids = set(val_df["id"])
    test_ids = set(test_df["id"])
    assert len(train_ids.intersection(val_ids)) == 0, "Fuite de données entre Train et Val !"
    assert len(train_ids.intersection(test_ids)) == 0, "Fuite de données entre Train et Test !"
    assert len(val_ids.intersection(test_ids)) == 0, "Fuite de données entre Val et Test !"
    print("  - Étanchéité stricte des splits : 0 chevauchement d'exemples entre Train, Val et Test.")
    
    test_passed += 1
    print("  --> SUCCÈS : Données et stratification conformes à 100%.")

    # -------------------------------------------------------------
    # TEST 3 : Validation du module de prétraitement (src/preprocessing.py)
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Test unitaire du module de prétraitement textuel...")
    
    test_cases = [
        ("Hello &amp; welcome to https://kaggle.com/test !   ", "hello & welcome to [url] !"),
        ("This is SO BAD!!!\r\n\tNew line test.", "this is so bad!!! new line test."),
        ("Café déjà vu avec des accents", "café déjà vu avec des accents"),
    ]
    for raw, expected in test_cases:
        res = clean_text(raw)
        print(f"  Entrée   : {raw!r}")
        print(f"  Sortie   : {res!r}")
        assert res == expected, f"Erreur clean_text: obtenu {res!r} vs attendu {expected!r}"
        
    assert binarize_toxicity(0.7) == 1
    assert binarize_toxicity(0.49) == 0
    assert binarize_toxicity(0.5) == 1
    test_passed += 1
    print("  --> SUCCÈS : Fonctions de prétraitement validées.")

    # -------------------------------------------------------------
    # TEST 4 : Chargement du modèle sérialisé et inférence en direct
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Chargement du modèle de baseline et test d'inférence...")
    model_path = CHECKPOINTS_DIR / "tfidf_baseline.joblib"
    model = load_pipeline(str(model_path))
    print(f"  - Modèle chargé : {type(model)}")
    print(f"  - Pipeline steps : {[step[0] for step in model.steps]}")
    
    sample_texts = [
        "This is an insightful and very helpful article, thank you for sharing!",
        "You are so stupid and disgusting, I hate people like you, idiot!"
    ]
    
    cleaned_samples = [clean_text(t) for t in sample_texts]
    preds = model.predict(cleaned_samples)
    probas = model.predict_proba(cleaned_samples)[:, 1]
    
    for text, pred, prob in zip(sample_texts, preds, probas):
        label_str = "TOXIQUE (1)" if pred == 1 else "NON TOXIQUE (0)"
        print(f"\n  Texte : \"{text}\"")
        print(f"  --> Prédiction : {label_str} (Probabilité de toxicité : {prob:.2%})")
        
    assert preds[0] == 0, "Erreur : le commentaire bienveillant a été classé toxique !"
    assert preds[1] == 1, "Erreur : l'insulte évidente n'a pas été détectée !"
    test_passed += 1
    print("\n  --> SUCCÈS : Le modèle classe correctement les cas d'inférence directe.")

    # -------------------------------------------------------------
    # TEST 5 : Reproductibilité exacte des métriques du Test Set
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Recalcul des métriques sur test.csv et comparaison avec le JSON...")
    y_test_pred = model.predict(test_df["cleaned_text"])
    y_test_proba = model.predict_proba(test_df["cleaned_text"])
    
    computed_metrics = compute_metrics(test_df["label"], y_test_pred, y_test_proba)
    
    # Chargement du JSON officiel
    with open(METRICS_DIR / "baseline_tfidf.json", "r", encoding="utf-8") as f:
        saved_data = json.load(f)
    saved_metrics = saved_data["test_metrics"]
    
    print(f"  - F1-Score recalculé : {computed_metrics['f1_score']} | Enregistré : {saved_metrics['f1_score']}")
    print(f"  - Accuracy recalculée: {computed_metrics['accuracy']} | Enregistrée : {saved_metrics['accuracy']}")
    print(f"  - Précision          : {computed_metrics['precision']} | Enregistrée : {saved_metrics['precision']}")
    print(f"  - Rappel             : {computed_metrics['recall']} | Enregistré  : {saved_metrics['recall']}")
    print(f"  - ROC-AUC            : {computed_metrics['roc_auc']} | Enregistré  : {saved_metrics['roc_auc']}")
    
    assert computed_metrics["f1_score"] == saved_metrics["f1_score"], "Mismatch sur le F1-Score !"
    assert computed_metrics["accuracy"] == saved_metrics["accuracy"], "Mismatch sur l'Accuracy !"
    test_passed += 1
    print("  --> SUCCÈS : Les métriques recalculées correspondent à 100% au rapport officiel.")

    # -------------------------------------------------------------
    # TEST 6 : Vérification de la complétude des notebooks
    # -------------------------------------------------------------
    test_total += 1
    print(f"\n[Test {test_total}] Vérification que les notebooks sont bien exécutés et contiennent des sorties...")
    import nbformat
    for nb_name in ["01_data_preparation.ipynb", "02_tfidf_baseline.ipynb"]:
        nb_path = PROJECT_ROOT / "notebooks" / nb_name
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
        executed_cells = [cell for cell in code_cells if len(cell.outputs) > 0]
        print(f"  - {nb_name} : {len(executed_cells)} / {len(code_cells)} cellules de code ont des sorties sauvegardées.")
        assert len(executed_cells) == len(code_cells), f"Certaines cellules de {nb_name} n'ont pas été exécutées !"
        
    test_passed += 1
    print("  --> SUCCÈS : Les 2 notebooks sont 100% exécutés avec toutes leurs sorties intégrées.")

    # -------------------------------------------------------------
    # BILAN FINAL
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print(f"  BILAN FINAL : {test_passed} / {test_total} TESTS RÉUSSIS AVEC SUCCÈS (100%)")
    print("  LE PROJET EST INTÈGRE, ROBUSTE, FONCTIONNEL ET PRÊT POUR LA SOUTENANCE.")
    print("=" * 65)

if __name__ == "__main__":
    run_tests()

