# Checkpoints et Modèles Sauvegardés

Ce répertoire contient les modèles entraînés, points de contrôle et adaptateurs du projet.

## Organisation :
- `tfidf_baseline.joblib` : Modèle scikit-learn (TfidfVectorizer + LogisticRegression) produit par le **Membre 1**.
- `bert/` : Checkpoints et poids du modèle BERT fine-tuné par le **Membre 2**.
- `qwen_frozen/` : Tête de classification (MLP 2 couches) et embeddings entraînés par le **Membre 3**.
- `qwen_qlora/` : Adaptateurs LoRA / QLoRA entraînés par le **Membre 4**.

> **Note importante** : Les fichiers d'adaptateurs et de modèles volumineux peuvent être hébergés sur Hugging Face Hub ou Google Drive selon les consignes du cahier des charges.

