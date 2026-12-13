
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    f1_score as calculate_f1,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from tqdm.auto import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEMBER_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = MEMBER_DIR / "checkpoints" / "bert"
RESULTS_DIR = MEMBER_DIR / "results"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=42):
    """Fixer les graines aléatoires pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_data(data_dir=DATA_DIR):
    """Charger les trois ensembles sans modifier leur séparation."""

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    required_columns = ["cleaned_text", "label"]

    for name, df in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{name}: colonnes manquantes: {missing_columns}"
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(
                f"{name}: valeurs manquantes dans les colonnes utilisées."
            )

        if not set(df["label"].unique()).issubset({0, 1}):
            raise ValueError(f"{name}: labels différents de 0 et 1.")

    return train_df, val_df, test_df


# ============================================================
# 3. PYTORCH DATASET
# ============================================================

class ToxicityDataset(Dataset):
    """Dataset PyTorch pour la classification binaire."""

    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):

        self.texts = texts.astype(str).tolist()
        self.labels = labels.astype(int).tolist()

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


# ============================================================
# 4. TOKENIZER AND MODEL
# ============================================================

def load_tokenizer(model_name=MODEL_NAME):
    """Charger le tokenizer BERT."""

    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_name=MODEL_NAME):
    """Charger BERT pour la classification binaire."""

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={
            0: "NON_TOXIQUE",
            1: "TOXIQUE"
        },
        label2id={
            "NON_TOXIQUE": 0,
            "TOXIQUE": 1
        }
    )

    return model.to(DEVICE)


# ============================================================
# 5. DATA LOADERS AND CLASS WEIGHTS
# ============================================================

def create_dataloaders(
    train_df,
    val_df,
    tokenizer,
    batch_size=8,
    max_length=MAX_LENGTH
):
    """Créer les DataLoaders Train et Validation."""

    train_dataset = ToxicityDataset(
        train_df["cleaned_text"],
        train_df["label"],
        tokenizer,
        max_length
    )

    val_dataset = ToxicityDataset(
        val_df["cleaned_text"],
        val_df["label"],
        tokenizer,
        max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader


def calculate_class_weights(train_df):
    """Calculer les poids des classes à partir du Training Set uniquement."""

    counts = np.bincount(
        train_df["label"].astype(int),
        minlength=2
    )

    weights = len(train_df) / (2.0 * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_model(model, data_loader, criterion=None):
    """Évaluer le modèle sur un DataLoader."""

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    metrics = {
        "loss": total_loss / max(len(data_loader), 1),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision_score(
            all_labels, all_predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, zero_division=0
        )
    }

    metrics["roc_auc"] = (
        roc_auc_score(all_labels, all_probabilities)
        if len(set(all_labels)) == 2 else None
    )

    return metrics, all_labels, all_predictions, all_probabilities


# ============================================================
# 7. TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    epochs=3,
    learning_rate=2e-5,
    weight_decay=0.01,
    patience=2
):
    """Fine-tuning de BERT avec Early Stopping."""

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    total_steps = len(train_loader) * epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "val_f1": []
    }

    best_f1 = -1.0
    patience_counter = 0

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0
        train_labels = []
        train_predictions = []

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for batch in progress:

            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(outputs.logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs.logits.detach(),
                dim=1
            )

            train_labels.extend(labels.cpu().numpy())
            train_predictions.extend(predictions.cpu().numpy())

            progress.set_postfix(loss=loss.item())

        train_loss = total_loss / max(len(train_loader), 1)

        train_accuracy = accuracy_score(
            train_labels,
            train_predictions
        )

        val_metrics, _, _, _ = evaluate_model(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])

        print(f"\nEpoch {epoch + 1}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation F1: {val_metrics['f1']:.4f}")

        # Sauvegarder le meilleur modèle selon F1 de la classe toxique
        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]
            patience_counter = 0

            model.save_pretrained(CHECKPOINT_DIR)

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping déclenché.")
            break

    return history


# ============================================================
# 8. FINAL TEST METRICS
# ============================================================

def calculate_final_metrics(
    model,
    test_loader,
    save_path=None
):
    """Calculer les métriques finales sur le Test Set."""

    metrics, y_true, y_pred, probabilities = evaluate_model(
        model,
        test_loader
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Non toxique", "Toxique"],
        output_dict=True,
        zero_division=0
    )

    results = {
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1_score": float(metrics["f1"]),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro")
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted")
        ),
        "roc_auc": (
            float(metrics["roc_auc"])
            if metrics["roc_auc"] is not None else None
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }

    if save_path is not None:

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

    return results


# ============================================================
# 9. PREDICTION ON NEW COMMENTS
# ============================================================

def predict_comments(
    model,
    tokenizer,
    comments,
    max_length=MAX_LENGTH
):
    """Prédire la toxicité de nouveaux commentaires."""

    model.eval()

    encoding = tokenizer(
        comments,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    encoding = {
        key: value.to(DEVICE)
        for key, value in encoding.items()
    }

    with torch.no_grad():

        outputs = model(**encoding)
        probabilities = torch.softmax(outputs.logits, dim=1)

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

    results = []

    for comment, prediction, probability in zip(
        comments,
        predictions.cpu().tolist(),
        probabilities.cpu().tolist()
    ):

        results.append({
            "comment": comment,
            "prediction": (
                "Toxique" if prediction == 1 else "Non toxique"
            ),
            "confidence": max(probability)
        })

    return results

