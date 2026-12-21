
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sentence_transformers import SentenceTransformer

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.text_train import dataframe_to_markdown


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

SEED = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class TicketMLP(nn.Module):
    """Neural network for six-category ticket classification."""

    def __init__(self, input_dim=384, num_classes=6):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


def load_data():

    tickets = pd.read_csv(
        DATA / "tickets_clean.csv"
    )

    manifest = pd.read_csv(
        DATA / "ticket_split.csv"
    )

    merged = manifest.merge(
        tickets,
        on="ticket_id",
        validate="one_to_one",
    )

    train = merged[
        merged["split"] == "train"
    ].reset_index(drop=True)

    test = merged[
        merged["split"] == "test"
    ].reset_index(drop=True)

    assert len(train) == 720
    assert len(test) == 180

    assert not set(train["ticket_id"]).intersection(
        test["ticket_id"]
    )

    return train, test


def update_report(content):

    path = DOCS / "text_report.md"

    previous = path.read_text(encoding="utf-8")

    start = "<!-- MLP_START -->"
    end = "<!-- MLP_END -->"

    section = start + "\n" + content + "\n" + end

    if start in previous and end in previous:
        previous = (
            previous.split(start, 1)[0]
            + section
            + previous.split(end, 1)[1]
        )
    else:
        previous = previous.rstrip() + "\n\n" + section

    path.write_text(previous, encoding="utf-8")


def train_mlp():

    set_seed()

    print("\nPART C: MINILM AND PYTORCH MLP")

    train, test = load_data()

    labels = sorted(train["category"].unique())

    label_to_id = {
        label: i for i, label in enumerate(labels)
    }

    print("Training tickets:", len(train))
    print("Testing tickets:", len(test))
    print("Categories:", labels)

    print("\nLoading MiniLM encoder...")

    encoder = SentenceTransformer(
        ENCODER_NAME,
        device="cpu",
    )

    print("\nGenerating training embeddings...")

    X_train = encoder.encode(
        train["ticket_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("\nGenerating testing embeddings...")

    X_test = encoder.encode(
        test["ticket_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("Training embedding shape:", X_train.shape)
    print("Testing embedding shape:", X_test.shape)

    assert X_train.shape == (720, 384)
    assert X_test.shape == (180, 384)

    y_train = train["category"].map(
        label_to_id
    ).to_numpy()

    X_train_tensor = torch.tensor(
        X_train, dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train, dtype=torch.long
    )

    X_test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    )

    dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor,
    )

    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    model = TicketMLP(
        input_dim=384,
        num_classes=len(labels),
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    history = []

    print("\nTraining neural network...")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for features, targets in loader:

            optimizer.zero_grad()

            logits = model(features)

            loss = criterion(logits, targets)

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item() * len(targets)
            )

        average_loss = total_loss / len(dataset)

        history.append({
            "epoch": epoch,
            "training_loss": average_loss,
        })

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} "
                f"| Loss: {average_loss:.6f}"
            )

    model.eval()

    with torch.no_grad():

        logits = model(X_test_tensor)

        probabilities = torch.softmax(
            logits, dim=1
        ).cpu().numpy()

    predicted_ids = probabilities.argmax(axis=1)

    predictions = [
        labels[i] for i in predicted_ids
    ]

    actual = test["category"].tolist()

    accuracy = accuracy_score(
        actual, predictions
    )

    macro_f1 = f1_score(
        actual,
        predictions,
        average="macro",
    )

    print("\nMLP TEST RESULTS")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Macro F1: {macro_f1:.6f}")

    print(
        classification_report(
            actual,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    metrics = classification_report(
        actual,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    class_metrics = (
        pd.DataFrame(metrics)
        .T.loc[labels]
        .reset_index()
        .rename(columns={"index": "category"})
        .round(6)
    )

    matrix = pd.DataFrame(
        confusion_matrix(
            actual,
            predictions,
            labels=labels,
        ),
        index=labels,
        columns=labels,
    )

    print("\nConfusion matrix:")
    print(matrix.to_string())

    results = test[
        ["ticket_id", "ticket_text", "category"]
    ].copy()

    results["predicted_category"] = predictions
    results["confidence"] = probabilities.max(axis=1)

    results["correct"] = (
        results["category"]
        == results["predicted_category"]
    )

    mistakes = results[~results["correct"]]

    print("\nMisclassified tickets:", len(mistakes))

    if not mistakes.empty:
        print(mistakes.head(5).to_string(index=False))

    MODELS.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "version": "v1",
        "model_name": "MiniLM PyTorch MLP",
        "state_dict": model.state_dict(),
        "encoder_name": ENCODER_NAME,
        "input_dim": 384,
        "num_classes": len(labels),
        "classes": labels,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "random_state": SEED,
        "test_ticket_ids": test["ticket_id"].tolist(),
    }

    model_path = MODELS / "ticket_mlp_v1.pt"

    torch.save(checkpoint, model_path)

    results.to_csv(
        DATA / "ticket_mlp_predictions.csv",
        index=False,
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        DATA / "ticket_mlp_training_loss.csv",
        index=False,
    )

    baseline = joblib.load(
        MODELS / "ticket_tfidf_v1.pkl"
    )

    assert (
        baseline["test_ticket_ids"]
        == test["ticket_id"].tolist()
    ), "Test split mismatch"

    comparison = pd.DataFrame([
        {
            "Model": "TF-IDF Logistic Regression",
            "Accuracy": baseline["accuracy"],
            "Macro F1": baseline["macro_f1"],
        },
        {
            "Model": "MiniLM PyTorch MLP",
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
        },
    ]).round(6)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    loss_summary = history_df[
        (history_df["epoch"] == 1)
        | (history_df["epoch"] % 10 == 0)
    ].round(6)

    report = [
        "## MiniLM embeddings and PyTorch MLP",
        "",
        "### Architecture and training",
        "",
        "- Encoder: all-MiniLM-L6-v2.",
        "- Embedding dimensions: 384.",
        "- Frozen pretrained sentence encoder.",
        "- Architecture: 384 -> 128 -> 64 -> 6.",
        "- ReLU hidden activations.",
        "- Dropout: 0.20.",
        "- Optimizer: Adam.",
        "- Learning rate: 0.001.",
        "- Weight decay: 0.0001.",
        "- Loss: CrossEntropyLoss on raw logits.",
        "- Batch size: 32.",
        "- Epochs: 100.",
        "- Random seed: 42.",
        "- Device: CPU.",
        "- Original ticket text used for semantic embeddings.",
        "- Identical train/test ticket IDs as TF-IDF.",
        "- Test evaluation uses eval mode and no_grad.",
        "",
        "### Embedding shapes",
        "",
        f"- Training: {X_train.shape}",
        f"- Testing: {X_test.shape}",
        "",
        "### Training loss",
        "",
        dataframe_to_markdown(loss_summary),
        "",
        "### Test performance",
        "",
        f"- Accuracy: {accuracy:.6f}",
        f"- Macro F1: {macro_f1:.6f}",
        "",
        "### Per-class metrics",
        "",
        dataframe_to_markdown(class_metrics),
        "",
        "### Confusion matrix",
        "",
        "Rows are actual labels; columns are predictions.",
        "",
        dataframe_to_markdown(
            matrix.rename_axis(
                "actual_category"
            ).reset_index()
        ),
        "",
        "### Misclassified examples",
        "",
        f"Total mistakes: {len(mistakes)}.",
        "",
    ]

    if mistakes.empty:
        report.append(
            "No errors observed on this test split."
        )
    else:
        report.append(
            dataframe_to_markdown(
                mistakes.head(5).round(6)
            )
        )

    report.extend([
        "",
        "### Initial model comparison",
        "",
        dataframe_to_markdown(comparison),
        "",
        "Both models use the same held-out tickets.",
        "The synthetic dataset may contain repeated templates.",
        "High test performance does not establish real-world reliability.",
        "Detailed error comparison and routing selection follow separately.",
        "",
    ])

    update_report("\n".join(report))

    print("\nModel saved:", model_path)
    print("Text report updated successfully.")

    return checkpoint


if __name__ == "__main__":
    train_mlp()
