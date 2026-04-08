from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs_compare"
ASSETS = ROOT / "report_assets"
ASSETS.mkdir(parents=True, exist_ok=True)

MODELS = {
    "resnet18": ROOT / "lightning_logs" / "version_4" / "metrics.csv",
    "densenet121": ROOT / "lightning_logs" / "version_6" / "metrics.csv",
    "vgg16": ROOT / "lightning_logs" / "version_11" / "metrics.csv",
}

sns.set_style("whitegrid")


def plot_history(model_name: str, csv_path: Path) -> None:
    df = pd.read_csv(csv_path)

    def series_for(metric: str) -> pd.DataFrame:
        sub = df.loc[df[metric].notna(), ["epoch", metric]].copy()
        return sub.groupby("epoch", as_index=False)[metric].last()

    train_loss = series_for("train_loss")
    val_loss = series_for("val_loss")
    train_acc = series_for("train_acc")
    val_acc = series_for("val_acc")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(train_loss["epoch"], train_loss["train_loss"], marker="o", label="Train loss")
    axes[0].plot(val_loss["epoch"], val_loss["val_loss"], marker="o", label="Val loss")
    axes[0].set_title(f"{model_name} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(train_acc["epoch"], train_acc["train_acc"], marker="o", label="Train acc")
    axes[1].plot(val_acc["epoch"], val_acc["val_acc"], marker="o", label="Val acc")
    axes[1].set_title(f"{model_name} accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.75, 1.0)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(ASSETS / f"{model_name}_history.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(model_name: str, metrics_path: Path) -> dict:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cm = np.array(metrics["confusion_matrix"])
    class_names = ["COVID", "Normal", "Pneumonia"]
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)

    plt.figure(figsize=(5.2, 4.4))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} confusion matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(ASSETS / f"{model_name}_confusion.png", dpi=180, bbox_inches="tight")
    plt.close()
    return metrics


def main() -> None:
    rows = []
    for model_name, csv_path in MODELS.items():
        plot_history(model_name, csv_path)
        metrics = plot_confusion(model_name, RUNS / model_name / f"{model_name}_metrics.json")
        rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Macro F1": metrics["macro_f1"],
                "Macro AUROC": metrics["macro_auroc_ovr"],
            }
        )

    result_df = pd.DataFrame(rows).sort_values("Macro AUROC", ascending=False).reset_index(drop=True)
    result_df.to_csv(ASSETS / "benchmark_summary.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    x = np.arange(len(result_df))
    width = 0.25
    plt.bar(x - width, result_df["Accuracy"], width=width, label="Accuracy")
    plt.bar(x, result_df["Macro F1"], width=width, label="Macro F1")
    plt.bar(x + width, result_df["Macro AUROC"], width=width, label="Macro AUROC")
    plt.xticks(x, result_df["Model"])
    plt.ylim(0.9, 1.0)
    plt.ylabel("Score")
    plt.title("Benchmark comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ASSETS / "benchmark_bar.png", dpi=180, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
