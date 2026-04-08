"""Offline evaluation utilities: confusion matrix, per-class F1, macro AUROC, and saved plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device)
        logits = model(x)
        prob = F.softmax(logits, dim=-1).cpu().numpy()
        ys.append(y.numpy())
        ps.append(prob)
    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(ps, axis=0)
    y_pred = y_prob.argmax(axis=1)
    return y_true, y_pred, y_prob


def multiclass_auc_ovr(y_true: np.ndarray, y_prob: np.ndarray, class_names: List[str]) -> Tuple[float, np.ndarray]:
    """Compute one-vs-rest AUROC and skip classes with invalid positive/negative counts."""
    n_classes = y_prob.shape[1]
    aucs = []
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            aucs.append(float("nan"))
            continue
        try:
            aucs.append(roc_auc_score(y_bin, y_prob[:, c]))
        except ValueError:
            aucs.append(float("nan"))
    arr = np.array(aucs, dtype=np.float64)
    macro = np.nanmean(arr)
    return float(macro), arr


def run_benchmark_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    out_dir: Path | None = None,
    prefix: str = "bench",
) -> Dict:
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    macro_auc, per_auc = multiclass_auc_ovr(y_true, y_prob, class_names)

    summary = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "macro_auroc_ovr": macro_auc,
        "per_class_auroc_ovr": {class_names[i]: float(per_auc[i]) for i in range(len(class_names))},
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        def _nan_safe(obj):
            import math

            if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
                return None
            if isinstance(obj, dict):
                return {k: _nan_safe(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_nan_safe(v) for v in obj]
            return obj

        with open(out_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(_nan_safe(summary), f, indent=2, ensure_ascii=False)

        df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
        plt.figure(figsize=(6, 5))
        sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.title(f"{prefix} — confusion matrix")
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_confusion.png", dpi=150)
        plt.close()

    return summary
