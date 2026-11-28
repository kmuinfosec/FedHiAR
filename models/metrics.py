"""Classification metrics from a confusion matrix: accuracy, Macro-F1, weighted F1, per class."""

from __future__ import annotations

import numpy as np
import torch


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] = number of samples of class i predicted as j."""
    return np.bincount(y_true.astype(np.int64) * n_classes + y_pred.astype(np.int64),
                       minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def scores(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = support > 0
    return {"acc": float(tp.sum() / cm.sum()),
            "macro_f1": float(f1[present].mean()),
            "weighted_f1": float((f1 * support).sum() / support.sum()),
            "per_class_precision": prec.tolist(), "per_class_recall": rec.tolist(),
            "per_class_f1": f1.tolist(), "support": support.astype(np.int64).tolist()}


@torch.no_grad()
def predict(model: torch.nn.Module, X: torch.Tensor, batch: int = 1 << 16) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + batch]).argmax(1) for i in range(0, len(X), batch)])


def evaluate(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, n_classes: int) -> dict:
    pred = predict(model, X)
    cm = torch.bincount(y * n_classes + pred, minlength=n_classes * n_classes)
    out = scores(cm.reshape(n_classes, n_classes).cpu().numpy())
    out["confusion"] = cm.reshape(n_classes, n_classes).cpu().tolist()
    return out
