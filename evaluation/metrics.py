"""Member 4: simple classification metrics (numpy only)."""
import numpy as np


def confusion(y_true, y_pred):
    """Return tp, fp, tn, fn for binary labels (1 = spam)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, tn, fn


def safe_div(a, b):
    return a / b if b else 0.0


def all_metrics(y_true, y_pred):
    """Accuracy, precision, recall, F1 and the confusion counts."""
    tp, fp, tn, fn = confusion(y_true, y_pred)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {"accuracy": safe_div(tp + tn, tp + tn + fp + fn),
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}
