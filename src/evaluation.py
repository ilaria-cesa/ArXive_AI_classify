"""Evaluation helpers shared by the model notebooks (04 and following).

Everything works on integer class indices (0..K-1, in the order of `label_mapping.TECHNIQUE_CLASSES`):
    y_true, y_pred : 1-D integer arrays
The main metric is macro-F1 (in %): the mean of the F1 of the K classes, every class weighs 1/K.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_index(labels, classes) -> np.ndarray:
    """Class names -> integer indices (in the order of `classes`)."""
    lut = {c: i for i, c in enumerate(classes)}
    return np.array([lut[x] for x in labels], dtype=np.int16)


def confusion(y_true, y_pred, K: int) -> np.ndarray:
    """K x K matrix: rows = true class, columns = predicted class."""
    idx = np.asarray(y_true, dtype=np.int64) * K + np.asarray(y_pred, dtype=np.int64)
    return np.bincount(idx, minlength=K * K).reshape(K, K)


def f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def macro_f1(y_true, y_pred, K: int, idx=None) -> float:
    """Macro-F1 in %, optionally on the documents `idx` only (used by the bootstrap)."""
    if idx is not None:
        y_true, y_pred = y_true[idx], y_pred[idx]
    return 100 * f1_from_confusion(confusion(y_true, y_pred, K)).mean()


def summary(y_true, y_pred, K: int) -> dict:
    """Macro-F1 and accuracy (in %) of one prediction."""
    return {"macro_f1": round(float(macro_f1(y_true, y_pred, K)), 2),
            "accuracy": round(float(100 * np.mean(np.asarray(y_true) == np.asarray(y_pred))), 2)}


def per_class_table(preds: dict, y_true, classes) -> pd.DataFrame:
    """F1 (in %) of every class for every model (`preds`: name -> prediction), plus the macro mean."""
    K = len(classes)
    rows = {}
    for name, p in preds.items():
        f1 = 100 * f1_from_confusion(confusion(y_true, p, K))
        rows[name] = dict(zip(classes, f1.round(1))) | {"macro-F1": round(float(f1.mean()), 2)}
    return pd.DataFrame(rows).T


def top_confusions(y_true, y_pred, classes, n: int = 8) -> pd.DataFrame:
    """The n most frequent mistakes: papers of class A predicted as class B (as % of the papers of A)."""
    K = len(classes)
    cm = confusion(y_true, y_pred, K)
    rows = []
    for i in range(K):
        for j in range(K):
            if i != j and cm[i].sum() > 0:
                rows.append({"true": classes[i], "predicted": classes[j], "papers": int(cm[i, j]),
                             "% of true class": round(100 * cm[i, j] / cm[i].sum(), 1)})
    return pd.DataFrame(rows).sort_values("papers", ascending=False).head(n).reset_index(drop=True)


def plot_confusion(y_true, y_pred, classes, title: str = "", ax=None):
    """Confusion matrix with every row in % of the true class (so small classes are readable)."""
    import matplotlib.pyplot as plt
    K = len(classes)
    cm = confusion(y_true, y_pred, K)
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    short = [c.split(" ")[0] if len(c) > 14 else c for c in classes]
    ax.set_xticklabels(short, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short, fontsize=8)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 55 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    return ax


def bootstrap_macro_f1(y_true, preds: dict, K: int, B: int = 1000, seed: int = 42, reference=None) -> pd.DataFrame:
    """Paired bootstrap of macro-F1: the same B resamples of the papers for every model.

    For every model: its macro-F1, the 95% interval, and the difference from `reference` (default: the
    first model) with its 95% interval. If the interval of the difference contains 0 the two models cannot
    be told apart. Only the noise of the evaluation sample is measured, not the randomness of training."""
    y_true = np.asarray(y_true)
    preds = {k: np.asarray(v) for k, v in preds.items()}
    ref = reference if reference is not None else next(iter(preds))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot = {k: np.empty(B) for k in preds}
    for b in range(B):
        idx = rng.integers(0, n, n)
        for k, p in preds.items():
            boot[k][b] = macro_f1(y_true, p, K, idx)
    full = np.arange(n)
    point = {k: macro_f1(y_true, p, K, full) for k, p in preds.items()}
    rows = []
    for k in preds:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        row = {"model": k, "macro-F1": round(point[k], 2), "95% interval": f"{lo:.2f} - {hi:.2f}"}
        if k == ref:
            row |= {"diff vs ref": 0.0, "diff 95% interval": "-", "different from ref?": "-"}
        else:
            dlo, dhi = np.percentile(boot[k] - boot[ref], [2.5, 97.5])
            row |= {"diff vs ref": round(point[k] - point[ref], 2),
                    "diff 95% interval": f"{dlo:+.2f} / {dhi:+.2f}",
                    "different from ref?": "yes" if (dlo > 0 or dhi < 0) else "no"}
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def strict_lenient(pred_labels, true_labels, label_sets, sep: str = "|") -> pd.DataFrame:
    """Accuracy with two readings of 'correct', for all papers and for the ambiguous ones.

    strict   : the prediction equals the single label chosen by the priority rule (primary category first);
    lenient  : the prediction is one of the technique labels of the paper (`technique_labels`).
    Ambiguous papers are those with more than one technique label (about 6%). On the others the two
    readings coincide."""
    pred_labels = np.asarray(pred_labels)
    true_labels = np.asarray(true_labels)
    sets = [set(str(s).split(sep)) for s in label_sets]
    strict = pred_labels == true_labels
    lenient = strict | np.array([p in s for p, s in zip(pred_labels, sets)])   # lenient is never below strict
    amb = np.array([len(s) > 1 for s in sets])
    rows = [{"group": "all papers", "papers": len(strict),
             "strict accuracy": round(100 * strict.mean(), 2), "lenient accuracy": round(100 * lenient.mean(), 2)}]
    if amb.any():
        rows.append({"group": "ambiguous papers", "papers": int(amb.sum()),
                     "strict accuracy": round(100 * strict[amb].mean(), 2),
                     "lenient accuracy": round(100 * lenient[amb].mean(), 2)})
    return pd.DataFrame(rows).set_index("group")
