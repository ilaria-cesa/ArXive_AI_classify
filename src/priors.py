"""Correction of the class priors (prior shift) at prediction time.

A classifier learns, together with the rest, how frequent every class is in its TRAINING set. If in the period
where it is used the classes have other frequencies (here: the share of each technique changes from year to year),
the decision is slightly biased. For a model that gives log-probabilities (logistic regression, softmax of a
neural network) the textbook correction adds to every class score

        lam * ( log pi_ref[k] - log pi_eff[k] )

where
* pi_eff = the class frequencies the model ACTUALLY learned: those of its training set, multiplied by the class
  weights if some were used in the loss (`effective_prior`);
* pi_ref = the class frequencies expected where the model will be used (here: those of the latest year known);
* lam in [0, 1] = how much of the correction is applied (0 = none, 1 = full). The same form is used for the scores
  of a linear SVM, which are not log-probabilities: there lam also absorbs the different scale of the scores.

lam is chosen on the VALIDATION set only (`scan_lambda`), using as pi_ref the frequencies of the last training year
(what one would really know when a new year starts); the frequencies of the validation year itself are used only
as an "oracle" reference to show the margin. Nothing here looks at the test labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluation as ev


def class_priors(y, K: int, weights=None) -> np.ndarray:
    """Frequencies of the K classes in y (integer labels). `weights` = optional per-paper weights."""
    y = np.asarray(y)
    c = np.bincount(y, weights=weights, minlength=K).astype(float)
    return c / c.sum()


def effective_prior(y, K: int, class_weight=None) -> np.ndarray:
    """Priors the model sees: class frequencies x class weights (dict class -> weight, as given to scikit-learn), normalized."""
    pi = class_priors(y, K)
    if class_weight in (None, "none"):
        return pi
    if class_weight == "balanced":                       # weights proportional to 1 / frequency: every class counts the same
        return np.full(K, 1.0 / K)
    w = np.array([class_weight.get(k, 1.0) for k in range(K)], dtype=float)
    p = pi * w
    return p / p.sum()


def log_offsets(pi_ref, pi_eff, eps: float = 1e-9) -> np.ndarray:
    """log(pi_ref / pi_eff) for every class."""
    return np.log(np.asarray(pi_ref) + eps) - np.log(np.asarray(pi_eff) + eps)


def apply_offsets(scores, b, lam: float) -> np.ndarray:
    """Scores (n x K) + lam * b; the predicted class is the argmax of the result."""
    return np.asarray(scores) + lam * np.asarray(b)[None, :]


def scan_lambda(scores, y, b, lams, K: int) -> pd.DataFrame:
    """Macro-F1 and accuracy (in %) of the corrected prediction for each value of lam."""
    rows = []
    for lam in lams:
        s = ev.summary(y, apply_offsets(scores, b, lam).argmax(1), K)
        rows.append({"lam": lam, **s})
    return pd.DataFrame(rows).set_index("lam")


def best_lambda(table: pd.DataFrame, tolerance: float = 0.0) -> float:
    """Smallest lam whose macro-F1 is within `tolerance` points of the best one (0 = the best; prefers the smaller correction on ties)."""
    top = table["macro_f1"].max()
    return float(table.index[table["macro_f1"] >= top - tolerance].min())


def yearly_priors(df, classes, label_col: str = "technique_label", year_col: str = "year") -> pd.DataFrame:
    """Share (%) of every class in every year: rows = years, columns = classes."""
    df = df.reset_index(drop=True)
    t = pd.crosstab(df[year_col], df[label_col], normalize="index").mul(100)
    return t.reindex(columns=list(classes)).round(2)


def class_weight_dict(y, K: int, mode):
    """The weights that notebooks 04-05 pass to scikit-learn: None | 'balanced' | 'sqrt' (square root of the balanced weights)."""
    if mode == "sqrt":
        balanced = len(y) / (K * np.maximum(np.bincount(np.asarray(y), minlength=K), 1))
        return {i: float(w) ** 0.5 for i, w in enumerate(balanced)}
    return mode
