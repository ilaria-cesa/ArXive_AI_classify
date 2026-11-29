"""Small building blocks for the model notebooks: cosine k-NN and TF-IDF-weighted pooling of word vectors."""
from __future__ import annotations

import numpy as np


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Every row with length 1 (then the dot product of two rows is their cosine similarity)."""
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def knn_predict(X_train, y_train, X_query, ks=(5, 15, 30), n_classes: int = 7, batch: int = 500,
                weighted: bool = True) -> dict:
    """k-nearest-neighbours with cosine similarity, for several k in ONE pass over the data.

    For every query paper the `max(ks)` most similar training papers are found once; then every k votes with
    its first k neighbours (weighted by similarity if `weighted`, else one vote each).
    Returns {k: predicted class indices}. Rows are normalized here, so raw vectors can be passed."""
    Xt = l2_normalize(X_train)
    Xq = l2_normalize(X_query)
    y_train = np.asarray(y_train)
    kmax = max(ks)
    out = {k: np.empty(len(Xq), dtype=np.int16) for k in ks}
    for s in range(0, len(Xq), batch):
        q = Xq[s:s + batch]
        sims = q @ Xt.T                                        # (batch, n_train)
        part = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
        sv = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-sv, axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        sv = np.clip(np.take_along_axis(sv, order, axis=1), 0, None)
        lab = y_train[idx]                                     # (batch, kmax)
        rows = np.arange(len(q))
        for k in ks:
            votes = np.zeros((len(q), n_classes), dtype=np.float32)
            for j in range(k):
                votes[rows, lab[:, j]] += sv[:, j] if weighted else 1.0
            out[k][s:s + len(q)] = votes.argmax(1)
    return out


def align_embeddings(terms, keyed_vectors, dim: int | None = None) -> np.ndarray:
    """Matrix (len(terms) x dim) with the vector of every term; zeros for terms without a vector."""
    dim = dim or keyed_vectors.vector_size
    E = np.zeros((len(terms), dim), dtype=np.float32)
    for i, t in enumerate(terms):
        if t in keyed_vectors:
            E[i] = keyed_vectors[t]
    return E


def weighted_mean(X, E: np.ndarray) -> np.ndarray:
    """Pooling: one vector per document = weighted mean of the vectors of its words.

    X : sparse matrix (documents x terms) with the weight of every term in every document
        (raw counts = plain mean of the words; TF-IDF weights = important words count more);
    E : dense matrix (terms x dim), row i = vector of term i (zeros if the term has none).
    Words without a vector are left out of the denominator too."""
    covered = (np.abs(E).sum(axis=1) > 0).astype(np.float32)
    num = X @ E
    den = np.asarray(X @ covered).ravel()
    return (num / np.maximum(den, 1e-9)[:, None]).astype(np.float32)
