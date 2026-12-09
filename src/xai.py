"""Word-level explanations that work the same way for any text classifier (notebook 08).

A paper is a pair (title words, abstract words). A classifier is a function `score_fn(pairs) -> array (n, K)` that
returns a score for every class (decision values of the SVM, log-probabilities of SciBERT).

* `occlusion`: the importance of every word for a class c is how much the score of c drops when that single word is
  removed (leave-one-word-out). Positive = the word supports c. It needs the model only as a black box, so the same
  method explains the linear SVM and the neural network and the two can be compared.
* `deletion_test`: faithfulness check. If the explanation is right, removing the words it calls most important must
  change the prediction much more often than removing the same number of random words.
* `agreement`: do two models find the same words important for the same paper?
* `html_paper`: the paper with the words coloured by importance.
Nothing here uses the test set.
"""
from __future__ import annotations

import html as _html
import re

import numpy as np

import preprocessing as pp


# ------------------------------------------------------------------ papers as words
def words_of(title: str, abstract: str):
    """(title words, abstract words): light cleaning (as in training), split on spaces."""
    return pp.clean_light(title).split(), pp.clean_light(abstract).split()


def rebuild(tw, aw, drop=()):
    """Title and abstract strings without the words at the positions in `drop` (positions run over title words then abstract words)."""
    drop = set(drop)
    nt = len(tw)
    t = " ".join(w for i, w in enumerate(tw) if i not in drop)
    a = " ".join(w for j, w in enumerate(aw) if nt + j not in drop)
    return t, a


def norm_word(w: str) -> str:
    """Lower case, punctuation stripped at the borders: the form used to count and compare words."""
    return re.sub(r"^\W+|\W+$", "", w.lower())


# ------------------------------------------------------------------ occlusion
def occlusion(score_fn, tw, aw, base_scores=None):
    """Matrix (n_words, K): score of every class with the word i removed. Also returns the scores of the whole paper (K,)."""
    nt = len(tw)
    n = nt + len(aw)
    pairs = [rebuild(tw, aw)] + [rebuild(tw, aw, drop=(i,)) for i in range(n)]
    S = np.asarray(score_fn(pairs))
    return S[0], S[1:]


def importance(base, removed, c: int) -> np.ndarray:
    """Importance of every word for class c: score(c) of the full paper minus score(c) without the word."""
    return base[c] - removed[:, c]


# ------------------------------------------------------------------ faithfulness
def deletion_test(score_fn, items, ks=(1, 2, 3, 5, 10), n_random: int = 3, seed: int = 42):
    """For every paper (dict with 'tw', 'aw', 'base', 'imp' = importances for the predicted class, 'pred'):
    remove the k most important words / k random words and check if the predicted class changes.
    Returns {k: (flip rate of the most important, flip rate of random words, mean drop of the score of the predicted class (top), same (random))}."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in ks:
        pairs, meta = [], []
        for idx, it in enumerate(items):
            n = len(it["imp"])
            if n == 0:
                continue
            kk = min(k, n)
            top = np.argsort(-it["imp"])[:kk]
            pairs.append(rebuild(it["tw"], it["aw"], drop=top)); meta.append((idx, "top"))
            for _ in range(n_random):
                pairs.append(rebuild(it["tw"], it["aw"], drop=rng.choice(n, kk, replace=False))); meta.append((idx, "rnd"))
        S = np.asarray(score_fn(pairs))
        res = {"top": [], "rnd": []}
        for (idx, kind), s in zip(meta, S):
            it = items[idx]
            res[kind].append((int(s.argmax() != it["pred"]), float(it["base"][it["pred"]] - s[it["pred"]])))
        a, b = np.array(res["top"]), np.array(res["rnd"])
        out[k] = (a[:, 0].mean(), b[:, 0].mean(), a[:, 1].mean(), b[:, 1].mean())
    return out


# ------------------------------------------------------------------ agreement between two models
def top_words(tw, aw, imp, n: int = 5):
    """The n most important distinct words (normalized), skipping empty ones."""
    words = [norm_word(w) for w in tw + aw]
    out = []
    for i in np.argsort(-imp):
        w = words[i]
        if w and w not in out:
            out.append(w)
        if len(out) == n:
            break
    return out


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def agreement(items_a, items_b, n: int = 5, seed: int = 42):
    """Mean Jaccard overlap of the n most important words of two models on the same papers (only those where they predict
    the same class), and the same for n random words of the paper (what chance would give)."""
    rng = np.random.default_rng(seed)
    real, chance = [], []
    for a, b in zip(items_a, items_b):
        if a["pred"] != b["pred"]:
            continue
        real.append(jaccard(top_words(a["tw"], a["aw"], a["imp"], n), top_words(b["tw"], b["aw"], b["imp"], n)))
        pool = list(dict.fromkeys(w for w in (norm_word(x) for x in a["tw"] + a["aw"]) if w))
        if len(pool) >= n:
            chance.append(jaccard(rng.choice(pool, n, replace=False), rng.choice(pool, n, replace=False)))
    return {"papers": len(real), "overlap": float(np.mean(real)) if real else float("nan"),
            "chance": float(np.mean(chance)) if chance else float("nan")}


# ------------------------------------------------------------------ aggregation over papers
def aggregate_words(items, min_count: int = 3):
    """dict word -> (mean importance, count) over all the occurrences in the papers of `items` (importance for item['target'])."""
    acc = {}
    for it in items:
        words = [norm_word(w) for w in it["tw"] + it["aw"]]
        for w, v in zip(words, it["imp"]):
            if w:
                s = acc.setdefault(w, [0.0, 0])
                s[0] += float(v); s[1] += 1
    return {w: (s / c, c) for w, (s, c) in acc.items() if c >= min_count}


def top_of(agg: dict, n: int = 15):
    """The n words with the highest mean importance."""
    return [w for w, _ in sorted(agg.items(), key=lambda kv: -kv[1][0])[:n]]


# ------------------------------------------------------------------ display
def html_paper(tw, aw, imp, title_note: str = "") -> str:
    """HTML with the words coloured: green = supports the class, red = pushes against it (intensity = |importance| / max)."""
    words = tw + aw
    m = float(np.max(np.abs(imp))) if len(imp) else 1.0
    m = m if m > 0 else 1.0
    spans = []
    for i, w in enumerate(words):
        v = imp[i] / m if len(imp) else 0
        col = f"rgba(0,150,0,{min(abs(v), 1):.2f})" if v > 0 else f"rgba(210,0,0,{min(abs(v), 1):.2f})"
        spans.append(f'<span style="background:{col}">{_html.escape(w)}</span>')
        if i == len(tw) - 1:
            spans.append("<br><br>")
    return f"<div style='font-size:13px;line-height:1.6;max-width:900px'><b>{_html.escape(title_note)}</b><br>{' '.join(spans)}</div>"
