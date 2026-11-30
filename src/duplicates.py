"""Duplicate handling for the arXiv-AI dataset.

Workflow (run on the full table, BEFORE the train/validation/test split):

1. Exact duplicate abstracts  -> `report_exact_abstract_duplicates` writes a CSV to look at,
   `drop_exact_abstract_duplicates` removes them (keeps the earliest paper of each group).
2. Same title                 -> `build_title_review` writes a CSV to review by hand;
   the decisions are applied with `apply_title_rules` (explicit lists of titles to keep in full
   or to keep only the latest copy; default: earliest copy) or, alternatively, with
   `apply_title_decisions` (rows marked `drop = 1` in the CSV).

3. Near duplicates           -> `near_duplicate_pairs` finds the pairs of abstracts with a high Jaccard
   similarity of word 5-grams (MinHash + LSH, then the exact Jaccard); `threshold_table`,
   `show_examples` and `enrich_pairs` help to choose the threshold; `drop_near_duplicates`
   removes every paper that has an earlier near duplicate (connected groups, the earliest
   paper by `published` and id is kept).

Nothing is decided silently: every function returns statistics and the review files list
every row involved. All steps only use text equality / similarity, never the labels.
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

REVIEW_COLS = ["arxiv_id", "published", "year", "categories", "title", "abstract"]
SIM_SAME = 0.95      # abstract similarity >= this  -> almost certainly the same paper
SIM_DIFFERENT = 0.50  # abstract similarity <  this  -> almost certainly different papers


def _order(df: pd.DataFrame) -> pd.DataFrame:
    """Earliest paper first (ties broken by id) so that 'first' is well defined."""
    return df.sort_values(["published", "arxiv_id"], kind="mergesort")


def _cat_key(s: str) -> frozenset:
    return frozenset(str(s).split())


# --------------------------------------------------------------------------- 1. abstracts
def exact_abstract_groups(df: pd.DataFrame) -> pd.DataFrame:
    """All rows whose abstract appears more than once, with a group id and a `keep` flag."""
    key = df["abstract"].str.strip()
    dup = df[key.duplicated(keep=False)].copy()
    dup["_key"] = key[dup.index]
    dup = _order(dup)
    dup["group_id"] = dup.groupby("_key", sort=False).ngroup() + 1
    dup["group_size"] = dup.groupby("group_id")["arxiv_id"].transform("size")
    first_cats = dup.groupby("group_id")["categories"].transform("first")
    dup["same_categories_as_first"] = [_cat_key(a) == _cat_key(b) for a, b in zip(dup["categories"], first_cats)]
    dup["keep"] = (~dup.duplicated("group_id")).astype(int)        # 1 = earliest copy
    dup["n_words"] = dup["abstract"].str.split().str.len()
    return dup.drop(columns="_key").sort_values(["group_id", "published", "arxiv_id"])


def report_exact_abstract_duplicates(df: pd.DataFrame, out_csv: str | Path) -> pd.DataFrame:
    g = exact_abstract_groups(df)
    cols = ["group_id", "group_size", "keep", "same_categories_as_first", "n_words"] + REVIEW_COLS
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    g[cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    n_groups = g["group_id"].nunique()
    extra = int((g["keep"] == 0).sum())
    diff = g.groupby("group_id")["same_categories_as_first"].all().eq(False).sum()
    print(f"exact duplicate abstracts: {n_groups} groups, {extra} rows would be removed")
    print(f"groups whose copies have DIFFERENT categories: {diff}")
    print(f"groups with more than 2 copies: {(g.groupby('group_id').size() > 2).sum()}"
          f" | groups with abstract < 60 words: {(g.groupby('group_id')['n_words'].first() < 60).sum()}")
    print("years of the removable rows:", g.loc[g['keep'] == 0, "year"].value_counts().sort_index().to_dict())
    print("saved ->", out_csv)
    return g


def drop_exact_abstract_duplicates(df: pd.DataFrame, merge_categories: bool = False):
    """Keep the earliest paper of each group of identical abstracts.

    merge_categories=True also gives the kept paper the union of the categories of all its
    copies (use it if copies carry different labels). Returns (clean_df, n_removed).
    """
    g = exact_abstract_groups(df)
    out = df.copy()
    if merge_categories and len(g):
        union = g.groupby("group_id")["categories"].agg(lambda s: " ".join(dict.fromkeys(" ".join(s).split())))
        for gid, idx in zip(g.loc[g["keep"] == 1, "group_id"], g.index[g["keep"] == 1]):
            out.at[idx, "categories"] = union[gid]
    remove = g.index[g["keep"] == 0]
    out = out.drop(index=remove)
    return out, len(remove)


# ------------------------------------------------------------------------------ 2. titles
def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def build_title_review(df: pd.DataFrame, out_csv: str | Path) -> pd.DataFrame:
    """Rows sharing an exact title (after exact-abstract duplicates were removed).

    `abstract_similarity` compares each row's abstract to the earliest one of its group.
    `status`: REVIEW (to look at: 0.5-0.95), auto (>=0.95, prefilled drop=1 for later copies),
    different (<0.5: probably different papers with the same title, kept).
    Fill the `drop` column with 1 for the rows to remove, then call `apply_title_decisions`.
    """
    key = df["title"].str.strip()
    dup = _order(df[key.duplicated(keep=False)].copy())
    dup["_key"] = key[dup.index]
    dup["group_id"] = dup.groupby("_key", sort=False).ngroup() + 1
    dup["group_size"] = dup.groupby("group_id")["arxiv_id"].transform("size")
    first_abs = dup.groupby("group_id")["abstract"].transform("first")
    is_first = ~dup.duplicated("group_id")
    dup["abstract_similarity"] = [1.0 if f else round(_sim(a, b), 3)
                                  for f, a, b in zip(is_first, dup["abstract"], first_abs)]
    first_cats = dup.groupby("group_id")["categories"].transform("first")
    dup["same_categories_as_first"] = [_cat_key(a) == _cat_key(b) for a, b in zip(dup["categories"], first_cats)]
    worst = dup[~is_first].groupby("group_id")["abstract_similarity"]
    gmax = worst.max().reindex(dup["group_id"].unique()).fillna(0)
    gmin = worst.min().reindex(dup["group_id"].unique()).fillna(0)

    def status(gid):
        hi, lo = gmax[gid], gmin[gid]
        if lo >= SIM_SAME:
            return "auto"
        if hi < SIM_DIFFERENT:
            return "different"
        return "REVIEW"

    dup["status"] = dup["group_id"].map(status)
    dup["drop"] = ((dup["status"] == "auto") & ~is_first).astype(int).replace(0, "")
    order = {"REVIEW": 0, "auto": 1, "different": 2}
    dup = dup.sort_values(["status", "group_id", "published", "arxiv_id"],
                          key=lambda s: s.map(order) if s.name == "status" else s)
    cols = ["status", "group_id", "group_size", "drop", "abstract_similarity", "same_categories_as_first"] + REVIEW_COLS
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    dup[cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    per_status = dup.groupby("status")["group_id"].nunique().to_dict()
    print(f"title duplicates: {dup['group_id'].nunique()} groups, {len(dup)} rows | groups by status: {per_status}")
    print("saved ->", out_csv, "  (fill the `drop` column with 1, then call apply_title_decisions)")
    return dup[cols]


def _norm_title(t: str) -> str:
    return " ".join(str(t).lower().split())


def apply_title_rules(df: pd.DataFrame, keep_all=(), keep_latest=()):
    """Resolve groups of papers that share the same title, with explicit rules.

    * titles in `keep_all`   : different papers with the same title -> every copy is kept;
    * titles in `keep_latest`: keep only the most recent copy (the more complete one);
    * every other duplicated title: keep only the earliest copy.

    Titles are compared ignoring case and repeated spaces. Returns
    (clean_df, dropped_df, not_found) where `not_found` lists the given titles that match
    no duplicated title (typos, or already resolved by the exact-abstract step).
    """
    key = df["title"].str.strip()
    dup = _order(df[key.duplicated(keep=False)].copy())
    dup["_key"] = key[dup.index]
    all_n = {_norm_title(t) for t in keep_all}
    latest_n = {_norm_title(t) for t in keep_latest}
    present = {_norm_title(k) for k in dup["_key"]}
    not_found = [t for t in list(keep_all) + list(keep_latest) if _norm_title(t) not in present]
    drop_idx = []
    for k, g in dup.groupby("_key", sort=False):
        nk = _norm_title(k)
        if nk in all_n:
            continue
        keep_idx = g.index[-1] if nk in latest_n else g.index[0]
        drop_idx += [i for i in g.index if i != keep_idx]
    dropped = df.loc[drop_idx, REVIEW_COLS]
    return df.drop(index=drop_idx), dropped, not_found


def apply_title_decisions(df: pd.DataFrame, review_csv: str | Path):
    """Remove the rows marked drop = 1 in the (edited) review CSV. Returns (clean_df, n_removed)."""
    rev = pd.read_csv(review_csv, dtype={"arxiv_id": str}, encoding="utf-8-sig")
    drop_ids = set(rev.loc[pd.to_numeric(rev["drop"], errors="coerce") == 1, "arxiv_id"])
    out = df[~df["arxiv_id"].isin(drop_ids)]
    return out, len(df) - len(out)


# ------------------------------------------------------------------------------ 3. near duplicates (Jaccard)
import re

SHINGLE_K = 5


def shingles(text: str, k: int = SHINGLE_K) -> set:
    """Set of groups of k consecutive words (lowercase letters and digits only)."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def near_duplicate_pairs(df: pd.DataFrame, lsh_threshold: float = 0.5, num_perm: int = 128, k: int = SHINGLE_K,
                         id_col: str = "arxiv_id", text_col: str = "abstract") -> pd.DataFrame:
    """Pairs of papers whose abstracts share many word k-grams, with their EXACT Jaccard similarity.

    A MinHash fingerprint of every abstract goes in an LSH index (candidates with Jaccard >= about `lsh_threshold`),
    then the exact Jaccard of every candidate pair is computed on the sets of k-word shingles.
    `id_1` is the older paper (by `published`, then id) when `published` is in `df`.
    Returns id_1, id_2, jaccard (sorted from the highest). Take `lsh_threshold` lower than the threshold you may use:
    the LSH index finds the pairs close to its threshold only with some probability.
    """
    from datasketch import MinHash, MinHashLSH
    try:
        from tqdm.auto import tqdm
    except ImportError:                                   # no progress bar
        tqdm = lambda x, **kw: x

    rank = {}
    if "published" in df:
        rank = {i: r for r, i in enumerate(_order(df)[id_col])}
    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
    mins = {}
    for pid, text in tqdm(zip(df[id_col], df[text_col]), total=len(df), desc="fingerprints"):
        m = MinHash(num_perm=num_perm)
        m.update_batch([s.encode("utf8") for s in shingles(text, k)])
        lsh.insert(pid, m)
        mins[pid] = m
    cand = set()
    for pid, m in tqdm(mins.items(), desc="candidates"):
        for other in lsh.query(m):
            if other != pid:
                cand.add((pid, other) if pid < other else (other, pid))
    del lsh, mins
    text_of = dict(zip(df[id_col], df[text_col]))
    cache, rows = {}, []
    for a, b in tqdm(cand, desc="exact Jaccard"):
        for x in (a, b):
            if x not in cache:
                cache[x] = shingles(text_of[x], k)
        sa, sb = cache[a], cache[b]
        if rank and rank[a] > rank[b]:
            a, b = b, a
        rows.append({"id_1": a, "id_2": b, "jaccard": round(len(sa & sb) / len(sa | sb), 3)})
    out = pd.DataFrame(rows, columns=["id_1", "id_2", "jaccard"])
    return out.sort_values(["jaccard", "id_1", "id_2"], ascending=[False, True, True]).reset_index(drop=True)


def split_of_year(year: int, train_end: int = 2024, val_year: int = 2025, test_year: int = 2026) -> str:
    return "train" if year <= train_end else "val" if year == val_year else "test" if year == test_year else "other"


def enrich_pairs(pairs: pd.DataFrame, df: pd.DataFrame, label_col: str = "technique_label", **split_years) -> pd.DataFrame:
    """Adds to the pairs: published, split (by the year of `published`), label and title of both papers."""
    info = df.set_index("arxiv_id")
    out = pairs.copy()
    for n in ("1", "2"):
        ids = out[f"id_{n}"]
        out[f"published_{n}"] = info.loc[ids, "published"].str[:10].to_numpy()
        out[f"split_{n}"] = [split_of_year(int(p[:4]), **split_years) for p in out[f"published_{n}"]]
        out[f"label_{n}"] = info.loc[ids, label_col].to_numpy() if label_col in info else ""
        out[f"title_{n}"] = info.loc[ids, "title"].to_numpy()
    return out


def near_duplicate_groups(pairs: pd.DataFrame, threshold: float) -> pd.Series:
    """Groups of papers linked by pairs with Jaccard >= threshold (a chain a-b, b-c is ONE group). id -> group number."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs.loc[pairs["jaccard"] >= threshold, ["id_1", "id_2"]].itertuples(index=False):
        parent[find(a)] = find(b)
    roots = {x: find(x) for x in list(parent)}
    codes = {r: i + 1 for i, r in enumerate(dict.fromkeys(roots.values()))}
    return pd.Series({x: codes[r] for x, r in roots.items()}, dtype="int64")


def drop_near_duplicates(df: pd.DataFrame, pairs: pd.DataFrame, threshold: float):
    """Keeps the earliest paper (by `published`, then id) of every group of near duplicates.
    Returns (clean_df, dropped) where `dropped` lists the removed papers with their group and the paper kept instead."""
    groups = near_duplicate_groups(pairs, threshold)
    if groups.empty:
        return df.copy(), df.iloc[0:0].assign(group_id=[], kept_instead=[])
    sub = _order(df[df["arxiv_id"].isin(groups.index)]).copy()
    sub["group_id"] = sub["arxiv_id"].map(groups)
    sub["kept_instead"] = sub.groupby("group_id")["arxiv_id"].transform("first")
    dropped = sub[sub["arxiv_id"] != sub["kept_instead"]]
    return df[~df["arxiv_id"].isin(dropped["arxiv_id"])].copy(), dropped


def threshold_table(pairs: pd.DataFrame, df: pd.DataFrame, thresholds=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
                    label_col: str = "technique_label", **split_years) -> pd.DataFrame:
    """What every threshold would do: pairs, groups, papers removed (and from which split), pairs across splits."""
    rich = enrich_pairs(pairs, df, label_col, **split_years)
    rows = []
    for t in thresholds:
        p = rich[rich["jaccard"] >= t]
        groups = near_duplicate_groups(pairs, t)
        cross = lambda s1, s2: int((((p["split_1"] == s1) & (p["split_2"] == s2)) | ((p["split_1"] == s2) & (p["split_2"] == s1))).sum())
        _, dropped = drop_near_duplicates(df, pairs, t)
        sp_dropped = dropped["published"].str[:4].astype(int).map(lambda y: split_of_year(y, **split_years)).value_counts()
        rows.append({"threshold": t, "pairs": len(p), "groups": groups.nunique(), "papers removed": len(dropped),
                     "largest group": int(groups.value_counts().max()) if len(groups) else 0,
                     "removed from train": int(sp_dropped.get("train", 0)), "removed from val": int(sp_dropped.get("val", 0)),
                     "removed from test": int(sp_dropped.get("test", 0)),
                     "pairs train-val": cross("train", "val"), "pairs train-test": cross("train", "test"), "pairs val-test": cross("val", "test"),
                     "pairs with different label": int((p["label_1"] != p["label_2"]).sum())})
    return pd.DataFrame(rows).set_index("threshold")


def show_examples(pairs: pd.DataFrame, df: pd.DataFrame, bands=((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)),
                  n: int = 3, seed: int = 42, chars: int = 350, label_col: str = "technique_label") -> None:
    """Prints, for every band of Jaccard, n random pairs side by side: dates, labels, titles, the words that are in only one
    of the two abstracts and the beginning of the abstracts. To choose the threshold by eye."""
    info = df.set_index("arxiv_id")
    for lo, hi in bands:
        band = pairs[(pairs["jaccard"] >= lo) & (pairs["jaccard"] < hi)]
        print("=" * 110)
        print(f"JACCARD {lo:.2f} - {min(hi, 1.0):.2f}: {len(band)} pairs")
        for _, r in band.sample(min(n, len(band)), random_state=seed).iterrows():
            a, b = info.loc[r["id_1"]], info.loc[r["id_2"]]
            wa, wb = re.findall(r"[a-z0-9]+", a["abstract"].lower()), re.findall(r"[a-z0-9]+", b["abstract"].lower())
            only_a = [w for w in dict.fromkeys(wa) if w not in set(wb)][:14]
            only_b = [w for w in dict.fromkeys(wb) if w not in set(wa)][:14]
            lab = lambda x: x[label_col] if label_col in x else x.get("primary_category", "")
            print(f"\n--- Jaccard {r['jaccard']:.3f}")
            print(f"A {r['id_1']} ({str(a['published'])[:10]}, {lab(a)}): {a['title']}")
            print(f"B {r['id_2']} ({str(b['published'])[:10]}, {lab(b)}): {b['title']}")
            print(f"   words only in A: {' '.join(only_a)}")
            print(f"   words only in B: {' '.join(only_b)}")
            print(f"   A: {a['abstract'][:chars]}")
            print(f"   B: {b['abstract'][:chars]}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Write the duplicate review files for the dataset CSV.")
    ap.add_argument("csv")
    ap.add_argument("--out-dir", default="duplicates")
    args = ap.parse_args(argv)
    df = pd.read_csv(args.csv, dtype={"arxiv_id": str}, usecols=REVIEW_COLS)
    out = Path(args.out_dir)
    report_exact_abstract_duplicates(df, out / "exact_abstract_duplicates.csv")
    clean, n = drop_exact_abstract_duplicates(df)
    print(f"after removing exact abstract duplicates: {len(clean)} rows ({n} removed)")
    build_title_review(clean, out / "title_duplicates_review.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
