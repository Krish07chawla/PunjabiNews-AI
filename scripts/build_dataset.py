"""Turn dataset/raw.csv into the clean, balanced, leakage-checked dataset/processed.csv.

Steps: clean text -> drop short and duplicate articles -> drop near duplicates ->
balance to 1,200 per class over publishers -> split so that similar stories stay together.
The original project's 399 test articles stay test articles (common benchmark).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from preprocessing import clean_text

CLASSES = ["Business", "Entertainment", "Sports", "Politics", "Agriculture", "Education"]
SPLIT_FILE = "dataset/split.csv"            # delete this file to make a new split
PER_CLASS, NEAR_DUPLICATE, SAME_STORY = 1200, 0.70, 0.45


def similar_pairs(texts, threshold):
    """Index pairs whose TF-IDF cosine similarity is above the threshold."""
    X = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=2).fit_transform(texts)
    S = (X @ X.T).tocoo()
    keep = (S.row < S.col) & (S.data > threshold)
    return S.row[keep], S.col[keep]


def clean(raw, v1):
    """Returns the cleaned table and a log of how many articles each step leaves."""
    d, log = raw.copy(), [("Raw articles", len(raw))]
    d["clean_text"] = d["text"].map(clean_text)
    d["clean_headline"] = d["headline"].map(clean_text)
    # Some AI4Bharat "headlines" are website section names (they start with this sign): label leak
    d.loc[d["headline"].str.strip().str.startswith("⁄"), "clean_headline"] = ""
    d = d[d["clean_text"].str.split().str.len() >= 15]
    log.append(("After removing empty or very short texts", len(d)))
    d = d.drop_duplicates("clean_text")
    old = dict(zip(v1["news"].str.strip(), v1["split"]))
    ai = d["source"].eq("AI4Bharat")
    d["v1_split"] = np.where(ai, d["text"].str.strip().map(old), "")
    d = d[~(ai & d["v1_split"].isna())].reset_index(drop=True)      # duplicates found in version 1
    log.append(("After removing exact duplicates", len(d)))
    a, b = similar_pairs(d["clean_text"], NEAR_DUPLICATE)
    ai = d["source"].eq("AI4Bharat").values
    drop = {j if not ai[j] else i for i, j in zip(a, b) if not (ai[i] and ai[j])}
    d = d.drop(index=list(drop)).reset_index(drop=True)
    log.append((f"After removing near duplicates (similarity above {NEAR_DUPLICATE})", len(d)))
    # Articles about the same event (similarity above 0.45) get one group number
    a, b = similar_pairs(d["clean_text"], SAME_STORY)
    d["story_group"] = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(d),) * 2), directed=False)[1]
    # Version 1 split at random, so recurring stories (daily gold and petrol prices) were on both sides.
    # Keep its test articles as the benchmark, and drop look-alikes of them from train and validation.
    rank = d["v1_split"].map({"test": 3, "val": 2, "train": 1, "": 0})
    rank = rank.where(d["role"] == "main", -1)                      # unseen publishers give way to all others
    top = rank.groupby(d["story_group"]).transform("max")
    d = d[(rank == top) | (top <= 0) & (rank == 0)].reset_index(drop=True)
    log.append(("After removing look-alikes of articles in another split", len(d)))
    return d, log


def balance(d):
    """All AI4Bharat articles plus Varta articles spread evenly over publishers, 1,200 per class."""
    parts = []
    for c in CLASSES:
        x = d[(d["role"] == "main") & (d["category"] == c)]
        ours, new = x[x["source"] == "AI4Bharat"], x[x["source"] == "Varta"].sample(frac=1, random_state=42)
        new = new.assign(o=new.groupby("publisher").cumcount()).sort_values("o", kind="stable")
        parts += [ours, new.head(PER_CLASS - len(ours)).drop(columns="o")]
    return pd.concat(parts, ignore_index=True)


def split(D):
    """About 70/15/15. A story group never crosses splits; version 1 splits are kept."""
    if os.path.exists(SPLIT_FILE):      # fixed split: scikit-learn versions shuffle differently, even with the same seed
        fixed = pd.read_csv(SPLIT_FILE).set_index("sample_id")["split"]
        if set(D["sample_id"]) <= set(fixed.index): return D.assign(split=D["sample_id"].map(fixed))
        print("dataset/split.csv does not fit this data; making a new split")
    D = D.copy(); D["split"] = D["v1_split"]
    todo = D["split"] == ""
    N, fold = D[todo], np.zeros(todo.sum(), int)
    for i, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=42).split(N, N["category"], N["story_group"])):
        fold[idx] = i
    D.loc[todo, "split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    return D


def finish(D, d):
    """Add the unseen-publisher test articles, numeric labels and headline flag."""
    U = d[d["role"] == "unseen_publisher"].assign(split="unseen")
    out = pd.concat([D, U], ignore_index=True)
    out["label"] = out["category"].map({c: i for i, c in enumerate(CLASSES)})
    out["has_headline"] = out["clean_headline"].str.split().str.len() >= 3
    out["in_v1_benchmark"] = out["v1_split"].eq("test")
    return out[["sample_id", "source", "publisher", "url", "date", "headline", "text", "clean_headline", "clean_text",
                "category", "label", "label_evidence", "split", "has_headline", "in_v1_benchmark", "story_group"]]


def build(raw_path="dataset/raw.csv", v1_path="baseline_v1/processed_v1.csv"):
    raw = pd.read_csv(raw_path, keep_default_na=False)
    v1 = pd.read_csv(v1_path, keep_default_na=False)
    d, log = clean(raw, v1)
    D = split(balance(d))
    log.append((f"Balanced dataset ({PER_CLASS} per class)", len(D)))
    return finish(D, d), log


if __name__ == "__main__":
    out, log = build()
    out.to_csv("dataset/processed.csv", index=False)
    print(*log, sep="\n"); print(pd.crosstab(out["split"], out["category"]))
