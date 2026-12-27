"""Loading the dataset and building the two views used for training and testing."""
import pandas as pd


def load(path="dataset/processed.csv"):
    d = pd.read_csv(path, keep_default_na=False)
    for c in ["has_headline", "in_v1_benchmark"]:
        d[c] = d[c].astype(str).eq("True")
    return d


def views(d):
    """One row per article, plus one row per usable headline of the same article.

    Training on both views teaches the models short texts too. A headline is a second view
    of the SAME article, so it always stays in the same split and is never counted as a new sample.
    """
    a = d.assign(view="article", x=d["clean_text"])
    h = d[d["has_headline"]].assign(view="headline", x=lambda t: t["clean_headline"])
    return pd.concat([a, h], ignore_index=True)
