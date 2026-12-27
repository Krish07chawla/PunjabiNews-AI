"""Building texts with several topics, thresholds and metrics for multi-label classification."""
import numpy as np
import pandas as pd

N_CLASSES = 6


def one_hot(labels):
    return np.eye(N_CLASSES, dtype="float32")[np.asarray(labels, int)]


def join_pairs(rows, n, seed, same_topic=0.2):
    """Join two real texts of the same split. The target holds the topics of both texts.

    60% of the pairs join two headlines, 40% join two articles. A share of the pairs has the
    same topic twice, so that the network cannot learn "a long text has two topics".
    """
    rng, out = np.random.default_rng(seed), []
    for view, k in [("headline", int(n * 0.6)), ("article", n - int(n * 0.6))]:
        r = rows[rows["view"] == view]
        x, y = r["x"].values, r["label"].values
        by_class = [np.flatnonzero(y == c) for c in range(N_CLASSES)]
        for _ in range(k):
            a, b = rng.choice(N_CLASSES, 2, replace=False)
            if rng.random() < same_topic: b = a
            i, j = rng.choice(by_class[a]), rng.choice(by_class[b])
            out.append((view, x[i] + " " + x[j], np.maximum(one_hot([a])[0], one_hot([b])[0])))
    return pd.DataFrame(out, columns=["view", "x", "target"])


def best_thresholds(P, Y, grid=np.arange(0.10, 0.91, 0.02)):
    """For every topic, the threshold with the highest F1 score (use validation data only)."""
    def f1(p, y, t):
        hit = p >= t
        return 2 * (hit & (y == 1)).sum() / max(hit.sum() + (y == 1).sum(), 1)
    return np.array([max(grid, key=lambda t: f1(P[:, c], Y[:, c], t)) for c in range(P.shape[1])])


def choose(P, thresholds):
    """All topics above their threshold. If there is none, the strongest topic."""
    Z = (P >= thresholds).astype(int)
    empty = Z.sum(axis=1) == 0
    Z[empty, P[empty].argmax(axis=1)] = 1
    return Z


def multilabel_metrics(Y, Z):
    Y, Z = np.asarray(Y, int), np.asarray(Z, int)
    tp, n_pred, n_true = (Y * Z).sum(0), Z.sum(0), Y.sum(0)
    return {"Exact match": float((Y == Z).all(1).mean()),
            "Micro F1": float(2 * tp.sum() / (n_pred.sum() + n_true.sum())),
            "Macro F1": float(np.mean(2 * tp / np.maximum(n_pred + n_true, 1))),
            "Hamming loss": float((Y != Z).mean()),
            "Topics per text": float(Z.sum(1).mean())}
