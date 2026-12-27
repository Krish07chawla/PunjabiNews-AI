"""Metrics, tables and plots shared by the notebooks."""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

CLASS_NAMES = ["Business", "Entertainment", "Sports", "Politics", "Agriculture", "Education"]   # ids 0 to 5
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAPHS, TABLES = "results/graphs", "results/comparison_tables"


def set_style():
    sns.set_theme(style="whitegrid", palette=COLORS, rc={
        "figure.dpi": 100, "savefig.dpi": 160, "axes.edgecolor": "#bbbbbb",
        "grid.color": "#e8e8e8", "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def save_plot(name):
    os.makedirs("results/graphs", exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS, name + ".png"), bbox_inches="tight")
    plt.show()


def save_table(df, name, index=False):
    os.makedirs("results/comparison_tables", exist_ok=True)
    df.to_csv(os.path.join(TABLES, name + ".csv"), index=index)
    return df


def add_bar_labels(ax, fmt="%.3f"):
    for c in ax.containers:
        ax.bar_label(c, fmt=fmt, padding=3, fontsize=9)


def compute_metrics(y_true, y_pred, scores=None):
    """scores: one column per class (probabilities or decision values)."""
    m = {"Accuracy": accuracy_score(y_true, y_pred),
         "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
         "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
         "Macro F1": f1_score(y_true, y_pred, average="macro"),
         "Weighted F1": f1_score(y_true, y_pred, average="weighted")}
    if scores is not None:                      # one-vs-rest AUC, averaged over classes
        Y = np.eye(scores.shape[1])[y_true]
        m["ROC-AUC (OvR)"] = roc_auc_score(Y, scores, average="macro")
    return m


def timed(func, *args, repeats=5):
    """Result of func and its median run time in milliseconds."""
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = func(*args)
        times.append((time.perf_counter() - t) * 1000)
    return out, float(np.median(times))


def plot_confusion(ax, y_true, y_pred, title):
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, linewidths=1)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    ax.tick_params(axis="x", rotation=40)


def bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    """95% confidence interval of accuracy, by resampling the test set."""
    rng, ok = np.random.default_rng(seed), np.asarray(y_true) == np.asarray(y_pred)
    acc = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(n)]
    return np.percentile(acc, [2.5, 97.5])


def dot_plot(ax, df, y, x, hue=None, fmt="{:.3f}", err=None):
    """Horizontal dots with value labels. Used instead of bars when the values are close
    together, because bars would need a cut-off axis that exaggerates the differences."""
    cats = list(dict.fromkeys(df[y]))
    hues = [None] if hue is None else list(dict.fromkeys(df[hue]))
    for j, h in enumerate(hues):
        part = df if h is None else df[df[hue] == h]
        pos = [cats.index(c) + (j - (len(hues) - 1) / 2) * 0.26 for c in part[y]]
        ax.errorbar(part[x], pos, xerr=None if err is None else part[err], fmt="o", ms=8,
                    color=COLORS[j], label=h, capsize=3, elinewidth=1.2)
        for v, p in zip(part[x], pos):
            ax.annotate(fmt.format(v), (v, p), textcoords="offset points", color="#333333", fontsize=8,
                        **([dict(xytext=(0, 7), ha="center"), dict(xytext=(0, -15), ha="center")][j]
                           if len(hues) < 3 else dict(xytext=(8, -3), ha="left")))
    ax.set_yticks(range(len(cats)), cats); ax.set_ylim(len(cats) - 0.45, -0.65)
    ax.margins(x=0.12); ax.set(xlabel=x, ylabel="")
    if hue is not None:
        ax.legend(title=hue, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(hues), frameon=False)
