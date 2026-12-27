"""Export the trained models and measured results for the website (webapp/).

The website runs the real models in the visitor's browser. Nothing is precomputed for user text.
Run after notebooks 1 to 7:  python scripts/export_web.py
"""
import json, os, sys
import joblib, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(ROOT); sys.path[:0] = ["src", "scripts"]
import preprocessing as pp
from data import load, views
from evaluation import CLASS_NAMES
OUT = "webapp/data/"; T = "results/comparison_tables/"
arrays, meta = {}, {}
ml = joblib.load("models/traditional_models.joblib")
tf = next(iter(ml.values())).named_steps["tfidf"]; vocab = list(tf.get_feature_names_out())


def save(name, **parts):
    """Write the numbers of one model as readable JSON, one array per line. Nine digits restore a 32-bit number exactly."""
    lines, info = [], {}
    for k, v in parts.items():
        info[k] = v.dtype.name; f = (lambda x: f"{x:.9g}") if v.dtype.kind == "f" else str
        lines.append(f'"{k}": [' + ",".join(f(x) for x in v.ravel().tolist()) + "]")
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    open(f"{OUT}{name}.json", "w").write(text); return {"file": f"{name}.json", "bytes": len(text), "arrays": info}


def columns(pipe):
    assert list(pipe.named_steps["tfidf"].get_feature_names_out()) == vocab
    return pipe.named_steps["select"].get_support(indices=True)


def full(W, cols):                                   # weights for all words; 0 for words that were not selected
    out = np.zeros((6, len(vocab)), "float32"); out[:, cols] = W; return out


def tree_arrays(trees, cols):
    """Nodes in order; the left child is always the next node, `right` is the distance to the right child.
    A leaf (feature 65535) keeps the row number of its class shares in the threshold field."""
    feat, thr, right, roots, table = [], [], [], [], {}
    for t in trees:
        t = t.tree_; roots.append(len(feat)); split = t.children_left >= 0; at = np.arange(t.node_count)
        assert (t.children_left[split] == at[split] + 1).all()
        v = t.value[:, 0, :]; v = np.round(v / v.sum(1, keepdims=True), 6)
        rows = [table.setdefault(tuple(r), len(table)) for r in v[~split]]; th = t.threshold.copy(); th[~split] = rows
        feat += np.where(split, cols[np.maximum(t.feature, 0)], 65535).tolist(); thr += th.tolist(); right += np.where(split, t.children_right - at, 0).tolist()
    assert max(right) < 65536
    # thresholds are rounded DOWN to 32 bits, so that comparisons with 32-bit inputs stay the same
    th = np.array(thr); t32 = th.astype("float32"); t32 = np.where(t32 > th, np.nextafter(t32, np.float32(-np.inf)), t32)
    return dict(feature=np.array(feat, "uint16"), right=np.array(right, "uint16"), threshold=t32, leaf=np.array(list(table), "float32"), roots=np.array(roots, "uint32"))


for n, key in [("Logistic Regression", "logreg"), ("Linear SVM", "svm")]:
    c = ml[n].named_steps["clf"]; meta[key] = dict(name=n, kind="linear" if key == "logreg" else "svm", **save(key, W=full(c.coef_, columns(ml[n])), b=c.intercept_.astype("float32")))
c = ml["Naive Bayes"].named_steps["clf"]; meta["nb"] = dict(name="Naive Bayes", kind="linear", **save("nb", W=full(c.feature_log_prob_, columns(ml["Naive Bayes"])), b=c.class_log_prior_.astype("float32")))
c = ml["KNN"].named_steps["clf"]; X = c._fit_X.tocsr(); cols = columns(ml["KNN"])
meta["knn"] = dict(name="KNN", kind="knn", k=int(c.n_neighbors), weights=c.weights, **save("knn", indptr=X.indptr.astype("uint32"), indices=cols[X.indices].astype("uint16"), values=X.data.astype("float32"),
                   norms=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()).astype("float32"), labels=np.asarray(c._y).astype("uint8")))
p = ml["Decision Tree"]; meta["tree"] = dict(name="Decision Tree", kind="forest", **save("tree", **tree_arrays([p.named_steps["clf"]], columns(p))))
p = ml["Random Forest"]; meta["forest"] = dict(name="Random Forest", kind="forest", **save("forest", **tree_arrays(p.named_steps["clf"].estimators_, columns(p))))
for key, name in [("dnn_best", "DNN - Best configuration"), ("dnn_adam", "DNN - Adam"), ("dnn_multilabel", "DNN - Multi-label")]:
    z = np.load(f"models/{key}.npz"); assert list(z["vocabulary"]) == vocab
    P = [z[f"p{i}"] for i in range(sum(k[0] == "p" and k[1:].isdigit() for k in z.files))]
    extra = dict(output="sigmoid", thresholds=[round(float(v), 4) for v in z["thresholds"]]) if "thresholds" in z.files else {}
    meta[key] = dict(name=name, kind="dnn", **extra, activation=str(z["activation"]), layers=[P[0].shape[0]] + [w.shape[1] for w in P[0::2]],
                     **save(key, selected=z["selected"].astype("uint16"), **{f"p{i}": v.astype("float32") for i, v in enumerate(P)}))
json.dump(dict(classes=CLASS_NAMES, vocabulary=vocab, idf=[round(float(v), 7) for v in tf.idf_], boilerplate=pp.BOILERPLATE, stop=sorted(pp._STOP), models=meta),
          open(OUT + "models.json", "w"), ensure_ascii=False, separators=(",", ":"))

# ---- measured results shown on the site ----
R = lambda f: json.loads(pd.read_csv(T + f + ".csv", keep_default_na=False, na_values=[""]).to_json(orient="records", force_ascii=False))
df = load(); test = views(df[df["split"] == "test"]); art = (test["view"] == "article").values; y = test["label"].values
S = dict(np.load("results/test_scores.npz")); b = pd.read_csv("results/bert_predictions.csv"); b = b[b["split"] == "test"].set_index(["sample_id", "view"])
S["Punjabi BERT"] = b.loc[list(zip(test["sample_id"], test["view"])), [f"p{i}" for i in range(6)]].values
conf = {m: {v: np.histogram2d(y[k], s[k].argmax(1), bins=6, range=[[0, 6]] * 2)[0].astype(int).tolist() for v, k in [("article", art), ("headline", ~art)]} for m, s in S.items() if m != "DNN - Batch GD"}
live = pd.read_csv("dataset/live_test.csv")
# Example headlines for the website, none of them seen in training. Chosen for a clear, neutral topic (not for being classified correctly).
# All 2026 Entertainment headlines were about deaths or allegations, so that one comes from the test set.
pick = lambda c, words: dict(category=c, headline=live.loc[(live["category"] == c) & live["headline"].str.contains(words, regex=False), "headline"].iloc[0])
EXAMPLES = [pick("Sports", "BCCI"), pick("Politics", "296"), pick("Business", "1376"),
            dict(category="Entertainment", headline=df.set_index("sample_id").loc["PN04230", "headline"]), pick("Agriculture", "25th installment"),
            pick("Education", "16 ਦਿਨ"), {**pick("Sports", "Indian Cricketer"), "category": "Mixed topic"}]
site = dict(results=R("06_all_models"), generalisation=R("06_generalisation"), optimizers=R("05_optimizer_comparison"), curves=R("05_optimizer_curves"), batchLong=R("05_batch_gd_long_run"),
            regularization=R("05_regularization_comparison"), sweeps=R("05_hyperparameter_sweeps"), versions=R("06_v1_vs_v2_average"), confusion=conf, cleaning=R("02_cleaning_steps"), splits=R("02_split_sizes"),
            publishers=R("02_publishers_by_class"), topWords=R("02_top_words"), bestDnn=json.load(open("results/best_dnn_config.json")),
            examples=EXAMPLES, multilabel=R("07_multilabel_results"))
json.dump(site, open(OUT + "site.json", "w"), ensure_ascii=False, separators=(",", ":"))

# ---- reference scores for the parity test (raw text in, probabilities out) ----
rows = pd.concat([test[art].sample(40, random_state=1), test[~art].sample(40, random_state=1)])
raw = np.where(rows["view"] == "article", rows["text"], rows["headline"]); ref = {}
from predict import NumpyDNN
for key, m in meta.items():
    if m["kind"] == "dnn": s = NumpyDNN(f"models/{key}.npz").predict_proba(rows["x"])
    else: s = ml[m["name"]].decision_function(rows["x"]) if key == "svm" else ml[m["name"]].predict_proba(rows["x"])
    ref[key] = np.round(s, 6).tolist()
json.dump(dict(texts=raw.tolist(), clean=rows["x"].tolist(), scores=ref), open("webapp/tests/reference.json", "w"), ensure_ascii=False)
print({k: f"{v['bytes'] / 1e6:.2f} MB" for k, v in meta.items()})
