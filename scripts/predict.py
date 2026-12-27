"""Classify Punjabi text with the trained models.

python scripts/predict.py "ਪੰਜਾਬ ਬੋਰਡ ਨੇ ਦਸਵੀਂ ਦੀ ਪ੍ਰੀਖਿਆ ਦਾ ਨਤੀਜਾ ਐਲਾਨਿਆ"
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluation import CLASS_NAMES
from multilabel import choose
from neural_network import ACTIVATIONS, sigmoid, softmax
from preprocessing import clean_text


class NumpyDNN:
    """The saved scratch network: TF-IDF features and forward pass with NumPy only."""

    def __init__(self, path):
        z = np.load(path)
        self.act = ACTIVATIONS[str(z["activation"])][0]
        self.index, self.idf, self.selected = {w: i for i, w in enumerate(z["vocabulary"])}, z["idf"], z["selected"]
        self.output = sigmoid if "output" in z.files else softmax               # the multi-label network has sigmoid outputs
        self.thresholds = z["thresholds"] if "thresholds" in z.files else None
        self.params = [z[f"p{i}"] for i in range(sum(k[0] == "p" and k[1:].isdigit() for k in z.files))]

    def features(self, texts):
        X = np.zeros((len(texts), len(self.idf)))
        for r, t in enumerate(texts):
            for w in t.split():
                if w in self.index: X[r, self.index[w]] += 1
        X = np.where(X > 0, 1 + np.log(np.maximum(X, 1)), 0) * self.idf          # (1 + log count) x idf
        return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12))[:, self.selected]

    def predict_proba(self, clean_texts):
        a = self.features(list(clean_texts)); n = len(self.params) // 2
        for i in range(n):
            z = a @ self.params[2 * i] + self.params[2 * i + 1]
            a = self.output(z) if i == n - 1 else self.act(z)
        return a


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "ਪੰਜਾਬ ਬੋਰਡ ਨੇ ਦਸਵੀਂ ਦੀ ਪ੍ਰੀਖਿਆ ਦਾ ਨਤੀਜਾ ਐਲਾਨਿਆ"
    x = [clean_text(text)]; p = NumpyDNN(os.path.join(ROOT, "models/dnn_best.npz")).predict_proba(x)[0]
    print("NumPy DNN:", CLASS_NAMES[p.argmax()], {c: round(float(v), 3) for c, v in zip(CLASS_NAMES, p)})
    multi = NumpyDNN(os.path.join(ROOT, "models/dnn_multilabel.npz")); q = multi.predict_proba(x)
    print("All topics:", ", ".join(f"{CLASS_NAMES[c]} ({q[0, c]:.2f})" for c in q[0].argsort()[::-1] if choose(q, multi.thresholds)[0, c]))
    try:
        import joblib
        for n, m in joblib.load(os.path.join(ROOT, "models/traditional_models.joblib")).items(): print(f"{n}: {CLASS_NAMES[m.predict(x)[0]]}")
    except ImportError: pass
