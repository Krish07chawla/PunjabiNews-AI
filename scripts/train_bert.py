"""Fine-tune l3cube-pune/punjabi-bert on the project dataset (comparison model only).

The scratch DNN does not use PyTorch; this script is separate from it.
Same training rows as every other model: each training article and, where available, its headline.
The embeddings and the lowest layers are kept fixed. Their output for a text never changes, so it is
computed once and stored; training then only runs the upper layers. This gives the same result as
running the whole model each time and makes fine-tuning possible on a 2-core CPU (1-2 hours).
On a GPU (Google Colab: Runtime > Change runtime type > T4) it needs a few minutes.

pip install torch transformers
python scripts/train_bert.py [--freeze-layers 6] [--epochs 3] [--max-len 96]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from preprocessing import normalize, remove_boilerplate
CLASSES = ["Business", "Entertainment", "Sports", "Politics", "Agriculture", "Education"]


def views(d):
    """Article view and headline view as one table."""
    a = d[["sample_id", "label"]].assign(view="article", x=d["text"].map(lambda t: " ".join(normalize(remove_boilerplate(t)).split())))
    h = d[d["has_headline"]]
    h = h[["sample_id", "label"]].assign(view="headline", x=h["headline"].map(lambda t: " ".join(normalize(remove_boilerplate(t)).split())))
    return pd.concat([a, h], ignore_index=True)


class CachedBert:
    """Fixed lower part (cached) + trainable upper part of a BERT classifier."""

    def __init__(self, model, tok, k, device):
        self.m, self.pad, self.k, self.device = model, tok.pad_token_id, k, device

    @staticmethod
    def run(layers, h, mask):
        ext = (1.0 - mask[:, None, None, :].to(h.dtype)) * torch.finfo(h.dtype).min
        for layer in layers:
            h = layer(h, attention_mask=ext); h = h[0] if isinstance(h, tuple) else h
        return h

    def cache(self, ids, size=32):
        """Output of the fixed layers for every text (16-bit numbers to save memory)."""
        self.m.eval(); out, order, t = [None] * len(ids), np.argsort([len(i) for i in ids]), time.time()
        with torch.no_grad():
            for s in range(0, len(order), size):
                idx = order[s:s + size]; L = max(len(ids[i]) for i in idx)
                x = torch.tensor([ids[i] + [self.pad] * (L - len(ids[i])) for i in idx]).to(self.device); mask = (x != self.pad).long()
                h = self.run(self.m.bert.encoder.layer[:self.k], self.m.bert.embeddings(input_ids=x), mask)
                for r, i in enumerate(idx): out[i] = h[r, :len(ids[i])].half().cpu()
        print(f"cached {len(ids)} texts in {time.time() - t:.0f}s", flush=True)
        return out

    def logits(self, cached, idx):
        L = max(len(cached[i]) for i in idx); h = torch.zeros(len(idx), L, 768); mask = torch.zeros(len(idx), L)
        for r, i in enumerate(idx): h[r, :len(cached[i])] = cached[i].float(); mask[r, :len(cached[i])] = 1
        h = self.run(self.m.bert.encoder.layer[self.k:], h.to(self.device), mask.to(self.device))
        return self.m.classifier(self.m.dropout(self.m.bert.pooler(h)))

    def predict(self, cached, size=32):
        self.m.eval(); order, out = np.argsort([len(c) for c in cached]), np.zeros((len(cached), len(CLASSES)))
        with torch.no_grad():
            for s in range(0, len(order), size):
                idx = order[s:s + size]; out[idx] = torch.softmax(self.logits(cached, idx).float(), -1).cpu().numpy()
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="l3cube-pune/punjabi-bert"); p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16); p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-len", type=int, default=96); p.add_argument("--freeze-layers", type=int, default=6)
    p.add_argument("--out", default="models/punjabi-bert"); a = p.parse_args()
    torch.manual_seed(42); rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = pd.read_csv("dataset/processed.csv", keep_default_na=False)
    d["has_headline"] = d["has_headline"].astype(str).eq("True"); d["label"] = d["label"].astype(int)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=6).to(device)
    for q in list(model.bert.embeddings.parameters()) + [q for l in model.bert.encoder.layer[:a.freeze_layers] for q in l.parameters()]:
        q.requires_grad = False
    net = CachedBert(model, tok, a.freeze_layers, device)
    parts = {s: views(d[d["split"] == s]) for s in ["train", "val", "test", "unseen"]}
    ids = {s: tok(list(v["x"]), truncation=True, max_length=a.max_len)["input_ids"] for s, v in parts.items()}
    t = time.time(); H = {s: net.cache(ids[s]) for s in ["train", "val"]}; train_time = time.time() - t
    y, n = torch.tensor(parts["train"]["label"].values), len(parts["train"])
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = (n // a.batch) * a.epochs; sched = get_linear_schedule_with_warmup(opt, steps // 16, steps)
    lengths, log, best = np.array([len(i) for i in ids["train"]]), [], -1
    for ep in range(1, a.epochs + 1):
        # batches of similar length need less padding
        order = np.argsort(lengths + rng.uniform(-6, 6, n)); chunks = [order[i:i + a.batch] for i in range(0, n - a.batch + 1, a.batch)]
        rng.shuffle(chunks); model.train(); t = time.time(); total = 0
        for k, idx in enumerate(chunks, 1):
            loss = torch.nn.functional.cross_entropy(net.logits(H["train"], idx), y[idx].to(device))
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); total += loss.item()
            if k % 50 == 0: print(f"epoch {ep} step {k}/{len(chunks)} loss {total / k:.4f} {time.time() - t:.0f}s", flush=True)
        train_time += time.time() - t; P = net.predict(H["val"]); v = parts["val"]["label"].values; f = f1_score(v, P.argmax(1), average="macro")
        log.append(dict(epoch=ep, train_loss=total / len(chunks), val_loss=float(-np.log(P[np.arange(len(P)), v] + 1e-9).mean()), val_macro_f1=f)); print(log[-1], flush=True)
        if f > best:                                       # keep the epoch with the best validation score
            best = f; model.save_pretrained(a.out); tok.save_pretrained(a.out)
    del H; model = AutoModelForSequenceClassification.from_pretrained(a.out).to(device); net = CachedBert(model, tok, a.freeze_layers, device)
    # Check: cached route = ordinary full model
    x = tok(parts["test"]["x"].iloc[0], truncation=True, max_length=a.max_len, return_tensors="pt").to(device); model.eval()
    with torch.no_grad(): full = torch.softmax(model(**x).logits, -1).cpu().numpy()
    part = net.predict(net.cache(ids["test"][:1])); print("largest difference cached vs full model:", np.abs(full - part).max()); assert np.abs(full - part).max() < 0.01
    frames, live = [], pd.read_csv("dataset/live_test.csv")
    for s in ["val", "test", "unseen"]:
        t = time.time(); P = net.predict(net.cache(ids[s])); sec = time.time() - t
        frames.append(parts[s][["sample_id", "view", "label"]].assign(split=s, **{f"p{i}": P[:, i] for i in range(6)}))
        if s == "test": infer = sec / len(P) * 1000
    pd.concat(frames).to_csv("results/bert_predictions.csv", index=False)
    live = live[~((live["category"] == "Agriculture") & live["headline"].str.contains("Weather"))]
    P = net.predict(net.cache(tok([" ".join(normalize(remove_boilerplate(h)).split()) for h in live["headline"]], truncation=True, max_length=a.max_len)["input_ids"]))
    live.assign(label=live["category"].map(CLASSES.index), pred=P.argmax(1), confidence=P.max(1).round(4))[["category", "headline", "label", "pred", "confidence"]].to_csv("results/bert_live_predictions.csv", index=False)
    s = vars(a) | {"model": "l3cube-pune/punjabi-bert"}
    json.dump(dict(settings=s, device=device, epochs=log, train_seconds=round(train_time, 1), inference_ms_per_text=round(infer, 2),
                   trainable_parameters=sum(q.numel() for q in params)), open("results/bert_training_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
