"""Fully connected Deep Neural Network from scratch. Only NumPy is used."""
import time
import numpy as np
from regularization import (l1_penalty, l2_penalty, l1_gradient, l2_gradient,
                            inverted_dropout_mask, EarlyStopping)


# ---------- Activation functions: (function, derivative) ----------
# Each derivative receives z (input of the activation) and a (its output).
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


ACTIVATIONS = {
    "sigmoid":    (sigmoid,                                  lambda z, a: a * (1 - a)),
    "tanh":       (np.tanh,                                  lambda z, a: 1 - a * a),
    "relu":       (lambda z: np.maximum(0, z),               lambda z, a: (z > 0).astype(z.dtype)),
    "leaky_relu": (lambda z: np.where(z > 0, z, 0.01 * z),   lambda z, a: np.where(z > 0, 1.0, 0.01).astype(z.dtype)),
}


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))   # subtracting the max avoids overflow
    return e / e.sum(axis=1, keepdims=True)


# ---------- Weight initialization ----------
def init_weights(n_in, n_out, method, rng):
    std = {"random": 0.01,                          # small fixed random values
           "xavier": np.sqrt(2.0 / (n_in + n_out)), # suits sigmoid / tanh
           "he":     np.sqrt(2.0 / n_in)}[method]   # suits ReLU / Leaky ReLU
    return rng.normal(0.0, std, size=(n_in, n_out))


class NeuralNetwork:
    """
    layer_sizes : e.g. [2000, 64, 32, 4] = 2000 inputs, two hidden layers, 4 classes.
                  Use 1 output unit for binary problems (sigmoid + binary cross-entropy);
                  with 2 or more units softmax + categorical cross-entropy is used.
    multilabel  : True gives every output unit its own sigmoid, so that several classes can be
                  right at the same time. Targets are then rows of 0 and 1.
    """

    def __init__(self, layer_sizes, activation="relu", init="he",
                 l1=0.0, l2=0.0, dropout=0.0, seed=42, dtype=np.float32, multilabel=False):
        self.layer_sizes, self.activation = layer_sizes, activation
        self.act, self.act_deriv = ACTIVATIONS[activation]
        self.l1, self.l2, self.dropout, self.dtype = l1, l2, dropout, dtype
        self.binary, self.multilabel = layer_sizes[-1] == 1, multilabel
        self.sigmoid_output = self.binary or multilabel
        self.rng = np.random.default_rng(seed)
        self.params = []                                   # [W1, b1, W2, b2, ...]
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.params.append(init_weights(n_in, n_out, init, self.rng).astype(dtype))
            self.params.append(np.zeros((1, n_out), dtype=dtype))
        self.n_layers = len(layer_sizes) - 1

    # ---------- Forward propagation ----------
    def forward(self, X, training=False):
        """z = a_prev . W + b,  a = activation(z). Keeps values needed by backward()."""
        self.a, self.z, self.masks = [X], [], []
        for i in range(self.n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            z = self.a[-1] @ W + b
            if i == self.n_layers - 1:                     # output layer
                a = sigmoid(z) if self.sigmoid_output else softmax(z)
            else:                                          # hidden layer
                a = self.act(z)
                mask = None
                if training and self.dropout > 0:
                    mask = inverted_dropout_mask(a.shape, self.dropout, self.rng, self.dtype)
                    a = a * mask
                self.masks.append(mask)
            self.z.append(z)
            self.a.append(a)
        return self.a[-1]

    # ---------- Loss ----------
    def data_loss(self, P, Y):
        """Binary or categorical cross-entropy, averaged over samples."""
        eps = 1e-7
        P = np.clip(P, eps, 1 - eps)
        if self.sigmoid_output:                            # one yes/no question per output unit
            return float(-np.mean(np.sum(Y * np.log(P) + (1 - Y) * np.log(1 - P), axis=1)))
        return float(-np.mean(np.sum(Y * np.log(P), axis=1)))

    def total_loss(self, P, Y):
        weights = self.params[0::2]
        return self.data_loss(P, Y) + l1_penalty(weights, self.l1) + l2_penalty(weights, self.l2)

    # ---------- Backpropagation ----------
    def backward(self, Y):
        """Gradients of the total loss, computed by hand with the chain rule."""
        n = len(Y)
        grads = [None] * len(self.params)
        # For softmax + cross-entropy AND sigmoid + BCE, dL/dz of the output layer is (P - Y).
        delta = (self.a[-1] - Y) / n
        for i in reversed(range(self.n_layers)):
            W = self.params[2 * i]
            dW = self.a[i].T @ delta                       # dL/dW = a_prev^T . delta
            if self.l1: dW += l1_gradient(W, self.l1)
            if self.l2: dW += l2_gradient(W, self.l2)
            grads[2 * i] = dW
            grads[2 * i + 1] = delta.sum(axis=0, keepdims=True)
            if i > 0:                                      # pass the error to the layer below
                delta = delta @ W.T
                mask = self.masks[i - 1]
                # a[i] already includes the dropout mask, so recompute the clean activation
                clean = self.a[i] if mask is None else self.act(self.z[i - 1])
                delta = delta * self.act_deriv(self.z[i - 1], clean)
                if mask is not None:
                    delta = delta * mask
        return grads

    # ---------- Training ----------
    def _targets(self, y):
        if self.multilabel:
            return np.asarray(y, dtype=self.dtype)
        if self.binary:
            return np.asarray(y, dtype=self.dtype).reshape(-1, 1)
        return np.eye(self.layer_sizes[-1], dtype=self.dtype)[y]    # one-hot

    def fit(self, X, y, X_val, y_val, optimizer, epochs=30, batch_size=32,
            patience=None, verbose=False):
        """Mini-batch training. `patience` switches on early stopping."""
        X, X_val = X.astype(self.dtype), X_val.astype(self.dtype)
        Y, Y_val, n = self._targets(y), self._targets(y_val), len(X)
        size = optimizer.batch_size(n, batch_size)
        stopper = EarlyStopping(patience) if patience else None
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        self.train_time, self.n_updates = 0.0, 0

        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            order = self.rng.permutation(n)                # shuffle every epoch
            for s in range(0, n, size):
                idx = order[s:s + size]
                self.forward(X[idx], training=True)
                optimizer.update(self.params, self.backward(Y[idx]))
                self.n_updates += 1
            self.train_time += time.perf_counter() - start # monitoring below is not timed

            for name, A, T, labels in (("train", X, Y, y), ("val", X_val, Y_val, y_val)):
                P = self.predict_proba(A)
                self.history[name + "_loss"].append(self.data_loss(P, T))
                self.history[name + "_acc"].append(float(np.mean(self._classes(P) == labels)))
            if verbose and (epoch == 1 or epoch % verbose == 0):
                h = self.history
                print(f"epoch {epoch:3d} | train loss {h['train_loss'][-1]:.4f} acc {h['train_acc'][-1]:.3f}"
                      f" | val loss {h['val_loss'][-1]:.4f} acc {h['val_acc'][-1]:.3f}")
            if stopper and stopper.should_stop(epoch, self.history["val_loss"][-1], self.params):
                break
        if stopper:                                        # go back to the best epoch
            self.params = stopper.best_params
            self.best_epoch = stopper.best_epoch
        return self

    # ---------- Prediction ----------
    def predict_proba(self, X):
        return self.forward(X.astype(self.dtype), training=False)

    def _classes(self, P):
        if self.multilabel:
            return (P >= 0.5).astype(int)
        return (P[:, 0] >= 0.5).astype(int) if self.binary else P.argmax(axis=1)

    def predict(self, X):
        return self._classes(self.predict_proba(X))


def gradient_check(model, X, y, eps=1e-5):
    """Compare backprop with numerical gradients for EVERY parameter (small, float64 networks).

    Numerical gradient: (L(w + eps) - L(w - eps)) / (2 * eps)
    Returns the standard relative error ||numerical - backprop|| / (||numerical|| + ||backprop||).
    """
    Y = model._targets(y)
    model.forward(X)
    grads, numerical = model.backward(Y), []
    for p in model.params:
        num = np.zeros_like(p)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + eps; up = model.total_loss(model.forward(X), Y)
            p[i] = old - eps; down = model.total_loss(model.forward(X), Y)
            p[i] = old
            num[i] = (up - down) / (2 * eps)
        numerical.append(num)
    a = np.concatenate([g.ravel() for g in grads])
    b = np.concatenate([g.ravel() for g in numerical])
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))
