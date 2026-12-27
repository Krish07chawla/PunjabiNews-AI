"""Four regularization techniques written from scratch with NumPy."""
import numpy as np


def l1_penalty(weights, lam):
    """lam * sum(|w|). Bias vectors are not penalised."""
    return lam * sum(np.abs(w).sum() for w in weights)


def l1_gradient(w, lam):
    return lam * np.sign(w)


def l2_penalty(weights, lam):
    """(lam / 2) * sum(w^2)."""
    return 0.5 * lam * sum((w * w).sum() for w in weights)


def l2_gradient(w, lam):
    return lam * w


def inverted_dropout_mask(shape, rate, rng, dtype=np.float32):
    """Random 0/1 mask divided by the keep probability.

    Dividing during training keeps the expected activation unchanged, so nothing
    has to be rescaled at prediction time ("inverted" dropout).
    """
    keep = 1.0 - rate
    return (rng.random(shape) < keep).astype(dtype) / keep


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs."""

    def __init__(self, patience=8):
        self.patience = patience
        self.best_loss, self.best_epoch, self.best_params = np.inf, 0, None

    def should_stop(self, epoch, val_loss, params):
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch = val_loss, epoch
            self.best_params = [p.copy() for p in params]
        return epoch - self.best_epoch >= self.patience
