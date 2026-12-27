"""Six optimization algorithms written from scratch with NumPy.

Every optimizer has two methods:
    batch_size(n, requested) -> how many samples are used for one update
    update(params, grads)    -> changes the parameters in place

params and grads are lists of arrays in the same order: [W1, b1, W2, b2, ...]
"""
import numpy as np


class MiniBatchGradientDescent:
    """w = w - lr * gradient, gradient averaged over a small batch."""

    def __init__(self, lr=0.1):
        self.lr = lr

    def batch_size(self, n, requested):
        return min(requested, n)

    def update(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class BatchGradientDescent(MiniBatchGradientDescent):
    """Same rule, but the gradient uses the whole training set: 1 update per epoch."""

    def batch_size(self, n, requested):
        return n


class StochasticGradientDescent(MiniBatchGradientDescent):
    """Same rule, but the gradient uses a single sample: n updates per epoch."""

    def batch_size(self, n, requested):
        return 1


class Momentum(MiniBatchGradientDescent):
    """v = beta * v - lr * gradient ;  w = w + v"""

    def __init__(self, lr=0.1, beta=0.9):
        super().__init__(lr)
        self.beta, self.v = beta, None

    def update(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.beta
            v -= self.lr * g
            p += v


class RMSProp(MiniBatchGradientDescent):
    """s = rho * s + (1 - rho) * gradient^2 ;  w = w - lr * gradient / (sqrt(s) + eps)"""

    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        super().__init__(lr)
        self.rho, self.eps, self.s = rho, eps, None

    def update(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        for p, g, s in zip(params, grads, self.s):
            s *= self.rho
            s += (1 - self.rho) * g * g
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam(MiniBatchGradientDescent):
    """Momentum (m) + RMSProp (v), both corrected for starting at zero."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m, self.v, self.t = None, None, 0

    def update(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        c1, c2 = 1 - self.beta1 ** self.t, 1 - self.beta2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


OPTIMIZERS = {
    "Batch GD": BatchGradientDescent,
    "SGD": StochasticGradientDescent,
    "Mini-Batch GD": MiniBatchGradientDescent,
    "Momentum": Momentum,
    "RMSProp": RMSProp,
    "Adam": Adam,
}
