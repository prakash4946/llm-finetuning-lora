"""LoRA (Low-Rank Adaptation) implemented from scratch in numpy.

A frozen base linear layer ``W0`` is adapted by a trainable low-rank
update ``delta = (alpha / r) * B @ A`` where ``A`` is ``r x d_in`` and
``B`` is ``d_out x r``.  Only ``A`` and ``B`` receive gradients
(derived by hand below); ``W0`` never changes.  After training, the
adapter can be merged into the base weights, and we verify that the
merged layer produces identical outputs.

This demonstrates the LoRA mechanism on a synthetic task.  It does
not fine-tune a real language model.
"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    probs = softmax(logits)
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    return float((np.argmax(logits, axis=1) == y).mean())


class LoRALinear:
    """Frozen base weight plus trainable low-rank adapter."""

    def __init__(self, w0: np.ndarray, rank: int = 4, alpha: float = 8.0,
                 seed: int = 0):
        self.w0 = w0.copy()          # frozen: never updated
        self.d_out, self.d_in = w0.shape
        self.rank, self.alpha = rank, alpha
        self.scaling = alpha / rank
        rng = np.random.default_rng(seed)
        # Standard LoRA init: A random Gaussian, B zero, so the adapter
        # starts as an exact no-op (delta = 0).
        self.A = rng.normal(0, 0.05, size=(rank, self.d_in))
        self.B = np.zeros((self.d_out, rank))

    def delta(self) -> np.ndarray:
        return self.scaling * (self.B @ self.A)

    def effective_weight(self) -> np.ndarray:
        return self.w0 + self.delta()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w0.T + self.scaling * (x @ self.A.T) @ self.B.T

    def trainable_parameters(self) -> int:
        return self.A.size + self.B.size

    def total_parameters(self) -> int:
        return self.w0.size + self.trainable_parameters()

    def loss_and_gradients(self, x: np.ndarray, y: np.ndarray):
        """Cross-entropy loss and hand-derived gradients for A and B.

        logits = x W0^T + s (x A^T) B^T,  s = alpha / r
        dL/dlogits = (softmax - onehot) / n
        dL/dB = s * dL/dlogits^T (x A^T)
        dL/dA = s * (dL/dlogits B)^T x
        """
        n = len(x)
        hidden = x @ self.A.T                       # (n, r)
        logits = x @ self.w0.T + self.scaling * hidden @ self.B.T
        loss = cross_entropy(logits, y)
        dlogits = softmax(logits)
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        grad_b = self.scaling * dlogits.T @ hidden
        grad_a = self.scaling * (dlogits @ self.B).T @ x
        return loss, grad_a, grad_b

    def fit(self, x, y, x_val=None, y_val=None, epochs: int = 60,
            lr: float = 0.05, batch_size: int = 256, seed: int = 1):
        """Train only A and B with Adam; W0 stays frozen."""
        rng = np.random.default_rng(seed)
        m_a, v_a = np.zeros_like(self.A), np.zeros_like(self.A)
        m_b, v_b = np.zeros_like(self.B), np.zeros_like(self.B)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        history = []
        for epoch in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                idx = order[start:start + batch_size]
                _loss, grad_a, grad_b = self.loss_and_gradients(x[idx], y[idx])
                step += 1
                for param, grad, m, v in (
                        ("A", grad_a, m_a, v_a), ("B", grad_b, m_b, v_b)):
                    m[:] = beta1 * m + (1 - beta1) * grad
                    v[:] = beta2 * v + (1 - beta2) * grad ** 2
                    m_hat = m / (1 - beta1 ** step)
                    v_hat = v / (1 - beta2 ** step)
                    update = lr * m_hat / (np.sqrt(v_hat) + eps)
                    if param == "A":
                        self.A -= update
                    else:
                        self.B -= update
            entry = {"epoch": epoch + 1,
                     "train_loss": round(cross_entropy(self.forward(x), y), 4),
                     "train_accuracy": round(accuracy(self.forward(x), y), 4)}
            if x_val is not None:
                entry["val_loss"] = round(
                    cross_entropy(self.forward(x_val), y_val), 4)
                entry["val_accuracy"] = round(
                    accuracy(self.forward(x_val), y_val), 4)
            history.append(entry)
        return history

    def merged_weight(self) -> np.ndarray:
        """Fold the adapter into the base weight for deployment."""
        return self.w0 + self.scaling * (self.B @ self.A)

    def merge_equivalence_error(self, x: np.ndarray) -> float:
        """Max |adapter forward - merged forward|; should be ~0."""
        merged = x @ self.merged_weight().T
        return float(np.abs(self.forward(x) - merged).max())


def train_full_finetune(w0, x, y, epochs: int = 60, lr: float = 0.05,
                        batch_size: int = 256, seed: int = 1):
    """Reference: train every entry of W (full fine-tuning) with Adam."""
    w = w0.copy()
    rng = np.random.default_rng(seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    step = 0
    for _epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x[idx], y[idx]
            logits = xb @ w.T
            dlogits = softmax(logits)
            dlogits[np.arange(len(xb)), yb] -= 1.0
            dlogits /= len(xb)
            grad = dlogits.T @ xb
            step += 1
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad ** 2
            w -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return w
