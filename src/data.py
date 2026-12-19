"""Synthetic task for the from-scratch LoRA experiment.

A frozen random base weight matrix ``W0`` maps inputs to class logits.
The *target* behaviour is ``W0 + delta`` where ``delta`` is exactly
low-rank (rank 2), mimicking the LoRA hypothesis that task adaptation
needs only a low-rank update.  Labels are sampled from the target
model, so a rank-r adapter should be able to recover most of the gap
while training far fewer parameters than full fine-tuning.

This is a controlled numpy simulation of the LoRA mechanism.  It is
not fine-tuning a real language model and makes no claim about LLM
quality.
"""
from __future__ import annotations

import numpy as np


def make_task(d_in: int = 48, d_out: int = 8, true_rank: int = 2,
              n_train: int = 6000, n_test: int = 1000, seed: int = 3,
              noise: float = 0.35, delta_scale: float = 1.6):
    """Return dict with base weight, true delta, and train/test splits."""
    rng = np.random.default_rng(seed)
    w0 = rng.normal(0, 1.0 / np.sqrt(d_in), size=(d_out, d_in))
    a_true = rng.normal(0, 1.0, size=(true_rank, d_in))
    b_true = rng.normal(0, 1.0, size=(d_out, true_rank))
    delta = delta_scale * (b_true @ a_true) / np.sqrt(d_in)
    w_target = w0 + delta

    def sample(n):
        x = rng.normal(0, 1.0, size=(n, d_in))
        logits = x @ w_target.T + noise * rng.normal(0, 1.0, size=(n, d_out))
        y = np.argmax(logits, axis=1)
        return x, y

    x_train, y_train = sample(n_train)
    x_test, y_test = sample(n_test)
    return {
        "w0": w0, "delta": delta, "w_target": w_target,
        "x_train": x_train, "y_train": y_train,
        "x_test": x_test, "y_test": y_test,
        "d_in": d_in, "d_out": d_out, "true_rank": true_rank,
    }
