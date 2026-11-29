"""Validation data utilities for LIMEN.

The server keeps a FROZEN, stratified validation set drawn from the training
partition (never the test set). Rare classes contribute at most ~10% of their
rows so clients still train on them. The split seed is fixed, so the probe
set is identical across rounds and sessions.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import dataset

FROZEN_VAL_SEED = 20261127


def get_validation_arrays(target: str = "label", per_class_cap: int = 200):
    """Return (X_val, y_val, class_names) for the frozen validation set."""
    arrays = dataset.get_arrays(target)
    y = arrays["y_train"]
    X = arrays["X_train"]
    rng = np.random.default_rng(FROZEN_VAL_SEED)
    val_idx = []
    for c in range(len(arrays["class_names"])):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n_val = max(1, min(per_class_cap, max(10, len(idx) // 10), len(idx) // 2))
        val_idx.append(idx[:n_val])
    val_idx = np.concatenate(val_idx)
    return X[val_idx], y[val_idx], arrays["class_names"]


def get_validation_loader(batch_size: int = 256, target: str = "label") -> DataLoader:
    """DataLoader yielding ``(x, y)`` with x shaped ``(batch, 1, n_features)``."""
    X_val, y_val, _ = get_validation_arrays(target)
    xt = torch.from_numpy(X_val)
    yt = torch.from_numpy(y_val).long()
    return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=False)