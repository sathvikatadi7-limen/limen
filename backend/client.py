"""Client-side training utilities for LIMEN.

``train_local_model`` trains on a DataFrame (kept for the /train endpoint).
``train_local_arrays`` trains on preprocessed arrays with a row-index
partition — the path used by federated rounds. Both support the FedProx
proximal term via ``prox_mu``.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def df_to_tensor(df: pd.DataFrame, label_col: str = "label") -> Tuple[torch.Tensor, torch.Tensor]:
    """Features as float32 ``(n, 1, n_features)``; labels as int64 ``(n,)``."""
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame")
    X_np = df.drop(columns=[label_col]).to_numpy(dtype="float32")
    y_np = df[label_col].to_numpy(dtype="int64")
    return torch.from_numpy(X_np).unsqueeze(1), torch.from_numpy(y_np).long()


def _df_to_tensor_dataset(df: pd.DataFrame, label_col: str = "label") -> TensorDataset:
    X, y = df_to_tensor(df, label_col=label_col)
    return TensorDataset(X, y)


def _train_loop(model: nn.Module, loader: DataLoader, epochs: int, lr: float,
                prox_mu: float, init_params: Optional[list]) -> Dict[str, Any]:
    device = torch.device("cpu")
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    epoch_loss, correct, total = 0.0, 0, 0
    for _ in range(epochs):
        epoch_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            if prox_mu > 0 and init_params is not None:
                prox = sum(((p - p0) ** 2).sum()
                           for p, p0 in zip(model.parameters(), init_params))
                loss = loss + (prox_mu / 2) * prox
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)
    return {"final_loss": epoch_loss / total if total else float("nan"),
            "final_accuracy": correct / total if total else float("nan")}


def train_local_model(
    model: nn.Module,
    train_df: pd.DataFrame,
    label_col: str = "label",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    prox_mu: float = 0.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train ``model`` on a DataFrame; returns (state_dict, metrics)."""
    init_params = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    dataset = _df_to_tensor_dataset(train_df, label_col=label_col)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    metrics = _train_loop(model, loader, epochs, lr, prox_mu, init_params)
    return model.state_dict(), metrics


def train_local_arrays(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    row_idx: np.ndarray,
    epochs: int = 1,
    batch_size: int = 256,
    lr: float = 1e-3,
    prox_mu: float = 0.0,
    sample_cap: int = 4096,
    seed: int = 0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train on ``X[row_idx]`` (features ``(n, F)``), subsampling to
    ``sample_cap`` rows deterministically. Returns (state_dict, metrics)."""
    rng = np.random.default_rng(seed)
    if len(row_idx) > sample_cap:
        row_idx = rng.choice(row_idx, size=sample_cap, replace=False)
    init_params = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    Xt = torch.from_numpy(X[row_idx]).unsqueeze(1)
    yt = torch.from_numpy(y[row_idx]).long()
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    metrics = _train_loop(model, loader, epochs, lr, prox_mu, init_params)
    metrics["n_samples"] = int(len(row_idx))
    return model.state_dict(), metrics