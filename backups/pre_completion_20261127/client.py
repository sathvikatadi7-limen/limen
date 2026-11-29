"""Client‑side training utilities for LIMEN.

The functions here take a Pandas DataFrame (as loaded by ``backend.dataset``),
convert it to PyTorch tensors, and run a simple supervised training loop on the
provided model.  The goal is to simulate a federated‑learning client: each
client receives a copy of the global model, trains locally on its own data
partition, and then returns the updated ``state_dict``.

Only a minimal set of hyper‑parameters is exposed – they can be tweaked later
when you experiment with different federation settings.
"""

from typing import Tuple, Dict, Any
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd


def df_to_tensor(df: pd.DataFrame, label_col: str = "label") -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a DataFrame into feature and label tensors.

    - Features are returned as a float32 tensor with shape ``(n_samples, 1, n_features)``
      (the extra dimension is the sequence length required by the CNN‑GRU).
    - Labels are returned as a ``torch.long`` tensor with shape ``(n_samples,)``.
    The function raises a ``KeyError`` if the ``label_col`` is missing.
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame")
    # Features: drop the label column and cast to float32
    X_np = df.drop(columns=[label_col]).values.astype("float32")
    # Labels: cast to int64 (torch long)
    y_np = df[label_col].values.astype("int64")
    # Convert to tensors and add the sequence dimension (seq_len = 1)
    X = torch.from_numpy(X_np).unsqueeze(1)  # (n_samples, 1, n_features)
    y = torch.from_numpy(y_np).long()
    return X, y

def _df_to_tensor_dataset(df: pd.DataFrame, label_col: str = "label") -> TensorDataset:
    """Convert a DataFrame into a ``TensorDataset``.

    This is a thin wrapper around :func:`df_to_tensor` kept for backward
    compatibility with existing training code.
    """
    X, y = df_to_tensor(df, label_col=label_col)
    return TensorDataset(X, y)

    """Convert a DataFrame into a ``TensorDataset``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that contains feature columns plus a label column.
    label_col : str, optional
        Name of the column containing the target class.

    Returns
    -------
    TensorDataset
        Features are a float tensor of shape ``(n_samples, seq_len, n_features)``
        where ``seq_len`` is set to ``1`` for the tabular UNSW‑NB15 data.  Labels
        are a long tensor of shape ``(n_samples,)``.
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame")
    # Features: drop the label column
    X = df.drop(columns=[label_col]).values.astype("float32")
    y = df[label_col].values.astype("int64")
    # For the CNN‑GRU we treat each record as a sequence of length 1
    X = torch.from_numpy(X).unsqueeze(1)  # (n, 1, n_features)
    y = torch.from_numpy(y)
    return TensorDataset(X, y)


def train_local_model(
    model: nn.Module,
    train_df: pd.DataFrame,
    label_col: str = "label",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train ``model`` on the supplied DataFrame.

    Parameters
    ----------
    model : torch.nn.Module
        The neural‑network to train (e.g. ``DualHeadCNNGRU``).
    train_df : pd.DataFrame
        Training data – must include the label column.
    label_col : str, optional
        Name of the label column.
    epochs : int, default 5
        Number of training epochs.
    batch_size : int, default 256
        Mini‑batch size.
    lr : float, default 1e-3
        Learning rate for the Adam optimizer.

    Returns
    -------
    tuple
        ``(state_dict, metrics)`` where ``state_dict`` is the updated model
        parameters and ``metrics`` contains ``final_loss`` and ``final_accuracy``.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    dataset = _df_to_tensor_dataset(train_df, label_col=label_col)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)
            _, pred = torch.max(logits, dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)
        # (Optional) you could log per‑epoch metrics here
        # print(f"Epoch {epoch+1}/{epochs} – loss: {epoch_loss/total:.4f}, acc: {correct/total:.4f}")

    final_loss = epoch_loss / total if total else float("nan")
    final_accuracy = correct / total if total else float("nan")
    metrics = {"final_loss": final_loss, "final_accuracy": final_accuracy}
    return model.state_dict(), metrics
