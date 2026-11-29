"""Validation data utilities for LIMEN.

Provides a DataLoader for a held‑out validation set. The simplest approach
re‑uses :func:`dataset.load_full_dataset` with ``train_test_split=True`` and
returns the test split as a ``torch.utils.data.DataLoader`` yielding batches
``(x, y)`` compatible with the CNN‑GRU model (features are reshaped to
``(batch, 1, n_features)``).
"""

from torch.utils.data import DataLoader, TensorDataset
import torch
from . import dataset
from .client import df_to_tensor


def get_validation_loader(batch_size: int = 256) -> DataLoader:
    """Return a DataLoader over the validation portion of the UNSW‑NB15 data.

    The function performs a stratified split (30 % test) and builds a
    ``TensorDataset`` from the resulting ``DataFrame``.  The feature tensors are
    reshaped to ``(batch, 1, n_features)`` because the model expects a sequence
    length of ``1``.
    """
    # Load train / test split; we treat the *test* set as validation.
    _, test_df = dataset.load_full_dataset(train_test_split=True)
    # Identify label column (same logic used elsewhere).
    label_col = "label" if "label" in test_df.columns else "class"
    # Convert to tensors.
    x_tensor, y_tensor = df_to_tensor(test_df, label_col=label_col)
    # Model expects a sequence dimension of 1.
    x_tensor = x_tensor.unsqueeze(1)  # (batch, seq_len=1, n_features)
# No need to unsqueeze – df_to_tensor already adds the sequence dimension
    dataset_obj = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset_obj, batch_size=batch_size, shuffle=False)
