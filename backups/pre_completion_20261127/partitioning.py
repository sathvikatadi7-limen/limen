import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from typing import List

def _label_vector(df: pd.DataFrame, label_col: str = "label") -> np.ndarray:
    """Encode class labels as one‑hot vectors for clustering."""
    labels = df[label_col].values
    n_classes = len(np.unique(labels))
    one_hot = np.zeros((len(labels), n_classes))
    one_hot[np.arange(len(labels)), labels] = 1
    return one_hot

def select_clients(df: pd.DataFrame, num_clients: int, strategy: str = "cluster", random_state: int = 42) -> List[int]:
    """Return a list of client identifiers.

    *cluster* groups samples by their label distribution using K‑Means and picks
    one representative index per cluster. Other strategies fall back to the first
    ``num_clients`` rows.
    """
    if strategy != "cluster":
        return list(range(num_clients))

    X = _label_vector(df)
    km = KMeans(n_clusters=num_clients, random_state=random_state).fit(X)
    client_ids = []
    for c in range(num_clients):
        idx = np.where(km.labels_ == c)[0][0]
        client_ids.append(int(idx))
    return client_ids
