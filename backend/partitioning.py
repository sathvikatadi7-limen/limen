"""Client partitioning for LIMEN.

``dirichlet_partition`` implements the label-skew Dirichlet partitioning from
the registered proposal (alpha controls heterogeneity). ``select_clients`` is
kept for backward compatibility with earlier phases.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def dirichlet_partition(labels: np.ndarray, n_clients: int, alpha: float,
                        seed: int = 42, min_client_size: int = 20) -> List[np.ndarray]:
    """Partition row indices across clients with Dirichlet label skew.

    Returns a list of index arrays that are disjoint and cover every row
    exactly once. Deterministic for a given seed. Raises RuntimeError if a
    balanced-enough partition cannot be found (fail-closed, no silent retry
    with different semantics).
    """
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    classes = np.unique(labels)
    for attempt in range(20):
        rng = np.random.default_rng(seed + attempt)
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = indices[labels == c]
            rng.shuffle(idx_c)
            if len(idx_c) < n_clients:
                for i, j in enumerate(idx_c):
                    parts[i % n_clients].append(int(j))
                continue
            props = rng.dirichlet(np.full(n_clients, alpha))
            counts = np.floor(props * len(idx_c)).astype(int)
            remainder = len(idx_c) - counts.sum()
            frac = props * len(idx_c) - counts
            for i in np.argsort(-frac)[:remainder]:
                counts[i] += 1
            start = 0
            for i in range(n_clients):
                parts[i].extend(idx_c[start:start + counts[i]].tolist())
                start += counts[i]
        if min(len(p) for p in parts) >= min_client_size:
            return [np.asarray(sorted(p), dtype=np.int64) for p in parts]
    raise RuntimeError(f"Dirichlet partition failed min_client_size={min_client_size} "
                       f"after 20 attempts (alpha={alpha}, seed={seed})")


def _label_vector(df: pd.DataFrame, label_col: str = "label") -> np.ndarray:
    labels = df[label_col].values
    n_classes = len(np.unique(labels))
    one_hot = np.zeros((len(labels), n_classes))
    one_hot[np.arange(len(labels)), labels] = 1
    return one_hot


def select_clients(df: pd.DataFrame, num_clients: int, strategy: str = "cluster",
                   random_state: int = 42) -> List[int]:
    """Legacy helper: return representative row indices via K-Means."""
    if strategy != "cluster":
        return list(range(num_clients))
    X = _label_vector(df)
    km = KMeans(n_clusters=num_clients, random_state=random_state).fit(X)
    return [int(np.where(km.labels_ == c)[0][0]) for c in range(num_clients)]