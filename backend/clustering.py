"""Hybrid clustering-guided client selection for federated IoT networks.

In heterogeneous non-IID IoT edge environments, random client selection causes
divergence, redundant communication, and slow convergence.
This module profiles edge clients based on:
1. Label distribution histograms (empirical label distribution on each device).
2. Model parameter / gradient update similarity (or embedding prototypes).

It performs hybrid clustering (K-Means / Agglomerative) across the edge fleet
and selects representative clients stratified across clusters each round.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from sklearn.cluster import KMeans


def extract_client_profiles(
    y_train: np.ndarray,
    partitions: List[np.ndarray],
    num_classes: int,
    client_embeddings: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Computes a feature vector for each client characterizing its data distribution
    and optional learned latent representation.

    Parameters
    ----------
    y_train : np.ndarray
        Array of all training labels.
    partitions : List[np.ndarray]
        List of row indices assigned to each client.
    num_classes : int
        Total number of classes.
    client_embeddings : Optional[List[np.ndarray]]
        Optional prototype/embedding vector per client (e.g. from LEAT head_feat).

    Returns
    -------
    profiles : np.ndarray of shape (num_clients, feature_dim)
        Normalized profile vector for each client.
    """
    profiles = []
    for i, p in enumerate(partitions):
        # 1. Label distribution histogram
        client_labels = y_train[p]
        counts = np.bincount(client_labels, minlength=num_classes).astype(np.float32)
        total = max(float(len(client_labels)), 1.0)
        label_dist = counts / total

        # 2. Add embeddings if available
        if client_embeddings is not None and i < len(client_embeddings):
            emb = client_embeddings[i].flatten().astype(np.float32)
            emb_norm = np.linalg.norm(emb)
            if emb_norm > 1e-8:
                emb = emb / emb_norm
            profile = np.concatenate([label_dist, emb])
        else:
            profile = label_dist

        profiles.append(profile)

    return np.array(profiles, dtype=np.float32)


def select_clients_hybrid_clustering(
    profiles: np.ndarray,
    num_to_select: int,
    n_clusters: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[int], Dict[str, any]]:
    """Partitions clients into clusters based on distribution profiles and selects
    a stratified, diverse subset of representative clients.

    Parameters
    ----------
    profiles : np.ndarray (num_clients, feature_dim)
        Profile vectors for each client.
    num_to_select : int
        Number of clients to select for the federated round.
    n_clusters : Optional[int]
        Number of clusters to group clients into. If None, set to min(num_to_select, num_clients).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    selected_clients : List[int]
        Indices of chosen clients.
    cluster_info : Dict[str, any]
        Metadata regarding cluster assignments and distance to cluster centroids.
    """
    num_clients = len(profiles)
    if num_to_select >= num_clients:
        return list(range(num_clients)), {
            "n_clusters": 1,
            "cluster_labels": [0] * num_clients,
            "selected": list(range(num_clients)),
        }

    k = n_clusters if n_clusters is not None else max(1, min(num_to_select, num_clients))
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(profiles)

    # Group client indices by cluster
    clusters: Dict[int, List[int]] = {c: [] for c in range(k)}
    for client_idx, label in enumerate(cluster_labels):
        clusters[label].append(client_idx)

    # Within each cluster, sort clients by closeness to centroid for representative selection
    cluster_clients_sorted: Dict[int, List[int]] = {}
    for c in range(k):
        members = clusters[c]
        if not members:
            continue
        centroid = kmeans.cluster_centers_[c]
        dists = [float(np.linalg.norm(profiles[m] - centroid)) for m in members]
        sorted_members = [m for _, m in sorted(zip(dists, members))]
        cluster_clients_sorted[c] = sorted_members

    # Round-robin selection across clusters to ensure diverse non-IID representation
    selected: List[int] = []
    cluster_ptrs = {c: 0 for c in range(k)}
    rng = np.random.default_rng(seed)
    cluster_order = list(range(k))
    rng.shuffle(cluster_order)

    while len(selected) < num_to_select:
        progress = False
        for c in cluster_order:
            if len(selected) >= num_to_select:
                break
            members = cluster_clients_sorted.get(c, [])
            ptr = cluster_ptrs[c]
            if ptr < len(members):
                selected.append(members[ptr])
                cluster_ptrs[c] += 1
                progress = True
        if not progress:
            # All available clustered clients exhausted
            break

    selected.sort()
    cluster_info = {
        "n_clusters": k,
        "cluster_labels": cluster_labels.tolist(),
        "selected_clients": selected,
    }
    return selected, cluster_info
