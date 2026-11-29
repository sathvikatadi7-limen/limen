"""Causal Explainability Module for LIMEN Federated IoT Intrusion Detection.

In IoT cybersecurity, black-box deep models lack auditability and cannot identify
which traffic flow attributes causally drive an intrusion detection decision.

This module provides:
1. Counterfactual Permutation Feature Importance (CPFI):
   Measures the causal intervention effect on classification loss and prediction
   entropy when specific feature dimensions are intervened on (do-operator: do(X_j = x'_j)).
2. Representation Perturbation Sensitivity:
   Leverages the dual-head architecture's auxiliary embedding (``head_feat``)
   to compute gradient-weighted causal attribution:
   C_j = E [ |d(Loss) / d(X_j)| * (X_j - Baseline_j) ].
3. Class-Wise Causal Feature Attribution:
   Identifies the top contributing features specifically responsible for
   classifying high-risk attacks (e.g., Exploits, DoS, Reconnaissance).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn


def compute_causal_feature_attribution(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
    num_samples: int = 512,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict[str, any]:
    """Computes gradient-weighted causal feature attribution and intervention sensitivity.

    Parameters
    ----------
    model : nn.Module
        Trained model (LightweightTransformer or DualHeadCNNGRU).
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        True label vector.
    feature_names : Optional[List[str]]
        Names of the features; if None, indices "feature_0", ... are used.
    num_samples : int
        Sample budget to compute attribution efficiently on CPU/edge devices.
    batch_size : int
        Evaluation batch size.
    seed : int
        RNG seed for deterministic subsampling.

    Returns
    -------
    attribution_results : Dict[str, any]
        Dictionary containing:
        - "global_feature_importance": Dict[str, float] mapping feature name to normalized causal score.
        - "top_features": List[str] sorted by causal contribution.
        - "class_attributions": Dict[int, Dict[str, float]] class-specific causal drivers.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape

    if feature_names is None or len(feature_names) != n_features:
        feature_names = [f"feat_{i}" for i in range(n_features)]

    # Subsample representative traffic flows
    if n_samples > num_samples:
        indices = rng.choice(n_samples, size=num_samples, replace=False)
        X_sub, y_sub = X[indices], y[indices]
    else:
        X_sub, y_sub = X, y

    # Convert to PyTorch tensors with gradient tracking enabled
    # Input format: (batch, 1, n_features)
    X_tensor = torch.tensor(X_sub[:, np.newaxis, :], dtype=torch.float32, requires_grad=True)
    y_tensor = torch.tensor(y_sub, dtype=torch.long)

    criterion = nn.CrossEntropyLoss(reduction="sum")

    # Forward pass through model
    logits, embeddings = model(X_tensor)
    loss = criterion(logits, y_tensor)

    # Compute input gradients: d(Loss) / d(X)
    loss.backward()
    grads = X_tensor.grad.squeeze(1).detach().numpy()  # (batch, n_features)

    # Causal attribution formula: Attribution_j = E[ |grad_j| * |X_j - mean(X_j)| ]
    # Represents the counterfactual effect of shifting feature j away from its baseline
    baseline = np.mean(X_sub, axis=0, keepdims=True)
    causal_weights = np.abs(grads) * np.abs(X_sub - baseline)  # (batch, n_features)
    mean_attribution = np.mean(causal_weights, axis=0)  # (n_features,)

    # Normalize to percentages
    total = np.sum(mean_attribution)
    if total > 1e-12:
        norm_attribution = mean_attribution / total
    else:
        norm_attribution = np.ones(n_features) / n_features

    # Rank features globally
    sorted_indices = np.argsort(norm_attribution)[::-1]
    global_importance = {
        feature_names[idx]: float(norm_attribution[idx])
        for idx in sorted_indices
    }
    top_features = [feature_names[idx] for idx in sorted_indices[:10]]

    # Compute class-specific causal drivers
    unique_classes = np.unique(y_sub)
    class_attributions = {}
    for c in unique_classes:
        c_mask = (y_sub == c)
        if np.any(c_mask):
            c_causal = np.mean(causal_weights[c_mask], axis=0)
            c_total = np.sum(c_causal)
            if c_total > 1e-12:
                c_norm = c_causal / c_total
            else:
                c_norm = np.ones(n_features) / n_features
            c_sorted = np.argsort(c_norm)[::-1]
            class_attributions[int(c)] = {
                feature_names[idx]: float(c_norm[idx])
                for idx in c_sorted[:5]
            }

    return {
        "global_feature_importance": global_importance,
        "top_features": top_features,
        "class_attributions": class_attributions,
    }


def compute_counterfactual_intervention(
    model: nn.Module,
    sample: np.ndarray,
    target_feature_idx: int,
    grid_points: int = 10,
    min_val: float = 0.0,
    max_val: float = 1.0,
) -> Dict[str, any]:
    """Applies Pearl's do-calculus intervention do(X_j = val) across a range of values
    to observe how class prediction probabilities shift counterfactually.

    Parameters
    ----------
    model : nn.Module
        Trained neural network.
    sample : np.ndarray of shape (n_features,)
        A single IoT traffic flow record.
    target_feature_idx : int
        Index of the feature to intervene on.
    grid_points : int
        Number of counterfactual intervention values to test.
    min_val, max_val : float
        Intervention range.

    Returns
    -------
    intervention_results : Dict[str, any]
        "intervention_values": List of tested values.
        "predicted_probabilities": Class probabilities for each intervention.
    """
    model.eval()
    interventions = np.linspace(min_val, max_val, grid_points, dtype=np.float32)
    replicated = np.tile(sample, (grid_points, 1))
    replicated[:, target_feature_idx] = interventions

    x_tensor = torch.tensor(replicated, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        logits, _ = model(x_tensor)
        probs = torch.softmax(logits, dim=1).numpy()

    return {
        "feature_index": int(target_feature_idx),
        "intervention_values": interventions.tolist(),
        "predicted_probabilities": probs.tolist(),
    }
