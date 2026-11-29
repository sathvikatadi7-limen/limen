"""Aggregation algorithms for federated learning (LIMEN project).

This module provides a collection of functions that take a list of client model
state dictionaries (the ``state_dict`` returned by ``client.train_local_model``)
and produce a single aggregated state dictionary.

Implemented methods (Phase 4):

* **FedAvg** – simple element‑wise average of all client weights.
* **FedProx** – for aggregation we still perform a weighted average; the
  proximal term is applied on the client side during training, so the server
  aggregation is identical to FedAvg.  A stub is provided for completeness.
* **Krum** – selects the single client update that is most *central* according
  to Euclidean distance, robust to up to ``f`` Byzantine clients.
* **Trimmed Mean** – computes an element‑wise trimmed mean, discarding the
  highest and lowest ``trim_ratio`` fraction of values.

A placeholder for the proposed **LIMEN** method is also included – it raises
``NotImplementedError`` until Phase 5 is tackled.
"""

from __future__ import annotations

from typing import List, Dict, Any
import torch
from torch.utils.data import DataLoader
import copy
import math

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten all tensors in a ``state_dict`` into a 1‑D torch tensor.
    The order of parameters is deterministic because ``state_dict`` preserves
    insertion order.
    """
    flat = [v.contiguous().view(-1).float() for v in state_dict.values()]
    return torch.cat(flat)

def _reconstruct_state_dict(template: Dict[str, torch.Tensor], flat: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Re‑build a state dict from a flattened tensor using the shape information
    from ``template``.
    """
    new_state = {}
    pointer = 0
    for name, tensor in template.items():
        numel = tensor.numel()
        new_state[name] = flat[pointer : pointer + numel].view_as(tensor).type_as(tensor)
        pointer += numel
    return new_state

# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------

def fed_average(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Element‑wise average of client ``state_dict`` objects.

    Parameters
    ----------
    state_dicts : list of dict
        List of client model parameters.
    Returns
    -------
    dict
        Averaged model parameters.
    """
    if not state_dicts:
        raise ValueError("No client state_dicts provided for FedAvg.")
    # Deep‑copy the first dict to avoid mutating inputs
    avg_state = copy.deepcopy(state_dicts[0])
    for key in avg_state.keys():
        # Stack tensors from all clients along a new dimension and compute mean
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        avg_state[key] = stacked.mean(dim=0)
    return avg_state

# ---------------------------------------------------------------------------
# FedProx (server side – identical to FedAvg)
# ---------------------------------------------------------------------------

def fed_prox(state_dicts: List[Dict[str, torch.Tensor]], mu: float = 0.01) -> Dict[str, torch.Tensor]:
    """Placeholder for FedProx aggregation.

    In the original FedProx algorithm the proximal term is applied during client
    local training; the server simply averages the resulting updates.  Therefore
    this function currently returns the standard FedAvg result.
    """
    # The ``mu`` argument is kept for API compatibility.
    return fed_average(state_dicts)

# ---------------------------------------------------------------------------
# Krum
# ---------------------------------------------------------------------------

def krum(state_dicts: List[Dict[str, torch.Tensor]], num_malicious: int = 1) -> Dict[str, torch.Tensor]:
    """Krum robust aggregation – selects a single most‑central client update.

    Parameters
    ----------
    state_dicts : list of dict
        Client model parameters.
    num_malicious : int, default 1
        Upper bound on the number of Byzantine (malicious) clients ``f``.
        The algorithm assumes ``n > 2f + 2`` where ``n`` is the number of
        client updates.
    Returns
    -------
    dict
        The state dict of the selected client.
    """
    n = len(state_dicts)
    if n == 0:
        raise ValueError("No client state_dicts provided for Krum.")
    if n <= 2 * num_malicious + 2:
        raise ValueError(
            f"Krum requires n > 2f + 2 (got n={n}, f={num_malicious})"
        )

    # Flatten each state_dict for distance computation.
    flats = [_flatten_state_dict(sd) for sd in state_dicts]
    # Compute pairwise Euclidean distances (squared for efficiency).
    distances = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = torch.norm(flats[i] - flats[j]).item()
            distances[i, j] = d
            distances[j, i] = d
    # For each client, sum the smallest (n - f - 2) distances.
    nb_selected = n - num_malicious - 2
    scores = []
    for i in range(n):
        # Exclude self‑distance (zero) by taking the smallest nb_selected among the others.
        dists = distances[i].clone()
        dists[i] = float("inf")  # ignore self
        smallest = torch.topk(dists, nb_selected, largest=False).values.sum().item()
        scores.append(smallest)
    # Choose the client with the minimal score.
    selected_index = int(torch.argmin(torch.tensor(scores)))
    # Return a deep copy to avoid side‑effects.
    return copy.deepcopy(state_dicts[selected_index])

# ---------------------------------------------------------------------------
# Trimmed Mean
# ---------------------------------------------------------------------------

def trimmed_mean(state_dicts: List[Dict[str, torch.Tensor]], trim_ratio: float = 0.1) -> Dict[str, torch.Tensor]:
    """Element‑wise trimmed mean aggregation.

    Parameters
    ----------
    state_dicts : list of dict
        Client model parameters.
    trim_ratio : float, default 0.1
        Fraction of extreme values to discard on each side (e.g., ``0.1``
        discards the lowest 10 % and the highest 10 %).  The value must be in
        ``[0, 0.5)``.
    Returns
    -------
    dict
        Aggregated state dict.
    """
    if not (0 <= trim_ratio < 0.5):
        raise ValueError("trim_ratio must be between 0 (inclusive) and 0.5 (exclusive).")
    if not state_dicts:
        raise ValueError("No client state_dicts provided for trimmed mean.")
    n_clients = len(state_dicts)
    trim_count = int(math.floor(trim_ratio * n_clients))
    if 2 * trim_count >= n_clients:
        raise ValueError("trim_ratio too large for the number of client updates.")

    agg_state = copy.deepcopy(state_dicts[0])
    for key in agg_state.keys():
        # Stack values for this parameter across clients.
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)  # (n, ...)
        # Sort along the client dimension.
        sorted_vals, _ = torch.sort(stacked, dim=0)
        # Discard the extremes.
        trimmed = sorted_vals[trim_count : n_clients - trim_count]
        agg_state[key] = trimmed.mean(dim=0)
    return agg_state

# ---------------------------------------------------------------------------
# LIMEN (placeholder – to be implemented in Phase 5)
# ---------------------------------------------------------------------------

def limen_aggregation(
    state_dicts: List[Dict[str, torch.Tensor]],
    validation_loader: DataLoader,
    model_factory,
    num_features: int,
    num_classes: int,
    threshold_factor: float = 1.0,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """LIMEN class‑wise damage‑constrained aggregation.

    The algorithm follows the description in the project plan:

    1. Compute a FedAvg baseline model and its loss on the validation set.
    2. For each client, evaluate the model (with that client’s state) on the
       validation set and compute the *damage* = client_loss – baseline_loss.
    3. Derive a threshold per class (here approximated globally) as
       ``threshold_factor * median(damage)``.
    4. Clients whose damage exceeds the threshold are considered harmful and
       are filtered out.
    5. The remaining clients are re‑weighted uniformly (or proportionally to
       ``1 - damage``) and their state_dicts are averaged.

    Parameters
    ----------
    state_dicts: list of client ``state_dict`` objects.
    validation_loader: ``torch.utils.data.DataLoader`` yielding ``(x, y)``
        batches compatible with the model (features shaped ``(batch, 1, n)``).
    model_factory: callable that returns a fresh model instance given
        ``num_features`` and ``num_classes``.
    num_features, num_classes: dimensions needed by ``model_factory``.
    threshold_factor: multiplier for the median damage to obtain the cutoff.
    device: torch device string.
    """
    if not state_dicts:
        raise ValueError("No client state_dicts provided for LIMEN aggregation.")
    # 1. Baseline FedAvg model
    baseline_state = fed_average(state_dicts)
    model = model_factory(num_features=num_features, num_classes=num_classes).to(device)
    model.load_state_dict(baseline_state)
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        total_loss = 0.0
        total_cnt = 0
        for x, y in validation_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = loss_fn(logits.squeeze(1), y)
            total_loss += loss.item() * y.size(0)
            total_cnt += y.size(0)
        baseline_loss = total_loss / total_cnt if total_cnt else 0.0
    # 2. Compute damage per client
    damages: List[float] = []
    client_losses: List[float] = []
    for sd in state_dicts:
        model.load_state_dict(sd)
        model.eval()
        loss_sum = 0.0
        cnt = 0
        with torch.no_grad():
            for x, y in validation_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = loss_fn(logits.squeeze(1), y)
                loss_sum += loss.item() * y.size(0)
                cnt += y.size(0)
        client_loss = loss_sum / cnt if cnt else 0.0
        client_losses.append(client_loss)
        damages.append(client_loss - baseline_loss)
    # 3. Determine threshold
    median_damage = torch.median(torch.tensor(damages, dtype=torch.float32)).item()
    threshold = threshold_factor * median_damage
    # 4. Filter harmful clients (damage > threshold)
    good_indices = [i for i, d in enumerate(damages) if d <= threshold]
    if not good_indices:
        # fallback: use all clients if everything filtered out
        good_indices = list(range(len(state_dicts)))
    good_state_dicts = [state_dicts[i] for i in good_indices]
    # 5. Re‑weight uniformly and average
    return fed_average(good_state_dicts)

    """Placeholder for the LIMEN class‑wise damage‑constrained aggregation.

    The full implementation will be added in Phase 5.  For now the function
    raises ``NotImplementedError`` so that callers are aware that it is not yet
    available.
    """
    raise NotImplementedError("LIMEN aggregation not implemented yet – see Phase 5.")

# ---------------------------------------------------------------------------
# Generic dispatcher (convenient for API usage)
# ---------------------------------------------------------------------------

def aggregate(state_dicts: List[Dict[str, torch.Tensor]], method: str = "fedavg", **kwargs) -> Dict[str, torch.Tensor]:
    """Dispatch to the requested aggregation method.

    Parameters
    ----------
    state_dicts : list of dict
        Client model parameters.
    method : str, default "fedavg"
        One of ``"fedavg"``, ``"fedprox"``, ``"krum"``, ``"trimmed"`` or ``"limen"``.
    **kwargs : dict
        Additional arguments passed to the underlying method (e.g., ``num_malicious``
        for Krum or ``trim_ratio`` for trimmed mean).
    """
    method = method.lower()
    if method == "fedavg":
        return fed_average(state_dicts)
    elif method == "fedprox":
        return fed_prox(state_dicts, **kwargs)
    elif method == "krum":
        return krum(state_dicts, **kwargs)
    elif method == "trimmed":
        return trimmed_mean(state_dicts, **kwargs)
    elif method == "limen":
        return limen_aggregation(state_dicts, **kwargs)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")
