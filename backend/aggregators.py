"""Aggregation algorithms for federated learning (LIMEN project).

Implemented methods:

* **FedAvg** – element-wise (optionally size-weighted) average of client weights.
* **FedProx** – server-side identical to FedAvg; the proximal term is applied
  client-side during local training (see ``client.train_local_arrays``).
* **Krum** – selects the single most central client update, robust to ``f``
  Byzantine clients (requires n > 2f + 2).
* **Trimmed Mean** – coordinate-wise trimmed mean.
* **LIMEN (LCA)** – limen-constrained aggregation per the registered proposal:
  client updates (relative to the FedAvg reference point) are norm-projected,
  their per-class damage is estimated with frozen-validation probe gradients,
  and convex weights closest to FedAvg are solved subject to per-class damage
  limens tau_c = tau_factor * max(fedavg_damage_c, 0). Divergent-but-honest
  clients are down-weighted only insofar as their updates actually damage a
  class — never merely for being different. Constraint slacks (if any) are
  always reported, never hidden.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.contiguous().view(-1).float() for v in state_dict.values()])


def _reconstruct_state_dict(template: Dict[str, torch.Tensor],
                            flat: torch.Tensor) -> Dict[str, torch.Tensor]:
    new_state = {}
    pointer = 0
    for name, tensor in template.items():
        numel = tensor.numel()
        new_state[name] = flat[pointer: pointer + numel].view_as(tensor).type_as(tensor)
        pointer += numel
    if pointer != flat.numel():
        raise ValueError("flat vector size does not match template state_dict")
    return new_state


# ---------------------------------------------------------------------------
# FedAvg / FedProx
# ---------------------------------------------------------------------------

def fed_average(state_dicts: List[Dict[str, torch.Tensor]],
                sizes: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("No client state_dicts provided for FedAvg.")
    if sizes is None:
        weights = np.full(len(state_dicts), 1.0 / len(state_dicts))
    else:
        s = np.asarray(sizes, dtype=np.float64)
        weights = s / s.sum()
    avg_state = copy.deepcopy(state_dicts[0])
    for key in avg_state.keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        w = torch.tensor(weights, dtype=torch.float32).view(
            [-1] + [1] * (stacked.dim() - 1))
        avg_state[key] = (stacked * w).sum(dim=0)
    return avg_state


def fed_prox(state_dicts: List[Dict[str, torch.Tensor]], mu: float = 0.01,
             sizes: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
    """Server-side FedProx == FedAvg; ``mu`` acts client-side (kept for API)."""
    return fed_average(state_dicts, sizes=sizes)


# ---------------------------------------------------------------------------
# Krum
# ---------------------------------------------------------------------------

def krum(state_dicts: List[Dict[str, torch.Tensor]],
         num_malicious: int = 1) -> Dict[str, torch.Tensor]:
    n = len(state_dicts)
    if n == 0:
        raise ValueError("No client state_dicts provided for Krum.")
    if n <= 2 * num_malicious + 2:
        raise ValueError(f"Krum requires n > 2f + 2 (got n={n}, f={num_malicious})")
    flats = [_flatten_state_dict(sd) for sd in state_dicts]
    distances = torch.zeros((n, n), dtype=torch.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = torch.norm(flats[i] - flats[j]).item()
            distances[i, j] = d
            distances[j, i] = d
    nb_selected = n - num_malicious - 2
    scores = []
    for i in range(n):
        dists = distances[i].clone()
        dists[i] = float("inf")
        scores.append(torch.topk(dists, nb_selected, largest=False).values.sum().item())
    selected_index = int(torch.argmin(torch.tensor(scores)))
    return copy.deepcopy(state_dicts[selected_index])


# ---------------------------------------------------------------------------
# Trimmed Mean
# ---------------------------------------------------------------------------

def trimmed_mean(state_dicts: List[Dict[str, torch.Tensor]],
                 trim_ratio: float = 0.1) -> Dict[str, torch.Tensor]:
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
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed = sorted_vals[trim_count: n_clients - trim_count]
        agg_state[key] = trimmed.mean(dim=0)
    return agg_state


# ---------------------------------------------------------------------------
# LIMEN (LCA)
# ---------------------------------------------------------------------------

def _lca_solve(deltas: np.ndarray, probe_grads: np.ndarray, sizes: np.ndarray,
               tau_factor: float = 0.5, rho: float = 1.5,
               slack_penalty: float = 1e3) -> Dict[str, Any]:
    """Convex-weight solve on flat update vectors (numpy float64).

    1. Project: cap each update norm at rho * median norm.
    2. damage[i, c] = <delta_i, probe_grad_c> (first-order class loss change).
    3. tau_c = tau_factor * max(FedAvg damage_c, 0), per-class rescaled for
       conditioning (equivalent constraints; factors returned).
    4. min ||w - p||^2 + M*||slack||^2  s.t. damage^T w - slack <= tau,
       w on the simplex, slack >= 0. SLSQP; a second start is tried before
       failing closed with RuntimeError.
    """
    n = len(deltas)
    n_classes = probe_grads.shape[0]
    sizes = np.asarray(sizes, dtype=np.float64)
    p = sizes / sizes.sum()

    norms = np.linalg.norm(deltas, axis=1)
    cap = rho * float(np.median(norms))
    scales = np.minimum(1.0, cap / np.maximum(norms, 1e-12))
    projected = deltas * scales[:, None]

    damage = projected @ probe_grads.T
    d_avg = p @ damage
    tau = tau_factor * np.maximum(d_avg, 0.0)
    cls_scale = np.maximum(np.abs(damage).max(axis=0), 1e-12)
    damage = damage / cls_scale
    d_avg = d_avg / cls_scale
    tau = tau / cls_scale

    def obj(x):
        w, s = x[:n], x[n:]
        return float((w - p) @ (w - p) + slack_penalty * s @ s)

    def jac(x):
        w, s = x[:n], x[n:]
        return np.concatenate([2 * (w - p), 2 * slack_penalty * s])

    cons = [
        {"type": "eq", "fun": lambda x: x[:n].sum() - 1.0,
         "jac": lambda x: np.concatenate([np.ones(n), np.zeros(n_classes)])},
        {"type": "ineq", "fun": lambda x: tau - (damage.T @ x[:n] - x[n:]),
         "jac": lambda x: np.concatenate([-damage.T, np.eye(n_classes)], axis=1)},
    ]
    bounds = [(0.0, 1.0)] * n + [(0.0, None)] * n_classes
    s0 = np.maximum(damage.T @ p - tau, 0.0)

    res = minimize(obj, np.concatenate([p, s0]), jac=jac, method="SLSQP",
                   bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    w, slacks = res.x[:n], res.x[n:]
    violation = float(np.max(damage.T @ w - tau - slacks))
    feasible = res.success and violation <= 1e-6 and abs(w.sum() - 1) <= 1e-6
    if not feasible:
        res2 = minimize(obj, np.concatenate([np.full(n, 1.0 / n), s0]), jac=jac,
                        method="SLSQP", bounds=bounds, constraints=cons,
                        options={"maxiter": 1000, "ftol": 1e-12})
        w, slacks = res2.x[:n], res2.x[n:]
        violation = float(np.max(damage.T @ w - tau - slacks))
        feasible = res2.success and violation <= 1e-6 and abs(w.sum() - 1) <= 1e-6
        if not feasible:
            raise RuntimeError(f"LCA QP failed to find a feasible solution "
                               f"(status={res2.status}: {res2.message})")
    w = np.maximum(w, 0.0)
    w = w / w.sum()
    return {"weights": w, "update": w @ projected, "damage": damage,
            "fedavg_damage": d_avg, "tau": tau, "damage_scale": cls_scale,
            "slacks": slacks, "projection_scales": scales,
            "solver_success": bool(feasible)}


def _probe_gradients(model, reference_state: Dict[str, torch.Tensor],
                     validation_loader: DataLoader, num_classes: int,
                     device: str = "cpu") -> np.ndarray:
    """Per-class mean-CE gradients at the reference model on frozen validation."""
    model.load_state_dict(reference_state)
    model.eval()
    xs, ys = [], []
    for xb, yb in validation_loader:
        xs.append(xb)
        ys.append(yb)
    X = torch.cat(xs).to(device)
    y = torch.cat(ys).to(device)
    grads = []
    for c in range(num_classes):
        mask = y == c
        if not bool(mask.any()):
            continue
        logits, _ = model(X[mask])
        loss = torch.nn.functional.cross_entropy(logits, y[mask])
        params = list(model.parameters())
        g = torch.autograd.grad(loss, params, allow_unused=True)
        # the auxiliary embedding head is unused by the classification loss
        g = [torch.zeros_like(p) if t is None else t for t, p in zip(g, params)]
        grads.append(torch.cat([t.reshape(-1) for t in g]).detach().cpu()
                     .numpy().astype(np.float64))
    if not grads:
        raise ValueError("validation loader contains no labelled samples")
    return np.stack(grads)


def limen_aggregation_with_info(
    state_dicts: List[Dict[str, torch.Tensor]],
    validation_loader: DataLoader,
    model_factory,
    num_features: int,
    num_classes: int,
    threshold_factor: float = 1.0,
    device: str = "cpu",
    tau_factor: float = 0.5,
    rho: float = 1.5,
    slack_penalty: float = 1e3,
    sizes: Optional[List[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """LCA aggregation returning (aggregated state_dict, diagnostics).

    ``threshold_factor`` is accepted for API compatibility but unused; the
    per-class limen is controlled by ``tau_factor``.
    """
    if not state_dicts:
        raise ValueError("No client state_dicts provided for LIMEN aggregation.")
    n = len(state_dicts)
    if sizes is None:
        sizes = [1] * n
    flats = torch.stack([_flatten_state_dict(sd) for sd in state_dicts])
    sizes_np = np.asarray(sizes, dtype=np.float64)
    p = sizes_np / sizes_np.sum()
    reference_flat = torch.tensor(p, dtype=torch.float32) @ flats
    reference_state = _reconstruct_state_dict(state_dicts[0], reference_flat)
    deltas = (flats - reference_flat).numpy().astype(np.float64)

    model = model_factory(num_features=num_features, num_classes=num_classes).to(device)
    probes = _probe_gradients(model, reference_state, validation_loader,
                              num_classes, device)
    info = _lca_solve(deltas, probes, sizes_np, tau_factor=tau_factor, rho=rho,
                      slack_penalty=slack_penalty)
    agg_flat = reference_flat + torch.from_numpy(info["update"]).float()
    agg_state = _reconstruct_state_dict(state_dicts[0], agg_flat)
    info_out = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in info.items()}
    return agg_state, info_out


def limen_aggregation(
    state_dicts: List[Dict[str, torch.Tensor]],
    validation_loader: DataLoader,
    model_factory,
    num_features: int,
    num_classes: int,
    threshold_factor: float = 1.0,
    device: str = "cpu",
    **kwargs,
) -> Dict[str, torch.Tensor]:
    state, _ = limen_aggregation_with_info(
        state_dicts, validation_loader, model_factory, num_features, num_classes,
        threshold_factor=threshold_factor, device=device, **kwargs)
    return state


# ---------------------------------------------------------------------------
# Generic dispatcher
# ---------------------------------------------------------------------------

def aggregate(state_dicts: List[Dict[str, torch.Tensor]], method: str = "fedavg",
              **kwargs) -> Dict[str, torch.Tensor]:
    method = method.lower()
    if method == "fedavg":
        return fed_average(state_dicts, sizes=kwargs.get("sizes"))
    elif method == "fedprox":
        return fed_prox(state_dicts, sizes=kwargs.get("sizes"))
    elif method == "krum":
        return krum(state_dicts, num_malicious=kwargs.get("num_malicious", 1))
    elif method == "trimmed":
        return trimmed_mean(state_dicts, trim_ratio=kwargs.get("trim_ratio", 0.1))
    elif method == "limen":
        return limen_aggregation(state_dicts, **kwargs)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")