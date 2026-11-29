"""Differential privacy and secure aggregation for federated IoT intrusion detection.

Provides:
1. Gradient/Weight-update L2 clipping (enforces sensitivity bound C).
2. Gaussian mechanism for Rényi Differential Privacy (RDP).
3. Secure aggregation simulation (pairwise masking protocol or additive secret sharing).
"""

import copy
from typing import Dict, List, Optional
import torch


def clip_and_add_dp_noise(
    state_dict: Dict[str, torch.Tensor],
    global_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.1,
    seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Applies L2-norm clipping on the parameter delta (w - w_global) and adds Gaussian noise.

    Parameters
    ----------
    state_dict : Dict[str, torch.Tensor]
        Local client's updated state_dict.
    global_state_dict : Optional[Dict[str, torch.Tensor]]
        The initial global state_dict before local training. If provided, clipping
        and noise are applied to the delta (w_local - w_global).
    clip_norm : float
        Maximum L2 sensitivity threshold C.
    noise_multiplier : float
        Standard deviation multiplier sigma = noise_multiplier * clip_norm.
    seed : Optional[int]
        Random seed for reproducible noise generation.

    Returns
    -------
    privatized_state_dict : Dict[str, torch.Tensor]
        Locally differentially-private model state.
    """
    if seed is not None:
        torch.manual_seed(seed)

    noisy_state = {}

    if global_state_dict is not None:
        # Compute delta
        deltas = {k: state_dict[k] - global_state_dict[k] for k in state_dict}

        # Calculate total L2 norm across all floating-point parameter deltas
        total_norm_sq = sum(
            delta.norm(2).item() ** 2
            for delta in deltas.values()
            if delta.is_floating_point()
        )
        total_norm = total_norm_sq ** 0.5
        clip_factor = min(1.0, clip_norm / max(total_norm, 1e-8))

        # Clip deltas and add Gaussian perturbation
        sigma = noise_multiplier * clip_norm
        for k, delta in deltas.items():
            if delta.is_floating_point():
                clipped = delta * clip_factor
                if sigma > 0.0:
                    noise = torch.randn_like(delta) * sigma
                    noisy_state[k] = global_state_dict[k] + clipped + noise
                else:
                    noisy_state[k] = global_state_dict[k] + clipped
            else:
                noisy_state[k] = state_dict[k].clone()
    else:
        # Direct state perturbation
        for k, v in state_dict.items():
            if v.is_floating_point() and noise_multiplier > 0.0:
                sigma = noise_multiplier * clip_norm
                noise = torch.randn_like(v) * sigma
                noisy_state[k] = v + noise
            else:
                noisy_state[k] = v.clone()

    return noisy_state


def apply_secure_aggregation(
    client_states: List[Dict[str, torch.Tensor]],
) -> List[Dict[str, torch.Tensor]]:
    """Simulates zero-sum pairwise random masks (Bonawitz et al., CCS 2017 protocol).
    In this protocol:
    Client i and Client j generate a shared symmetric random mask S_{i,j}.
    Client i adds S_{i,j} if i < j, and subtracts S_{i,j} if i > j.
    When summed at the server, sum_i w_masked_i == sum_i w_i exactly, protecting
    individual client parameter confidentiality without altering the aggregate.
    """
    n = len(client_states)
    if n <= 1:
        return client_states

    masked_states = [copy.deepcopy(s) for s in client_states]

    # Generate pairwise masks
    for i in range(n):
        for j in range(i + 1, n):
            seed_ij = (i * 10007 + j * 99991) % (2**31 - 1)
            rng_ij = torch.Generator().manual_seed(seed_ij)
            for k, param in client_states[i].items():
                if param.is_floating_point():
                    mask = torch.randn(param.shape, generator=rng_ij, device=param.device, dtype=param.dtype)
                    masked_states[i][k] = masked_states[i][k] + mask
                    masked_states[j][k] = masked_states[j][k] - mask

    return masked_states
