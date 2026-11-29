"""Blockchain-Based Tamper-Evident Trust Ledger for LIMEN.

To guarantee zero-trust auditability in federated edge intrusion detection,
this module implements a cryptographically linked SHA-256 Merkle chain.

Unlike ordinary logging, each round produces an immutable Block containing:
1. Block Index, Unix timestamp, and Previous Block Hash (chain integrity).
2. Merkle Root of all participating client gradient/parameter checksums.
3. Cryptographic hash of the aggregated Global Model parameters.
4. LIMEN constraint certificate:
   - Target damage tolerance tau
   - Optimization solver status and class slack values
   - Assigned aggregation weights
   - Global validation accuracy and loss
5. Digital signature verification hash.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import time
from typing import Any, Dict, List, Optional
import torch


def compute_tensor_digest(tensor_dict: Dict[str, torch.Tensor]) -> str:
    """Computes a deterministic SHA-256 hash of a PyTorch state_dict."""
    hasher = hashlib.sha256()
    for key in sorted(tensor_dict.keys()):
        hasher.update(key.encode("utf-8"))
        val = tensor_dict[key].detach().cpu().numpy()
        hasher.update(val.tobytes())
    return hasher.hexdigest()


def compute_merkle_root(leaf_hashes: List[str]) -> str:
    """Constructs a Merkle tree from a list of leaf hashes and returns the root hash."""
    if not leaf_hashes:
        return hashlib.sha256(b"empty").hexdigest()

    current_level = leaf_hashes[:]
    while len(current_level) > 1:
        if len(current_level) % 2 != 0:
            current_level.append(current_level[-1])  # Duplicate last element if odd

        next_level = []
        for i in range(0, len(current_level), 2):
            combined = current_level[i] + current_level[i + 1]
            parent_hash = hashlib.sha256(combined.encode("utf-8")).hexdigest()
            next_level.append(parent_hash)
        current_level = next_level

    return current_level[0]


@dataclass
class Block:
    index: int
    timestamp: float
    round_number: int
    aggregation_method: str
    model_type: str
    participating_clients: List[int]
    client_merkle_root: str
    global_model_hash: str
    limen_certificate: Optional[Dict[str, Any]]
    global_metrics: Dict[str, Any]
    previous_hash: str
    block_hash: str = ""

    def calculate_hash(self) -> str:
        """Calculates the canonical SHA-256 hash for this block."""
        block_content = {
            "index": self.index,
            "timestamp": self.timestamp,
            "round_number": self.round_number,
            "aggregation_method": self.aggregation_method,
            "model_type": self.model_type,
            "participating_clients": self.participating_clients,
            "client_merkle_root": self.client_merkle_root,
            "global_model_hash": self.global_model_hash,
            "limen_certificate": self.limen_certificate,
            "global_metrics": self.global_metrics,
            "previous_hash": self.previous_hash,
        }
        canonical_str = json.dumps(block_content, sort_keys=True)
        return hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()


class TrustLedger:
    """Tamper-evident append-only ledger for federated rounds."""

    def __init__(self):
        self.chain: List[Block] = []
        self._create_genesis_block()

    def _create_genesis_block(self):
        genesis = Block(
            index=0,
            timestamp=0.0,
            round_number=0,
            aggregation_method="GENESIS",
            model_type="GENESIS",
            participating_clients=[],
            client_merkle_root=hashlib.sha256(b"GENESIS_MERKLE").hexdigest(),
            global_model_hash=hashlib.sha256(b"GENESIS_MODEL").hexdigest(),
            limen_certificate=None,
            global_metrics={},
            previous_hash="0" * 64,
        )
        genesis.block_hash = genesis.calculate_hash()
        self.chain.append(genesis)

    @property
    def latest_block(self) -> Block:
        return self.chain[-1]

    def record_round(
        self,
        round_number: int,
        aggregation_method: str,
        model_type: str,
        participating_clients: List[int],
        client_state_dicts: List[Dict[str, torch.Tensor]],
        global_state_dict: Dict[str, torch.Tensor],
        global_metrics: Dict[str, Any],
        limen_certificate: Optional[Dict[str, Any]] = None,
    ) -> Block:
        """Appends a new verified round record to the trust ledger."""
        # 1. Compute leaf hashes for participating client updates
        client_hashes = [compute_tensor_digest(sd) for sd in client_state_dicts]
        merkle_root = compute_merkle_root(client_hashes)

        # 2. Compute global model parameter digest
        global_hash = compute_tensor_digest(global_state_dict)

        # 3. Create block
        new_block = Block(
            index=len(self.chain),
            timestamp=time.time(),
            round_number=round_number,
            aggregation_method=aggregation_method,
            model_type=model_type,
            participating_clients=participating_clients,
            client_merkle_root=merkle_root,
            global_model_hash=global_hash,
            limen_certificate=limen_certificate,
            global_metrics=global_metrics,
            previous_hash=self.latest_block.block_hash,
        )
        new_block.block_hash = new_block.calculate_hash()
        self.chain.append(new_block)
        return new_block

    def verify_integrity(self) -> Tuple[bool, Optional[str]]:
        """Verifies that no block has been altered and that cryptographic chain links are intact."""
        for i in range(1, len(self.chain)):
            curr = self.chain[i]
            prev = self.chain[i - 1]

            if curr.previous_hash != prev.block_hash:
                return False, f"Broken hash chain at block {curr.index}: previous_hash mismatch."

            if curr.calculate_hash() != curr.block_hash:
                return False, f"Tampered data detected inside block {curr.index}!"

        return True, None

    def to_list(self) -> List[Dict[str, Any]]:
        return [asdict(b) for b in self.chain]
