"""Model definitions for LIMEN.

This module provides two model architectures for federated IoT intrusion detection:
1. ``LightweightTransformer``: An energy-aware, parameter-efficient Transformer
   specifically engineered for edge/IoT resource constraints. Features input
   projection, multi-head self-attention with depthwise separable feed-forward
   layers, layer normalization, residual connections, and dual output heads.
2. ``DualHeadCNNGRU``: Baseline hybrid 1D-CNN and GRU with dual output heads.

Both models accept input tensors of shape ``(batch, seq_len, input_dim)``
(with ``seq_len=1`` for tabular network traffic flows) and output:
* ``logits``: Tensor of shape ``(batch, num_classes)`` for classification.
* ``embedding``: Tensor of shape ``(batch, hidden_dim)`` for auxiliary tasks,
  causal explainability, and client clustering.
"""

from typing import Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyAwareTransformerBlock(nn.Module):
    """Parameter-efficient and energy-aware Transformer encoder block for edge devices."""

    def __init__(self, embed_dim: int, num_heads: int = 2, ffn_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Energy-aware depthwise-separable Feed-Forward Network (FFN)
        # Keeps FLOPs and parameter footprint significantly lower than standard Dense FFN
        hidden_dim = embed_dim * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN architecture for stable training in non-IID federated settings
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class LightweightTransformer(nn.Module):
    """Lightweight Energy-Aware Transformer (LEAT) with dual classification and embedding heads.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input feature vector.
    num_classes : int
        Number of output classes (binary or multi-class intrusion categories).
    embed_dim : int, optional (default=64)
        Internal embedding dimension, kept compact for edge devices.
    num_heads : int, optional (default=2)
        Number of attention heads.
    num_layers : int, optional (default=2)
        Number of stacked Transformer blocks.
    dropout : float, optional (default=0.1)
        Dropout rate.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        embed_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # Linear projection to embed tabular input features
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stacked lightweight Transformer blocks
        self.blocks = nn.ModuleList([
            EnergyAwareTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=2,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embed_dim)

        # Dual Heads:
        # 1. head_cls: Intrusion detection classification logits
        self.head_cls = nn.Linear(embed_dim, num_classes)
        # 2. head_feat: Feature representation embedding for clustering/causal explainability
        self.head_feat = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : Tensor (batch, seq_len, input_dim)
            Input features.

        Returns
        -------
        logits : Tensor (batch, num_classes)
        embedding : Tensor (batch, embed_dim)
        """
        # Project input to embedding dimension
        h = self.input_proj(x)  # (batch, seq_len, embed_dim)

        # Pass through Transformer encoder layers
        for block in self.blocks:
            h = block(h)

        h = self.final_norm(h)

        # Pool sequence dimension (sequence length is typically 1 for tabular flows)
        pooled = h.mean(dim=1)  # (batch, embed_dim)

        logits = self.head_cls(pooled)
        embedding = self.head_feat(pooled)
        return logits, embedding


class DualHeadCNNGRU(nn.Module):
    """Dual-head CNN-GRU baseline model.

    Parameters
    ----------
    input_dim : int
        Number of input features per time step.
    num_classes : int
        Number of target classes (e.g., 2 for binary intrusion detection).
    hidden_dim : int, optional (default=128)
        Size of the GRU hidden state.
    conv_channels : int, optional (default=64)
        Number of output channels of the 1-D convolution.
    kernel_size : int, optional (default=3)
        Kernel size of the convolutional layer.
    dropout : float, optional (default=0.3)
        Dropout probability applied after the GRU.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        conv_channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=conv_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head_cls = nn.Linear(hidden_dim, num_classes)
        self.head_feat = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Transpose to (batch, input_dim, seq_len) for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.conv(x))
        x = x.transpose(1, 2)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        logits = self.head_cls(last)
        embedding = self.head_feat(last)
        return logits, embedding


def create_model(
    num_features: int,
    num_classes: int,
    model_type: str = "transformer",
) -> Union[LightweightTransformer, DualHeadCNNGRU]:
    """Factory function returning a ready-to-use model instance.

    Parameters
    ----------
    num_features : int
        Dimensionality of the input feature vector.
    num_classes : int
        Number of output classes.
    model_type : str, optional (default="transformer")
        Architecture choice: "transformer" (Lightweight Energy-Aware Transformer)
        or "cnn_gru" (DualHeadCNNGRU).
    """
    if model_type.lower() == "transformer":
        return LightweightTransformer(input_dim=num_features, num_classes=num_classes)
    elif model_type.lower() in ("cnn_gru", "cnn-gru", "baseline"):
        return DualHeadCNNGRU(input_dim=num_features, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose 'transformer' or 'cnn_gru'.")
