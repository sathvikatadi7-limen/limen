import torch
import torch.nn as nn

class TinyTransformer(nn.Module):
    """A lightweight energy‑aware Transformer for tabular IoT data.
    Input shape: (batch, seq_len=1, feature_dim)
    The sequence dimension is kept for compatibility with existing CNN‑GRU code.
    """
    def __init__(self, feature_dim: int, num_classes: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        # project input features to model dimension
        self.input_proj = nn.Linear(feature_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)
        # small init for energy awareness
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def forward(self, x):
        # x expected as (batch, 1, feature_dim)
        # remove the singleton seq dimension for projection
        x = x.squeeze(1)  # (batch, feature_dim)
        x = self.input_proj(x).unsqueeze(1)  # (batch, 1, d_model)
        x = self.transformer(x)  # (batch, 1, d_model)
        x = x.squeeze(1)  # (batch, d_model)
        x = self.dropout(x)
        return self.classifier(x)

def create_transformer(feature_dim: int, num_classes: int) -> TinyTransformer:
    """Factory returning a TinyTransformer.
    The model is deliberately small (≈ 2 layers, 64 hidden) to keep energy consumption low.
    """
    return TinyTransformer(feature_dim=feature_dim, num_classes=num_classes)
