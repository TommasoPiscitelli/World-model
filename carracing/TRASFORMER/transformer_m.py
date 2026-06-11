from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerMConfig:
    input_size: int = 35       # z_size + action_size
    output_size: int = 32      # z_size
    seq_len: int = 64

    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1


class TransformerM(nn.Module):
    """
    Causal Transformer dynamics model.

    Input:
        x: (B, T, input_size)
           where x_t = [z_t, action_t]

    Output:
        pred: (B, T, output_size)
              prediction of z_{t+1} for every timestep t
    """

    def __init__(self, config: TransformerMConfig):
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(config.input_size, config.d_model)

        self.pos_embedding = nn.Parameter(
            torch.zeros(1, config.seq_len, config.d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.num_layers,
        )

        self.output_head = nn.Linear(config.d_model, config.output_size)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """
        Returns a causal attention mask of shape (T, T).

        mask[i, j] = -inf if position i is not allowed to attend to j.
        In causal self-attention, position i can attend only to j <= i.
        """
        mask = torch.full((T, T), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, input_size)

        returns:
            pred: (B, T, output_size)
        """
        B, T, _ = x.shape

        if T > self.config.seq_len:
            raise ValueError(
                f"Input sequence length T={T} exceeds configured seq_len={self.config.seq_len}"
            )

        h = self.input_proj(x)                         # (B, T, d_model)
        h = h + self.pos_embedding[:, :T, :]           # (B, T, d_model)

        causal_mask = self._causal_mask(T, x.device)   # (T, T)

        h = self.transformer(h, mask=causal_mask)      # (B, T, d_model)

        pred = self.output_head(h)                     # (B, T, output_size)

        return pred,h


def transformer_m_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    MSE loss for deterministic latent prediction.

    pred:   (B, T, z_size)
    target: (B, T, z_size)
    """
    return F.mse_loss(pred, target)