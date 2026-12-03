"""Vision Transformer Encoder for 128x128 single-character Kuzushiji images."""

from __future__ import annotations

import torch
import torch.nn as nn


class ViTEncoder(nn.Module):
    """Patch-based ViT encoder producing spatial token memory for cross-attention.

    Default configuration: 128x128 input with 8x8 patches -> 256 visual tokens.
    """

    def __init__(
        self,
        image_size: int = 128,
        patch_size: int = 8,
        in_channels: int = 1,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.d_model = d_model

        self.patch_embed = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode (B, C, 128, 128) images into (B, N_patches, d_model) features."""
        x = self.patch_embed(images)  # (B, d_model, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N_patches, d_model)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        return self.norm(x)
