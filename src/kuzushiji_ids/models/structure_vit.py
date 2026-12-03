"""Stage 1: Non-Autoregressive Structure Estimation ViT (depth <= 3, 40 slots)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ids_tree import MAX_DEPTH, MAX_SLOTS, repair_slot_predictions, slot_depth
from .vit_encoder import ViTEncoder


class StructureViT(nn.Module):
    """Predicts all 40 ternary-tree structure slots in parallel from a 128x128 image."""

    def __init__(
        self,
        num_structure_classes: int = 14,
        max_slots: int = MAX_SLOTS,
        image_size: int = 128,
        patch_size: int = 8,
        in_channels: int = 1,
        d_model: int = 384,
        nhead: int = 6,
        enc_layers: int = 6,
        dec_layers: int = 4,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_slots = max_slots
        self.num_structure_classes = num_structure_classes

        self.encoder = ViTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=enc_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Learned query per ternary-tree slot + explicit depth & child-order embeddings.
        self.slot_queries = nn.Parameter(torch.zeros(1, max_slots, d_model))
        nn.init.trunc_normal_(self.slot_queries, std=0.02)

        self.depth_embed = nn.Embedding(MAX_DEPTH + 1, d_model)
        self.child_order_embed = nn.Embedding(4, d_model)  # 0: root, 1..3: child 0..2

        depths = [slot_depth(i) for i in range(max_slots)]
        orders = [0 if i == 0 else ((i - 1) % 3) + 1 for i in range(max_slots)]
        self.register_buffer("slot_depths", torch.tensor(depths, dtype=torch.long))
        self.register_buffer("slot_orders", torch.tensor(orders, dtype=torch.long))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_structure_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return slot logits of shape (B, max_slots, num_structure_classes)."""
        memory = self.encoder(images)
        bsz = images.size(0)

        tree_pos = self.depth_embed(self.slot_depths) + self.child_order_embed(
            self.slot_orders
        )
        queries = (self.slot_queries + tree_pos.unsqueeze(0)).expand(bsz, -1, -1)

        decoded = self.decoder(tgt=queries, memory=memory)
        return self.head(self.norm(decoded))

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        empty_class_id: int,
        empty_weight: float = 0.25,
    ) -> torch.Tensor:
        """Weighted cross-entropy across all 40 slots to mitigate <EMPTY> dominance."""
        weight = torch.ones(
            self.num_structure_classes, device=logits.device, dtype=logits.dtype
        )
        weight[empty_class_id] = empty_weight
        return F.cross_entropy(
            logits.reshape(-1, self.num_structure_classes),
            targets.reshape(-1),
            weight=weight,
        )

    @torch.no_grad()
    def predict_valid_slots(
        self,
        images: torch.Tensor,
        id_to_token: Sequence[str],
        max_depth: int = MAX_DEPTH,
    ) -> List[List[str]]:
        """Predict guaranteed-valid 40-slot structure trees for a batch of images."""
        logits = self.forward(images).cpu().tolist()
        return [
            repair_slot_predictions(sample_logits, id_to_token, max_depth=max_depth)
            for sample_logits in logits
        ]
