"""Baseline models for comparative evaluation (B1: Direct ViT, B2: 1-Stage AR IDS-ViT)."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit_encoder import ViTEncoder


class DirectViTClassifier(nn.Module):
    """Baseline B1: Direct character-class classification ViT (128x128 -> Linear head).

    Evaluates Seen-Class (Head / Medium / Tail) upper/lower bounds. Cannot recognize
    unseen Zero-Shot character classes.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 128,
        patch_size: int = 8,
        in_channels: int = 1,
        d_model: int = 384,
        nhead: int = 6,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = ViTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return class logits of shape (B, num_classes)."""
        memory = self.encoder(images)  # (B, N_patches, d_model)
        pooled = memory.mean(dim=1)  # Global average pooling over spatial patches
        return self.head(pooled)

    def compute_loss(
        self,
        images: torch.Tensor,
        target_classes: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> torch.Tensor:
        logits = self.forward(images)
        return F.cross_entropy(logits, target_classes, label_smoothing=label_smoothing)


class OneStageARViT(nn.Module):
    """Baseline B2: Single-stage Encoder-Decoder ViT generating full IDS autoregressively.

    Directly predicts both IDC structure characters and radicals in one causal decoder,
    serving as the primary baseline for RQ1 (2-stage NAR+AR separation vs 1-stage AR).
    """

    def __init__(
        self,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        image_size: int = 128,
        patch_size: int = 8,
        in_channels: int = 1,
        d_model: int = 384,
        nhead: int = 6,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 1536,
        max_seq_len: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

        self.encoder = ViTEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forcing forward pass returning logits (B, L, vocab_size)."""
        memory = self.encoder(images)
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        tgt = self.drop(self.token_embed(input_ids) + self.pos_embed(pos))
        causal_mask = self._causal_mask(seq_len, input_ids.device)
        pad_mask = input_ids == self.pad_id
        out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.lm_head(self.norm(out))

    def compute_loss(
        self,
        images: torch.Tensor,
        full_ids: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> torch.Tensor:
        """Compute causal LM cross-entropy on `[BOS, ids_tok_1, ..., ids_tok_T, EOS]`."""
        logits = self.forward(images, full_ids[:, :-1])
        targets = full_ids[:, 1:]
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.pad_id,
            label_smoothing=label_smoothing,
        )

    @torch.no_grad()
    def generate(
        self,
        image: torch.Tensor,
        max_new_tokens: Optional[int] = None,
    ) -> List[int]:
        """Greedy autoregressive decoding for a single image (1, C, H, W)."""
        limit = max_new_tokens or (self.max_seq_len - 1)
        memory = self.encoder(image)
        generated = [self.bos_id]
        for _ in range(limit):
            inp = torch.tensor([generated], dtype=torch.long, device=image.device)
            pos = torch.arange(len(generated), device=image.device).unsqueeze(0)
            tgt = self.token_embed(inp) + self.pos_embed(pos)
            causal_mask = self._causal_mask(len(generated), image.device)
            out = self.decoder(tgt=tgt, memory=memory, tgt_mask=causal_mask)
            next_id = int(self.lm_head(self.norm(out[:, -1, :])).argmax(dim=-1).item())
            if next_id == self.eos_id:
                break
            generated.append(next_id)
        return generated[1:]
