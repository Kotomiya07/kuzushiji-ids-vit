"""Stage 2: Structure-Conditioned Autoregressive Radical Estimation ViT."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ids_tree import MAX_SLOTS
from .vit_encoder import ViTEncoder


def build_prefix_lm_mask(
    seq_len: int,
    prefix_lengths: torch.Tensor,
    device: torch.device,
    bidirectional_prefix: bool = True,
) -> torch.Tensor:
    """Build per-sample attention mask of shape (B, L, L).

    Returns boolean mask where True indicates masked (disallowed):
    - When bidirectional_prefix=True (default E0): positions j < prefix_len are
      visible to all positions; j >= prefix_len follow causal masking (j <= i).
    - When bidirectional_prefix=False (ablation E3): pure causal masking throughout.
    """
    bsz = prefix_lengths.size(0)
    idx = torch.arange(seq_len, device=device)
    causal = idx.unsqueeze(0) > idx.unsqueeze(1)  # (L, L)
    mask = causal.unsqueeze(0).expand(bsz, -1, -1).clone()
    if bidirectional_prefix:
        is_prefix_key = idx.unsqueeze(0) < prefix_lengths.unsqueeze(1)  # (B, L)
        mask = mask & (~is_prefix_key.unsqueeze(1))
    return mask


class RadicalARViT(nn.Module):
    """Encoder-Decoder ViT that takes an image + BLANK-filled structure skeleton
    and autoregressively predicts each radical token in order.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        max_slots: int = MAX_SLOTS,
        max_seq_len: int = 96,
        image_size: int = 128,
        patch_size: int = 8,
        in_channels: int = 1,
        d_model: int = 384,
        nhead: int = 6,
        enc_layers: int = 6,
        dec_layers: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
        use_prefix_bidirectional: bool = True,
        use_slot_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.nhead = nhead
        self.d_model = d_model
        self.use_prefix_bidirectional = use_prefix_bidirectional
        self.use_slot_pos_embed = use_slot_pos_embed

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

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        # Slot ID embedding (0..max_slots-1, plus index max_slots for non-radical steps)
        self.slot_embed = nn.Embedding(max_slots + 1, d_model)
        self.no_slot_idx = max_slots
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
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        images: torch.Tensor,
        decoder_input: torch.Tensor,
        step_slot_ids: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute token logits of shape (B, L, vocab_size)."""
        memory = self.encoder(images)
        return self.decode_from_memory(
            memory=memory,
            decoder_input=decoder_input,
            step_slot_ids=step_slot_ids,
            prefix_lengths=prefix_lengths,
        )

    def decode_from_memory(
        self,
        memory: torch.Tensor,
        decoder_input: torch.Tensor,
        step_slot_ids: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = decoder_input.shape
        device = decoder_input.device

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        x = self.token_embed(decoder_input) + self.pos_embed(positions)
        if self.use_slot_pos_embed:
            safe_slots = torch.where(
                step_slot_ids >= 0,
                step_slot_ids,
                torch.full_like(step_slot_ids, self.no_slot_idx),
            )
            x = x + self.slot_embed(safe_slots)
        x = self.drop(x)

        prefix_mask = build_prefix_lm_mask(
            seq_len,
            prefix_lengths,
            device=device,
            bidirectional_prefix=self.use_prefix_bidirectional,
        )
        attn_mask = (
            prefix_mask.unsqueeze(1)
            .expand(bsz, self.nhead, seq_len, seq_len)
            .reshape(bsz * self.nhead, seq_len, seq_len)
        )
        key_padding_mask = decoder_input.eq(self.pad_id)

        out = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=attn_mask,
            tgt_key_padding_mask=key_padding_mask,
        )
        return self.lm_head(self.norm(out))

    def compute_loss(
        self, logits: torch.Tensor, decoder_labels: torch.Tensor
    ) -> torch.Tensor:
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            decoder_labels.reshape(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def extract_cross_attention(
        self,
        image: torch.Tensor,
        prefix_ids: Sequence[int],
        blank_slot_ids: Sequence[int],
        radical_ids: Sequence[int],
    ) -> torch.Tensor:
        """Extract last-layer cross-attention heatmaps for each radical step.

        Returns:
            Tensor of shape (num_blanks, grid_size, grid_size) averaged across heads.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        device = image.device
        memory = self.encoder(image)
        plen = len(prefix_ids)
        seq_in = list(prefix_ids) + list(radical_ids[:-1])
        dec_in = torch.tensor([seq_in], dtype=torch.long, device=device)
        slots = [-1] * len(seq_in)
        for j, s_id in enumerate(blank_slot_ids):
            if plen - 1 + j < len(slots):
                slots[plen - 1 + j] = s_id
        slot_tensor = torch.tensor([slots], dtype=torch.long, device=device)
        plen_tensor = torch.tensor([plen], dtype=torch.long, device=device)

        captured: List[torch.Tensor] = []
        last_layer = self.decoder.layers[-1]
        orig_mha = last_layer._mha_block

        def _capture_mha(x, mem, attn_mask, key_padding_mask, is_causal=False):
            out, weights = last_layer.multihead_attn(
                x,
                mem,
                mem,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=True,
            )
            captured.append(weights.detach().cpu())
            return last_layer.dropout2(out)

        last_layer._mha_block = _capture_mha  # type: ignore[method-assign]
        try:
            self.decode_from_memory(memory, dec_in, slot_tensor, plen_tensor)
        finally:
            last_layer._mha_block = orig_mha  # type: ignore[method-assign]

        # weights shape: (1, L, N_patches)
        weights = captured[0][0]
        g = self.encoder.grid_size
        step_maps = []
        for j in range(len(blank_slot_ids)):
            pos = plen - 1 + j
            step_maps.append(weights[pos].reshape(g, g))
        return torch.stack(step_maps, dim=0)

    @torch.no_grad()
    def generate_radicals(
        self,
        image: torch.Tensor,
        prefix_ids: Sequence[int],
        blank_slot_ids: Sequence[int],
        allowed_radical_ids: Optional[Sequence[int]] = None,
        valid_sequences: Optional[Sequence[Sequence[int]]] = None,
        beam_size: int = 4,
    ) -> List[Tuple[List[int], float]]:
        """Autoregressively decode radicals for each <BLANK> slot using beam search."""
        device = image.device
        memory = self.encoder(image)
        num_blanks = len(blank_slot_ids)
        plen = len(prefix_ids)

        trie: Optional[Dict[Tuple[int, ...], set[int]]] = None
        if valid_sequences:
            trie = {}
            for seq in valid_sequences:
                if len(seq) != num_blanks:
                    continue
                for step in range(num_blanks):
                    key = tuple(seq[:step])
                    trie.setdefault(key, set()).add(seq[step])

        beams: List[Tuple[List[int], float]] = [([], 0.0)]

        for step in range(num_blanks):
            candidates: List[Tuple[List[int], float]] = []
            for generated, score in beams:
                seq_in = list(prefix_ids) + generated
                dec_in = torch.tensor([seq_in], dtype=torch.long, device=device)
                slots = [-1] * len(seq_in)
                for j in range(step + 1):
                    slots[plen - 1 + j] = blank_slot_ids[j]
                slot_tensor = torch.tensor([slots], dtype=torch.long, device=device)
                plen_tensor = torch.tensor([plen], dtype=torch.long, device=device)

                logits = self.decode_from_memory(
                    memory=memory,
                    decoder_input=dec_in,
                    step_slot_ids=slot_tensor,
                    prefix_lengths=plen_tensor,
                )
                step_log_probs = F.log_softmax(logits[0, -1], dim=-1)

                permitted: Optional[Sequence[int]] = None
                if trie is not None:
                    allowed_set = trie.get(tuple(generated))
                    if allowed_set:
                        permitted = sorted(allowed_set)
                if permitted is None and allowed_radical_ids is not None:
                    permitted = allowed_radical_ids

                if permitted is not None:
                    mask = torch.full_like(step_log_probs, float("-inf"))
                    mask[list(permitted)] = step_log_probs[list(permitted)]
                    step_log_probs = mask

                k = min(beam_size, int((step_log_probs > float("-inf")).sum().item()))
                if k == 0:
                    continue
                top_vals, top_ids = torch.topk(step_log_probs, k=k)
                for val, tok_id in zip(top_vals.tolist(), top_ids.tolist()):
                    candidates.append((generated + [tok_id], score + val))

            if not candidates:
                break
            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_size]

        return beams
