"""PyTorch Dataset and collate utilities for 128x128 Kuzushiji IDS training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .ids_tree import (
    IDC_ARITY,
    IDCS,
    MAX_DEPTH,
    decode_slots_to_skeleton,
    encode_skeleton_to_slots,
    extract_skeleton_and_radicals,
    parse_ids,
    truncate_tree,
)
from .vocab import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SEP_TOKEN, Vocabulary


def load_image_128(path: str | Path, size: int = 128, in_channels: int = 1) -> torch.Tensor:
    """Load an image, pad to square preserving aspect ratio, and resize to 128x128."""
    mode = "L" if in_channels == 1 else "RGB"
    img = Image.open(path).convert(mode)
    w, h = img.size
    side = max(w, h)
    fill = 255 if mode == "L" else (255, 255, 255)
    padded = ImageOps.pad(img, (side, side), color=fill, centering=(0.5, 0.5))
    resized = padded.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if in_channels == 1:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


class KuzushijiIDSDataset(Dataset):
    """Manifest-backed dataset for Stage 1 and Stage 2 training.

    Each JSONL line must have:
        {"image_path": "...", "char": "明", "ids": "⿰日月"}
    Optional field for Stage 2 noise mixing:
        "pred_slots": [list of 40 slot tokens from Stage 1]
    """

    def __init__(
        self,
        manifest_path: str | Path,
        structure_vocab: Vocabulary,
        stage2_vocab: Vocabulary,
        image_size: int = 128,
        in_channels: int = 1,
        max_depth: int = MAX_DEPTH,
        structure_noise_prob: float = 0.0,
    ) -> None:
        self.samples: List[Dict[str, Any]] = [
            json.loads(line)
            for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.structure_vocab = structure_vocab
        self.stage2_vocab = stage2_vocab
        self.image_size = image_size
        self.in_channels = in_channels
        self.max_depth = max_depth
        self.structure_noise_prob = structure_noise_prob

    def __len__(self) -> int:
        return len(self.samples)

    def _maybe_perturb_skeleton(
        self, skeleton_tokens: List[str], blank_slot_ids: List[int], sample: Dict[str, Any]
    ) -> tuple[List[str], List[int]]:
        if self.structure_noise_prob <= 0.0 or random.random() >= self.structure_noise_prob:
            return skeleton_tokens, blank_slot_ids
        if "pred_slots" in sample:
            pred_skel, pred_blanks = decode_slots_to_skeleton(
                sample["pred_slots"], max_depth=self.max_depth
            )
            if len(pred_blanks) == len(blank_slot_ids):
                return pred_skel, pred_blanks
        # Fallback: swap a random binary IDC with another binary IDC to keep blank count intact.
        perturbed = list(skeleton_tokens)
        binary_positions = [i for i, t in enumerate(perturbed) if IDC_ARITY.get(t) == 2]
        if binary_positions:
            pos = random.choice(binary_positions)
            choices = [c for c in IDCS if IDC_ARITY[c] == 2 and c != perturbed[pos]]
            perturbed[pos] = random.choice(choices)
        return perturbed, blank_slot_ids

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = load_image_128(
            sample["image_path"], size=self.image_size, in_channels=self.in_channels
        )
        node = truncate_tree(parse_ids(sample["ids"]), max_depth=self.max_depth)
        slots = encode_skeleton_to_slots(node, max_depth=self.max_depth)
        slot_targets = torch.tensor(
            self.structure_vocab.encode(slots, unk_token=None), dtype=torch.long
        )

        skeleton, radicals, blank_slot_ids = extract_skeleton_and_radicals(
            node, max_depth=self.max_depth
        )
        skeleton, blank_slot_ids = self._maybe_perturb_skeleton(
            skeleton, blank_slot_ids, sample
        )

        prefix_tokens = [BOS_TOKEN, *skeleton, SEP_TOKEN]
        target_tokens = [*radicals, EOS_TOKEN]

        prefix_ids = self.stage2_vocab.encode(prefix_tokens)
        target_ids = self.stage2_vocab.encode(target_tokens)

        return {
            "image": image,
            "char": sample["char"],
            "ids": node.to_ids(),
            "slot_targets": slot_targets,
            "prefix_ids": torch.tensor(prefix_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "blank_slot_ids": torch.tensor(blank_slot_ids, dtype=torch.long),
        }


def collate_kuzushiji_batch(
    batch: Sequence[Dict[str, Any]], pad_id: int
) -> Dict[str, Any]:
    """Collate variable-length Stage 2 sequences into padded tensors."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    slot_targets = torch.stack([b["slot_targets"] for b in batch], dim=0)

    bsz = len(batch)
    max_prefix = max(len(b["prefix_ids"]) for b in batch)
    max_target = max(len(b["target_ids"]) for b in batch)
    total_len = max_prefix + max_target

    # Build unified Prefix-LM input & label tensors:
    # decoder_input: [prefix (padded on right of prefix? No, align prefix+target per sample)]
    # For clean Prefix-LM masking, keep prefix_len per sample and pad on the right.
    decoder_input = torch.full((bsz, total_len), pad_id, dtype=torch.long)
    decoder_labels = torch.full((bsz, total_len), -100, dtype=torch.long)
    # Slot ID for each AR generation step (0..39); -1 means non-radical position.
    step_slot_ids = torch.full((bsz, total_len), -1, dtype=torch.long)
    prefix_lengths = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        p = item["prefix_ids"]
        t = item["target_ids"]
        b_slots = item["blank_slot_ids"]
        plen = len(p)
        tlen = len(t)
        prefix_lengths[i] = plen

        # Input sequence at positions 0..plen+tlen-2 predicts next token at 1..plen+tlen-1.
        # Specifically:
        #   pos 0..plen-1: [BOS, skel..., SEP]  (bidirectional prefix)
        #   pos plen..plen+tlen-2: [r_1, ..., r_k] (causal AR inputs)
        # Labels:
        #   pos plen-1 predicts r_1, ..., pos plen+tlen-2 predicts EOS.
        seq_in = torch.cat([p, t[:-1]], dim=0)
        decoder_input[i, : len(seq_in)] = seq_in
        decoder_labels[i, plen - 1 : plen - 1 + tlen] = t

        # Align step_slot_ids with positions that predict each radical r_j:
        # position (plen - 1 + j) predicts r_{j+1}, which corresponds to b_slots[j].
        for j, slot_idx in enumerate(b_slots.tolist()):
            step_slot_ids[i, plen - 1 + j] = slot_idx

    return {
        "images": images,
        "slot_targets": slot_targets,
        "decoder_input": decoder_input,
        "decoder_labels": decoder_labels,
        "step_slot_ids": step_slot_ids,
        "prefix_lengths": prefix_lengths,
        "chars": [b["char"] for b in batch],
        "ids": [b["ids"] for b in batch],
    }
