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


def preprocess_pil_image_128(
    img: Image.Image, size: int = 128, in_channels: int = 1
) -> torch.Tensor:
    """Pad a PIL image to square preserving aspect ratio, resize to 128x128, and normalize."""
    mode = "L" if in_channels == 1 else "RGB"
    converted = img.convert(mode)
    w, h = converted.size
    side = max(w, h)
    fill = 255 if mode == "L" else (255, 255, 255)
    padded = ImageOps.pad(converted, (side, side), color=fill, centering=(0.5, 0.5))
    resized = padded.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if in_channels == 1:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def load_image_128(path: str | Path, size: int = 128, in_channels: int = 1) -> torch.Tensor:
    """Load an image from disk and preprocess to (C, 128, 128)."""
    with Image.open(path) as img:
        return preprocess_pil_image_128(img, size=size, in_channels=in_channels)


class _BaseKuzushijiIDSDataset(Dataset):
    """Shared IDS encoding and skeleton perturbation logic for manifest-backed datasets."""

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

    def _encode_sample(self, image: torch.Tensor, sample: Dict[str, Any]) -> Dict[str, Any]:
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
            "tier": sample.get("tier", "unknown"),
            "slot_targets": slot_targets,
            "prefix_ids": torch.tensor(prefix_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "blank_slot_ids": torch.tensor(blank_slot_ids, dtype=torch.long),
        }


class KuzushijiIDSDataset(_BaseKuzushijiIDSDataset):
    """Disk-image manifest dataset for Stage 1 and Stage 2 training.

    Each JSONL line must have:
        {"image_path": "...", "char": "明", "ids": "⿰日月"}
    Optional field for Stage 2 noise mixing:
        "pred_slots": [list of slot tokens from Stage 1]
    """

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = load_image_128(
            sample["image_path"], size=self.image_size, in_channels=self.in_channels
        )
        return self._encode_sample(image, sample)


class HFKuzushijiIDSDataset(_BaseKuzushijiIDSDataset):
    """Hugging Face Arrow-backed dataset reading directly from `hf_index` without PNG extraction.

    Each JSONL line produced by `scripts/prepare_hf_splits.py` has:
        {"hf_index": 12345, "char": "明", "ids": "⿰日月", "tier": "head", "book_id": "..."}
    """

    def __init__(
        self,
        hf_dataset: Any,
        manifest_path: str | Path,
        structure_vocab: Vocabulary,
        stage2_vocab: Vocabulary,
        image_size: int = 128,
        in_channels: int = 1,
        max_depth: int = MAX_DEPTH,
        structure_noise_prob: float = 0.0,
    ) -> None:
        super().__init__(
            manifest_path=manifest_path,
            structure_vocab=structure_vocab,
            stage2_vocab=stage2_vocab,
            image_size=image_size,
            in_channels=in_channels,
            max_depth=max_depth,
            structure_noise_prob=structure_noise_prob,
        )
        self.hf_dataset = hf_dataset

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        hf_row = self.hf_dataset[int(sample["hf_index"])]
        image = preprocess_pil_image_128(
            hf_row["image"], size=self.image_size, in_channels=self.in_channels
        )
        return self._encode_sample(image, sample)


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

    decoder_input = torch.full((bsz, total_len), pad_id, dtype=torch.long)
    decoder_labels = torch.full((bsz, total_len), -100, dtype=torch.long)
    step_slot_ids = torch.full((bsz, total_len), -1, dtype=torch.long)
    prefix_lengths = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        p = item["prefix_ids"]
        t = item["target_ids"]
        b_slots = item["blank_slot_ids"]
        plen = len(p)
        tlen = len(t)
        prefix_lengths[i] = plen

        seq_in = torch.cat([p, t[:-1]], dim=0)
        decoder_input[i, : len(seq_in)] = seq_in
        decoder_labels[i, plen - 1 : plen - 1 + tlen] = t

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
        "tiers": [b["tier"] for b in batch],
    }
