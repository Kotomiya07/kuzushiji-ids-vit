"""PyTorch Dataset and collate utilities for 128x128 Kuzushiji IDS training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

_BINARY_IDCS = tuple(c for c in IDCS if IDC_ARITY[c] == 2)


def preprocess_pil_image_128(
    img: Image.Image, size: int = 128, in_channels: int = 1
) -> torch.Tensor:
    """Pad a PIL image to square preserving aspect ratio, resize to 128x128, and normalize."""
    mode = "L" if in_channels == 1 else "RGB"
    converted = img if img.mode == mode else img.convert(mode)
    w, h = converted.size
    side = max(w, h)
    fill = 255 if mode == "L" else (255, 255, 255)
    padded = ImageOps.pad(converted, (side, side), color=fill, centering=(0.5, 0.5))
    resized = padded.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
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
    """Shared IDS encoding with per-IDS precomputation cache to avoid repeated tree parsing."""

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

        # Precompute parsed slots, skeletons, and encoded token IDs once per unique IDS string
        self._ids_cache: Dict[str, Dict[str, Any]] = {}
        for sample in self.samples:
            raw_ids = sample["ids"]
            if raw_ids in self._ids_cache:
                continue
            node = truncate_tree(parse_ids(raw_ids), max_depth=self.max_depth)
            slots = encode_skeleton_to_slots(node, max_depth=self.max_depth)
            slot_targets = torch.tensor(
                self.structure_vocab.encode(slots, unk_token=None), dtype=torch.long
            )
            skeleton, radicals, blank_slot_ids = extract_skeleton_and_radicals(
                node, max_depth=self.max_depth
            )
            prefix_ids = torch.tensor(
                self.stage2_vocab.encode([BOS_TOKEN, *skeleton, SEP_TOKEN]),
                dtype=torch.long,
            )
            target_ids = torch.tensor(
                self.stage2_vocab.encode([*radicals, EOS_TOKEN]), dtype=torch.long
            )
            self._ids_cache[raw_ids] = {
                "norm_ids": node.to_ids(),
                "slot_targets": slot_targets,
                "skeleton": skeleton,
                "blank_slot_ids": blank_slot_ids,
                "blank_slot_tensor": torch.tensor(blank_slot_ids, dtype=torch.long),
                "prefix_ids": prefix_ids,
                "target_ids": target_ids,
            }

    def __len__(self) -> int:
        return len(self.samples)

    def _maybe_perturb_skeleton(
        self, skeleton_tokens: List[str], blank_slot_ids: List[int], sample: Dict[str, Any]
    ) -> Tuple[List[str], List[int], bool]:
        if self.structure_noise_prob <= 0.0 or random.random() >= self.structure_noise_prob:
            return skeleton_tokens, blank_slot_ids, False
        if "pred_slots" in sample:
            pred_skel, pred_blanks = decode_slots_to_skeleton(
                sample["pred_slots"], max_depth=self.max_depth
            )
            if len(pred_blanks) == len(blank_slot_ids):
                return pred_skel, pred_blanks, True
        perturbed = list(skeleton_tokens)
        binary_positions = [i for i, t in enumerate(perturbed) if IDC_ARITY.get(t) == 2]
        if binary_positions:
            pos = random.choice(binary_positions)
            choices = [c for c in _BINARY_IDCS if c != perturbed[pos]]
            perturbed[pos] = random.choice(choices)
            return perturbed, blank_slot_ids, True
        return skeleton_tokens, blank_slot_ids, False

    def _encode_sample(self, image: torch.Tensor, sample: Dict[str, Any]) -> Dict[str, Any]:
        cached = self._ids_cache[sample["ids"]]
        skel, b_slots, perturbed = self._maybe_perturb_skeleton(
            cached["skeleton"], cached["blank_slot_ids"], sample
        )
        if perturbed:
            prefix_ids = torch.tensor(
                self.stage2_vocab.encode([BOS_TOKEN, *skel, SEP_TOKEN]), dtype=torch.long
            )
            blank_slot_tensor = torch.tensor(b_slots, dtype=torch.long)
        else:
            prefix_ids = cached["prefix_ids"]
            blank_slot_tensor = cached["blank_slot_tensor"]

        return {
            "image": image,
            "char": sample["char"],
            "ids": cached["norm_ids"],
            "tier": sample.get("tier", "unknown"),
            "slot_targets": cached["slot_targets"],
            "prefix_ids": prefix_ids,
            "target_ids": cached["target_ids"],
            "blank_slot_ids": blank_slot_tensor,
        }


class KuzushijiIDSDataset(_BaseKuzushijiIDSDataset):
    """Disk-image manifest dataset for Stage 1 and Stage 2 training."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = load_image_128(
            sample["image_path"], size=self.image_size, in_channels=self.in_channels
        )
        return self._encode_sample(image, sample)


class HFKuzushijiIDSDataset(_BaseKuzushijiIDSDataset):
    """Hugging Face Arrow-backed dataset reading directly from `hf_index` without PNG extraction."""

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
    max_total = max(len(b["prefix_ids"]) + len(b["target_ids"]) - 1 for b in batch)
    decoder_input = torch.full((bsz, max_total), pad_id, dtype=torch.long)
    decoder_labels = torch.full((bsz, max_total), -100, dtype=torch.long)
    step_slot_ids = torch.full((bsz, max_total), -1, dtype=torch.long)
    prefix_lengths = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        p = item["prefix_ids"]
        t = item["target_ids"]
        b_slots = item["blank_slot_ids"]
        plen = len(p)
        tlen = len(t)
        prefix_lengths[i] = plen

        seq_len = plen + tlen - 1
        decoder_input[i, :plen] = p
        if tlen > 1:
            decoder_input[i, plen:seq_len] = t[:-1]
        decoder_labels[i, plen - 1 : plen - 1 + tlen] = t
        step_slot_ids[i, plen - 1 : plen - 1 + len(b_slots)] = b_slots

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
