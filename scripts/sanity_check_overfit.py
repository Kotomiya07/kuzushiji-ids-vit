"""Sanity Check 2: Single-batch overfit verification for Stage 1 and Stage 2.

Verifies that both StructureViT and RadicalARViT can memorize a small batch (16 samples)
to >= 0.99 accuracy before launching full-scale GPU training.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from kuzushiji_ids.dataset import (
    HFKuzushijiIDSDataset,
    KuzushijiIDSDataset,
    collate_kuzushiji_batch,
)
from kuzushiji_ids.ids_tree import EMPTY_TOKEN
from kuzushiji_ids.models import RadicalARViT, StructureViT
from kuzushiji_ids.vocab import PAD_TOKEN, Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description="1-Batch Overfit Sanity Check (Stage 1 & Stage 2)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_dir = Path(cfg["paths"]["vocab_dir"])
    struct_vocab = Vocabulary.load(vocab_dir / "structure_vocab.json")
    stage2_vocab = Vocabulary.load(vocab_dir / "stage2_vocab.json")
    pad_id = stage2_vocab.token_to_id[PAD_TOKEN]
    empty_id = struct_vocab.token_to_id[EMPTY_TOKEN]

    hf_repo = cfg.get("dataset", {}).get("hf_repo")
    common = dict(
        structure_vocab=struct_vocab,
        stage2_vocab=stage2_vocab,
        image_size=cfg["image"]["size"],
        in_channels=cfg["image"]["in_channels"],
        max_depth=cfg["ids"]["max_depth"],
        structure_noise_prob=0.0,
    )
    if hf_repo:
        from datasets import load_dataset  # type: ignore

        hf_ds = load_dataset(hf_repo, split=cfg["dataset"].get("hf_split", "train"))
        full_ds = HFKuzushijiIDSDataset(
            hf_dataset=hf_ds, manifest_path=cfg["paths"]["train_manifest"], **common
        )
    else:
        full_ds = KuzushijiIDSDataset(manifest_path=cfg["paths"]["train_manifest"], **common)

    tiny_ds = Subset(full_ds, list(range(min(args.batch_size, len(full_ds)))))
    loader = DataLoader(
        tiny_ds,
        batch_size=len(tiny_ds),
        shuffle=False,
        collate_fn=partial(collate_kuzushiji_batch, pad_id=pad_id),
    )
    batch = next(iter(loader))

    # --- Stage 1 Overfit Test ---
    stage1 = StructureViT(
        num_structure_classes=len(struct_vocab),
        max_slots=cfg["ids"]["max_slots"],
        image_size=cfg["image"]["size"],
        patch_size=cfg["image"]["patch_size"],
        in_channels=cfg["image"]["in_channels"],
        d_model=cfg["stage1"]["d_model"],
        nhead=cfg["stage1"]["nhead"],
        enc_layers=cfg["stage1"]["enc_layers"],
        dec_layers=cfg["stage1"]["dec_layers"],
        dim_feedforward=cfg["stage1"]["dim_feedforward"],
        dropout=0.0,
    ).to(device)
    opt1 = torch.optim.AdamW(stage1.parameters(), lr=args.lr)

    images = batch["images"].to(device)
    slot_targets = batch["slot_targets"].to(device)
    stage1.train()
    s1_em = 0.0
    for step in range(1, args.steps + 1):
        opt1.zero_grad()
        logits = stage1(images)
        loss = stage1.compute_loss(logits, slot_targets, empty_id, cfg["stage1"]["empty_loss_weight"])
        loss.backward()
        opt1.step()
        if step % 30 == 0 or step == args.steps:
            s1_em = (logits.argmax(dim=-1) == slot_targets).all(dim=1).float().mean().item()
            print(f"[Stage 1 Step {step:03d}] loss={loss.item():.4f} struct_EM={s1_em:.4f}")

    # --- Stage 2 Overfit Test ---
    stage2 = RadicalARViT(
        vocab_size=len(stage2_vocab),
        pad_id=pad_id,
        max_slots=cfg["ids"]["max_slots"],
        image_size=cfg["image"]["size"],
        patch_size=cfg["image"]["patch_size"],
        in_channels=cfg["image"]["in_channels"],
        d_model=cfg["stage2"]["d_model"],
        nhead=cfg["stage2"]["nhead"],
        enc_layers=cfg["stage2"]["enc_layers"],
        dec_layers=cfg["stage2"]["dec_layers"],
        dim_feedforward=cfg["stage2"]["dim_feedforward"],
        dropout=0.0,
    ).to(device)
    opt2 = torch.optim.AdamW(stage2.parameters(), lr=args.lr)

    dec_in = batch["decoder_input"].to(device)
    labels = batch["decoder_labels"].to(device)
    slots = batch["step_slot_ids"].to(device)
    plens = batch["prefix_lengths"].to(device)
    valid_mask = labels != -100

    stage2.train()
    s2_acc = 0.0
    for step in range(1, args.steps + 1):
        opt2.zero_grad()
        logits = stage2(images, dec_in, slots, plens)
        loss = stage2.compute_loss(logits, labels)
        loss.backward()
        opt2.step()
        if step % 30 == 0 or step == args.steps:
            preds = logits.argmax(dim=-1)
            s2_acc = ((preds == labels) & valid_mask).sum().item() / max(valid_mask.sum().item(), 1)
            print(f"[Stage 2 Step {step:03d}] loss={loss.item():.4f} radical_tok_acc={s2_acc:.4f}")

    ok = s1_em >= 0.99 and s2_acc >= 0.99
    print(f"\nSanity Check 2 Result: {'PASS' if ok else 'FAIL'} (s1_em={s1_em:.4f}, s2_acc={s2_acc:.4f})")


if __name__ == "__main__":
    main()
