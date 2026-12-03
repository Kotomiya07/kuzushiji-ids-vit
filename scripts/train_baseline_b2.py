"""Train and evaluate Baseline B2: 1-Stage Autoregressive IDS-ViT (AMP + TF32 optimized)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from kuzushiji_ids.dataset import load_image_128, preprocess_pil_image_128
from kuzushiji_ids.ids_tree import IDSMatcher, tokenize_ids
from kuzushiji_ids.models import OneStageARViT
from kuzushiji_ids.train_utils import (
    amp_autocast,
    configure_torch_performance,
    make_dataloader_kwargs,
    make_grad_scaler,
    select_amp_dtype,
)
from kuzushiji_ids.vocab import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, Vocabulary


class OneStageIDSDataset(Dataset):
    """Dataset yielding (image, pre-encoded full_ids_tokens) for Baseline B2."""

    def __init__(
        self,
        manifest_path: str | Path,
        vocab: Vocabulary,
        image_size: int = 128,
        in_channels: int = 1,
        hf_dataset: Optional[Any] = None,
    ) -> None:
        self.samples: List[Dict[str, Any]] = [
            json.loads(line)
            for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.vocab = vocab
        self.image_size = image_size
        self.in_channels = in_channels
        self.hf_dataset = hf_dataset

        self._ids_tensor_cache: Dict[str, torch.Tensor] = {}
        for s in self.samples:
            raw_ids = s["ids"]
            if raw_ids not in self._ids_tensor_cache:
                tokens = [BOS_TOKEN, *tokenize_ids(raw_ids), EOS_TOKEN]
                self._ids_tensor_cache[raw_ids] = torch.tensor(
                    self.vocab.encode(tokens), dtype=torch.long
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        if self.hf_dataset is not None and "hf_index" in s:
            img = preprocess_pil_image_128(
                self.hf_dataset[int(s["hf_index"])]["image"],
                size=self.image_size,
                in_channels=self.in_channels,
            )
        else:
            img = load_image_128(
                s["image_path"], size=self.image_size, in_channels=self.in_channels
            )
        return {
            "image": img,
            "full_ids": self._ids_tensor_cache[s["ids"]],
            "char": s["char"],
            "ids": s["ids"],
            "tier": s.get("tier", "unknown"),
        }


def collate_b2(batch: Sequence[Dict[str, Any]], pad_id: int) -> Dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    max_len = max(len(b["full_ids"]) for b in batch)
    padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        seq = b["full_ids"]
        padded[i, : len(seq)] = seq
    return {
        "images": images,
        "full_ids": padded,
        "chars": [b["char"] for b in batch],
        "ids": [b["ids"] for b in batch],
        "tiers": [b["tier"] for b in batch],
    }


@torch.inference_mode()
def evaluate_b2_loss(
    model: OneStageARViT,
    raw_model: OneStageARViT,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        full_ids = batch["full_ids"].to(device, non_blocking=True)
        with amp_autocast(device, amp_dtype):
            logits = model(images, full_ids[:, :-1])
            targets = full_ids[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=raw_model.pad_id,
                label_smoothing=0.05,
            )
        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
    return total_loss / max(total_samples, 1)


@torch.inference_mode()
def evaluate_b2_e2e(
    model: OneStageARViT,
    dataset: OneStageIDSDataset,
    vocab: Vocabulary,
    matcher: IDSMatcher,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Dict[str, Any]:
    model.eval()
    top1 = 0
    top5 = 0
    ids_em = 0
    tier_stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "ids_em": 0})

    for i in tqdm(range(len(dataset)), desc="Eval B2"):
        item = dataset[i]
        img = item["image"].unsqueeze(0).to(device, non_blocking=True)
        with amp_autocast(device, amp_dtype):
            gen_ids = model.generate(img)
        pred_ids = "".join(vocab.decode(gen_ids, skip_special=True))
        cands = [c for c, _ in matcher.match(pred_ids, top_k=5)]

        is_top1 = bool(cands and cands[0] == item["char"])
        is_top5 = item["char"] in cands
        is_em = pred_ids == item["ids"]
        top1 += int(is_top1)
        top5 += int(is_top5)
        ids_em += int(is_em)

        t = item["tier"]
        tier_stats[t]["n"] += 1
        tier_stats[t]["top1"] += int(is_top1)
        tier_stats[t]["top5"] += int(is_top5)
        tier_stats[t]["ids_em"] += int(is_em)

    n = max(len(dataset), 1)
    return {
        "num_samples": len(dataset),
        "top1_acc": top1 / n,
        "top5_acc": top5 / n,
        "ids_exact_match": ids_em / n,
        "by_tier": {
            t: {
                "num_samples": st["n"],
                "top1_acc": st["top1"] / max(st["n"], 1),
                "top5_acc": st["top5"] / max(st["n"], 1),
                "ids_exact_match": st["ids_em"] / max(st["n"], 1),
            }
            for t, st in sorted(tier_stats.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline B2 (OneStageARViT)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--split", choices=["seen", "zeroshot"], default="seen")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_performance(device)
    amp_dtype = select_amp_dtype(device, args.amp)
    scaler = make_grad_scaler(device, amp_dtype)

    vocab_dir = Path(cfg["paths"]["vocab_dir"])
    vocab = Vocabulary.load(vocab_dir / "stage2_vocab.json")
    char_to_ids = json.loads((vocab_dir / "char_to_ids.json").read_text(encoding="utf-8"))
    pad_id = vocab.token_to_id[PAD_TOKEN]
    bos_id = vocab.token_to_id[BOS_TOKEN]
    eos_id = vocab.token_to_id[EOS_TOKEN]

    hf_ds = None
    hf_repo = cfg.get("dataset", {}).get("hf_repo")
    if hf_repo:
        from datasets import load_dataset  # type: ignore

        hf_ds = load_dataset(hf_repo, split=cfg["dataset"].get("hf_split", "train"))

    common = dict(
        vocab=vocab,
        image_size=cfg["image"]["size"],
        in_channels=cfg["image"]["in_channels"],
        hf_dataset=hf_ds,
    )
    train_ds = OneStageIDSDataset(cfg["paths"]["train_manifest"], **common)
    val_ds = OneStageIDSDataset(cfg["paths"]["val_manifest"], **common)

    collate_fn = partial(collate_b2, pad_id=pad_id)
    bs = cfg["stage2"]["batch_size"]
    dl_kwargs = make_dataloader_kwargs(device, num_workers=args.num_workers)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn, **dl_kwargs
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn, **dl_kwargs
    )

    raw_model = OneStageARViT(
        vocab_size=len(vocab),
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        image_size=cfg["image"]["size"],
        patch_size=cfg["image"]["patch_size"],
        in_channels=cfg["image"]["in_channels"],
        d_model=cfg["stage2"]["d_model"],
        nhead=cfg["stage2"]["nhead"],
        num_encoder_layers=cfg["stage2"]["enc_layers"],
        num_decoder_layers=cfg["stage2"]["dec_layers"],
        dim_feedforward=cfg["stage2"]["dim_feedforward"],
        dropout=cfg["stage2"]["dropout"],
    ).to(device)
    model = torch.compile(raw_model) if args.compile else raw_model

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "baseline_b2_best.pt"

    if not args.eval_only:
        epochs = args.epochs or cfg["stage2"]["epochs"]
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=cfg["stage2"]["lr"],
            weight_decay=cfg["stage2"]["weight_decay"],
            fused=device.type == "cuda",
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        best_val_loss = float("inf")

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in tqdm(train_loader, desc=f"B2 Epoch {epoch}"):
                images = batch["images"].to(device, non_blocking=True)
                full_ids = batch["full_ids"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, amp_dtype):
                    logits = model(images, full_ids[:, :-1])
                    targets = full_ids[:, 1:]
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        ignore_index=pad_id,
                        label_smoothing=0.05,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item()
            scheduler.step()

            val_loss = evaluate_b2_loss(model, raw_model, val_loader, device, amp_dtype)
            print(
                f"[B2 Epoch {epoch:03d}] train_loss={running_loss/max(len(train_loader),1):.4f} "
                f"val_loss={val_loss:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(raw_model.state_dict(), ckpt_path)

    raw_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    manifest_key = "test_seen_manifest" if args.split == "seen" else "test_zeroshot_manifest"
    test_ds = OneStageIDSDataset(cfg["paths"][manifest_key], **common)
    metrics = evaluate_b2_e2e(
        raw_model, test_ds, vocab, IDSMatcher(char_to_ids, max_depth=cfg["ids"]["max_depth"]), device, amp_dtype
    )
    print(f"=== Baseline B2 Test ({args.split}) ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
