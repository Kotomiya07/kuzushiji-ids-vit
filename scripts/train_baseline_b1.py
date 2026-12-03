"""Train and evaluate Baseline B1: Direct ViT Character Classifier (AMP + TF32 optimized)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from kuzushiji_ids.dataset import load_image_128, preprocess_pil_image_128
from kuzushiji_ids.models import DirectViTClassifier
from kuzushiji_ids.train_utils import (
    amp_autocast,
    configure_torch_performance,
    make_dataloader_kwargs,
    make_grad_scaler,
    select_amp_dtype,
)


class DirectCharDataset(Dataset):
    """Dataset yielding (image, class_id, tier) for Baseline B1."""

    def __init__(
        self,
        manifest_path: str | Path,
        char_to_idx: Dict[str, int],
        image_size: int = 128,
        in_channels: int = 1,
        hf_dataset: Optional[Any] = None,
    ) -> None:
        self.samples: List[Dict[str, Any]] = [
            json.loads(line)
            for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.char_to_idx = char_to_idx
        self.image_size = image_size
        self.in_channels = in_channels
        self.hf_dataset = hf_dataset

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
            "label": self.char_to_idx[s["char"]],
            "tier": s.get("tier", "unknown"),
        }


@torch.inference_mode()
def evaluate_b1(
    model: DirectViTClassifier,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Dict[str, Any]:
    model.eval()
    total = 0
    top1 = 0
    top5 = 0
    tier_stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        tiers = batch["tier"]
        with amp_autocast(device, amp_dtype):
            logits = model(images)
        k = min(5, logits.size(-1))
        topk = logits.topk(k, dim=-1).indices
        eq_top1 = topk[:, 0] == labels
        eq_top5 = (topk == labels.unsqueeze(1)).any(dim=1)

        total += images.size(0)
        top1 += int(eq_top1.sum().item())
        top5 += int(eq_top5.sum().item())
        for t, c1, c5 in zip(tiers, eq_top1.tolist(), eq_top5.tolist()):
            tier_stats[t]["n"] += 1
            tier_stats[t]["top1"] += int(c1)
            tier_stats[t]["top5"] += int(c5)

    return {
        "num_samples": total,
        "top1_acc": top1 / max(total, 1),
        "top5_acc": top5 / max(total, 1),
        "by_tier": {
            t: {
                "num_samples": st["n"],
                "top1_acc": st["top1"] / max(st["n"], 1),
                "top5_acc": st["top5"] / max(st["n"], 1),
            }
            for t, st in sorted(tier_stats.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline B1 (DirectViTClassifier)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_performance(device)
    amp_dtype = select_amp_dtype(device, args.amp)
    scaler = make_grad_scaler(device, amp_dtype)

    train_lines = [
        json.loads(line)
        for line in Path(cfg["paths"]["train_manifest"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_chars = sorted({r["char"] for r in train_lines})
    char_to_idx = {ch: i for i, ch in enumerate(seen_chars)}

    hf_ds = None
    hf_repo = cfg.get("dataset", {}).get("hf_repo")
    if hf_repo:
        from datasets import load_dataset  # type: ignore

        hf_ds = load_dataset(hf_repo, split=cfg["dataset"].get("hf_split", "train"))

    common = dict(
        char_to_idx=char_to_idx,
        image_size=cfg["image"]["size"],
        in_channels=cfg["image"]["in_channels"],
        hf_dataset=hf_ds,
    )
    train_ds = DirectCharDataset(cfg["paths"]["train_manifest"], **common)
    val_ds = DirectCharDataset(cfg["paths"]["val_manifest"], **common)
    test_ds = DirectCharDataset(cfg["paths"]["test_seen_manifest"], **common)

    bs = cfg["stage1"]["batch_size"]
    dl_kwargs = make_dataloader_kwargs(device, num_workers=args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, **dl_kwargs)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **dl_kwargs)

    raw_model = DirectViTClassifier(
        num_classes=len(seen_chars),
        image_size=cfg["image"]["size"],
        patch_size=cfg["image"]["patch_size"],
        in_channels=cfg["image"]["in_channels"],
        d_model=cfg["stage1"]["d_model"],
        nhead=cfg["stage1"]["nhead"],
        num_encoder_layers=cfg["stage1"]["enc_layers"],
        dim_feedforward=cfg["stage1"]["dim_feedforward"],
        dropout=cfg["stage1"]["dropout"],
    ).to(device)
    model = torch.compile(raw_model) if args.compile else raw_model

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "baseline_b1_best.pt"

    if not args.eval_only:
        epochs = args.epochs or cfg["stage1"]["epochs"]
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=cfg["stage1"]["lr"],
            weight_decay=cfg["stage1"]["weight_decay"],
            fused=device.type == "cuda",
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        best_top1 = -1.0

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in tqdm(train_loader, desc=f"B1 Epoch {epoch}"):
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with amp_autocast(device, amp_dtype):
                    loss = raw_model.compute_loss(images, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item()
            scheduler.step()

            val_metrics = evaluate_b1(model, val_loader, device, amp_dtype)
            print(
                f"[B1 Epoch {epoch:03d}] train_loss={running_loss/max(len(train_loader),1):.4f} "
                f"val_top1={val_metrics['top1_acc']:.4f} val_top5={val_metrics['top5_acc']:.4f}"
            )
            if val_metrics["top1_acc"] > best_top1:
                best_top1 = val_metrics["top1_acc"]
                torch.save(raw_model.state_dict(), ckpt_path)

    raw_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_metrics = evaluate_b1(raw_model, test_loader, device, amp_dtype)
    print("=== Baseline B1 Test (Seen) ===")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
