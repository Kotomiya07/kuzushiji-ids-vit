"""Train Stage 1: Non-Autoregressive Structure Estimation ViT (AMP + TF32 optimized)."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from kuzushiji_ids.dataset import (
    HFKuzushijiIDSDataset,
    KuzushijiIDSDataset,
    collate_kuzushiji_batch,
)
from kuzushiji_ids.ids_tree import EMPTY_TOKEN
from kuzushiji_ids.models import StructureViT
from kuzushiji_ids.train_utils import (
    amp_autocast,
    configure_torch_performance,
    make_dataloader_kwargs,
    make_grad_scaler,
    select_amp_dtype,
)
from kuzushiji_ids.vocab import PAD_TOKEN, Vocabulary


@torch.inference_mode()
def evaluate_stage1(
    model: StructureViT,
    loader: DataLoader,
    empty_id: int,
    empty_weight: float,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    exact_matches = 0
    total_samples = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["slot_targets"].to(device, non_blocking=True)
        with amp_autocast(device, amp_dtype):
            logits = model(images)
            loss = model.compute_loss(logits, targets, empty_id, empty_weight)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=-1)
        exact_matches += (preds == targets).all(dim=1).sum().item()
        total_samples += images.size(0)

    return total_loss / max(total_samples, 1), exact_matches / max(total_samples, 1)


def build_datasets(cfg: dict, struct_vocab: Vocabulary, stage2_vocab: Vocabulary):
    hf_repo = cfg.get("dataset", {}).get("hf_repo")
    common = dict(
        structure_vocab=struct_vocab,
        stage2_vocab=stage2_vocab,
        image_size=cfg["image"]["size"],
        in_channels=cfg["image"]["in_channels"],
        max_depth=cfg["ids"]["max_depth"],
    )
    if hf_repo:
        from datasets import load_dataset  # type: ignore

        hf_ds = load_dataset(hf_repo, split=cfg["dataset"].get("hf_split", "train"))
        train_ds = HFKuzushijiIDSDataset(
            hf_dataset=hf_ds, manifest_path=cfg["paths"]["train_manifest"], **common
        )
        val_ds = HFKuzushijiIDSDataset(
            hf_dataset=hf_ds, manifest_path=cfg["paths"]["val_manifest"], **common
        )
    else:
        train_ds = KuzushijiIDSDataset(
            manifest_path=cfg["paths"]["train_manifest"], **common
        )
        val_ds = KuzushijiIDSDataset(
            manifest_path=cfg["paths"]["val_manifest"], **common
        )
    return train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 StructureViT")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_performance(device)
    amp_dtype = select_amp_dtype(device, args.amp)
    scaler = make_grad_scaler(device, amp_dtype)

    vocab_dir = Path(cfg["paths"]["vocab_dir"])
    struct_vocab = Vocabulary.load(vocab_dir / "structure_vocab.json")
    stage2_vocab = Vocabulary.load(vocab_dir / "stage2_vocab.json")
    pad_id = stage2_vocab.token_to_id[PAD_TOKEN]
    empty_id = struct_vocab.token_to_id[EMPTY_TOKEN]

    train_ds, val_ds = build_datasets(cfg, struct_vocab, stage2_vocab)

    collate_fn = partial(collate_kuzushiji_batch, pad_id=pad_id)
    dl_kwargs = make_dataloader_kwargs(device, num_workers=args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["stage1"]["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["stage1"]["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        **dl_kwargs,
    )

    raw_model = StructureViT(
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
        dropout=cfg["stage1"]["dropout"],
    ).to(device)
    model = torch.compile(raw_model) if args.compile else raw_model

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=cfg["stage1"]["lr"],
        weight_decay=cfg["stage1"]["weight_decay"],
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["stage1"]["epochs"]
    )

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_em = -1.0

    for epoch in range(1, cfg["stage1"]["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Stage1 Epoch {epoch}"):
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["slot_targets"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device, amp_dtype):
                logits = model(images)
                loss = raw_model.compute_loss(
                    logits, targets, empty_id, cfg["stage1"]["empty_loss_weight"]
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
        scheduler.step()

        val_loss, val_em = evaluate_stage1(
            model, val_loader, empty_id, cfg["stage1"]["empty_loss_weight"], device, amp_dtype
        )
        print(
            f"[Epoch {epoch:03d}] train_loss={running_loss/max(len(train_loader),1):.4f} "
            f"val_loss={val_loss:.4f} val_struct_EM={val_em:.4f}"
        )
        if val_em > best_em:
            best_em = val_em
            torch.save(raw_model.state_dict(), ckpt_dir / "stage1_best.pt")


if __name__ == "__main__":
    main()
