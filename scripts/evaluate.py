"""End-to-end evaluation script for Seen and Zero-Shot splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from kuzushiji_ids.dataset import load_image_128
from kuzushiji_ids.ids_tree import IDSMatcher
from kuzushiji_ids.models import RadicalARViT, StructureViT
from kuzushiji_ids.pipeline import TwoStageIDSPipeline
from kuzushiji_ids.vocab import PAD_TOKEN, Vocabulary


def run_eval(
    pipeline: TwoStageIDSPipeline,
    manifest_path: Path,
    image_size: int,
    in_channels: int,
    device: torch.device,
) -> dict:
    samples = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    top1 = 0
    top5 = 0
    ids_exact = 0

    for sample in tqdm(samples, desc=f"Eval {manifest_path.name}"):
        img = load_image_128(
            sample["image_path"], size=image_size, in_channels=in_channels
        ).to(device)
        res = pipeline.predict_single(img, top_k=5)
        pred_chars = [c for c, _ in res.candidates]
        if pred_chars and pred_chars[0] == sample["char"]:
            top1 += 1
        if sample["char"] in pred_chars:
            top5 += 1
        if res.predicted_ids == sample["ids"]:
            ids_exact += 1

    n = max(len(samples), 1)
    return {
        "num_samples": len(samples),
        "top1_acc": top1 / n,
        "top5_acc": top5 / n,
        "ids_exact_match": ids_exact / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2-stage Kuzushiji IDS pipeline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["seen", "zeroshot"], default="seen")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--no-trie", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_dir = Path(cfg["paths"]["vocab_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    struct_vocab = Vocabulary.load(vocab_dir / "structure_vocab.json")
    stage2_vocab = Vocabulary.load(vocab_dir / "stage2_vocab.json")
    char_to_ids = json.loads((vocab_dir / "char_to_ids.json").read_text(encoding="utf-8"))
    pad_id = stage2_vocab.token_to_id[PAD_TOKEN]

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
        dropout=cfg["stage1"]["dropout"],
    ).to(device)
    stage1.load_state_dict(torch.load(ckpt_dir / "stage1_best.pt", map_location=device))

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
        dropout=cfg["stage2"]["dropout"],
    ).to(device)
    stage2.load_state_dict(torch.load(ckpt_dir / "stage2_best.pt", map_location=device))

    pipeline = TwoStageIDSPipeline(
        stage1_model=stage1,
        stage2_model=stage2,
        structure_vocab=struct_vocab,
        stage2_vocab=stage2_vocab,
        matcher=IDSMatcher(char_to_ids),
        max_depth=cfg["ids"]["max_depth"],
        use_trie_constraint=not args.no_trie,
        beam_size=args.beam_size,
    )

    manifest_key = "test_seen_manifest" if args.split == "seen" else "test_zeroshot_manifest"
    metrics = run_eval(
        pipeline,
        Path(cfg["paths"][manifest_key]),
        cfg["image"]["size"],
        cfg["image"]["in_channels"],
        device,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
