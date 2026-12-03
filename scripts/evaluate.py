"""End-to-end evaluation script for Seen (Head/Medium/Tail) and Zero-Shot splits (AMP optimized)."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import torch
import yaml
from tqdm import tqdm

from kuzushiji_ids.dataset import load_image_128, preprocess_pil_image_128
from kuzushiji_ids.ids_tree import IDSMatcher
from kuzushiji_ids.models import RadicalARViT, StructureViT
from kuzushiji_ids.pipeline import TwoStageIDSPipeline
from kuzushiji_ids.train_utils import configure_torch_performance, select_amp_dtype
from kuzushiji_ids.vocab import PAD_TOKEN, Vocabulary


def run_eval(
    pipeline: TwoStageIDSPipeline,
    manifest_path: Path,
    image_size: int,
    in_channels: int,
    device: torch.device,
    hf_dataset: Optional[Any] = None,
    oracle_structure: bool = False,
) -> dict:
    samples = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    top1 = 0
    top5 = 0
    ids_exact = 0
    tier_stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "ids_em": 0})

    t0 = time.perf_counter()
    for sample in tqdm(samples, desc=f"Eval {manifest_path.name}"):
        if hf_dataset is not None and "hf_index" in sample:
            img = preprocess_pil_image_128(
                hf_dataset[int(sample["hf_index"])]["image"],
                size=image_size,
                in_channels=in_channels,
            ).to(device, non_blocking=True)
        else:
            img = load_image_128(
                sample["image_path"], size=image_size, in_channels=in_channels
            ).to(device, non_blocking=True)

        res = pipeline.predict_single(
            img, top_k=5, oracle_ids=sample["ids"] if oracle_structure else None
        )
        pred_chars = [c for c, _ in res.candidates]
        is_top1 = bool(pred_chars and pred_chars[0] == sample["char"])
        is_top5 = sample["char"] in pred_chars
        is_ids_em = res.predicted_ids == sample["ids"]

        top1 += int(is_top1)
        top5 += int(is_top5)
        ids_exact += int(is_ids_em)

        tier = sample.get("tier", "unknown")
        tier_stats[tier]["n"] += 1
        tier_stats[tier]["top1"] += int(is_top1)
        tier_stats[tier]["top5"] += int(is_top5)
        tier_stats[tier]["ids_em"] += int(is_ids_em)

    elapsed = time.perf_counter() - t0
    n = max(len(samples), 1)
    by_tier = {
        t: {
            "num_samples": st["n"],
            "top1_acc": st["top1"] / max(st["n"], 1),
            "top5_acc": st["top5"] / max(st["n"], 1),
            "ids_exact_match": st["ids_em"] / max(st["n"], 1),
        }
        for t, st in sorted(tier_stats.items())
    }
    return {
        "num_samples": len(samples),
        "top1_acc": top1 / n,
        "top5_acc": top5 / n,
        "ids_exact_match": ids_exact / n,
        "ms_per_char": round(1000.0 * elapsed / n, 3),
        "by_tier": by_tier,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2-stage Kuzushiji IDS pipeline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["seen", "zeroshot"], default="seen")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--no-trie", action="store_true")
    parser.add_argument("--no-grammar-repair", action="store_true")
    parser.add_argument("--oracle-structure", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_performance(device)
    amp_dtype = select_amp_dtype(device, args.amp)

    vocab_dir = Path(cfg["paths"]["vocab_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    struct_vocab = Vocabulary.load(vocab_dir / "structure_vocab.json")
    stage2_vocab = Vocabulary.load(vocab_dir / "stage2_vocab.json")
    char_to_ids = json.loads((vocab_dir / "char_to_ids.json").read_text(encoding="utf-8"))
    pad_id = stage2_vocab.token_to_id[PAD_TOKEN]

    hf_ds = None
    hf_repo = cfg.get("dataset", {}).get("hf_repo")
    if hf_repo:
        from datasets import load_dataset  # type: ignore

        hf_ds = load_dataset(hf_repo, split=cfg["dataset"].get("hf_split", "train"))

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
        use_prefix_bidirectional=cfg["stage2"].get("use_prefix_bidirectional", True),
        use_slot_pos_embed=cfg["stage2"].get("use_slot_pos_embed", True),
    ).to(device)
    stage2.load_state_dict(torch.load(ckpt_dir / "stage2_best.pt", map_location=device))

    pipeline = TwoStageIDSPipeline(
        stage1_model=stage1,
        stage2_model=stage2,
        structure_vocab=struct_vocab,
        stage2_vocab=stage2_vocab,
        matcher=IDSMatcher(char_to_ids, max_depth=cfg["ids"]["max_depth"]),
        max_depth=cfg["ids"]["max_depth"],
        use_grammar_repair=not args.no_grammar_repair,
        use_trie_constraint=not args.no_trie,
        beam_size=args.beam_size,
        amp_dtype=amp_dtype,
    )

    manifest_key = "test_seen_manifest" if args.split == "seen" else "test_zeroshot_manifest"
    metrics = run_eval(
        pipeline,
        Path(cfg["paths"][manifest_key]),
        cfg["image"]["size"],
        cfg["image"]["in_channels"],
        device,
        hf_dataset=hf_ds,
        oracle_structure=args.oracle_structure,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
