"""Phase 4 Error Analysis & Cross-Attention Heatmap Visualization.

Classifies mispredictions into:
  - Type A: Structure Error (Stage 1 predicted wrong skeleton)
  - Type B: Radical Error (Stage 1 skeleton matched, Stage 2 predicted wrong radical)
  - Type C: IDS Match / Collision Error (predicted IDS matched GT IDS, but top-1 char differed)
and optionally saves per-<BLANK> Cross-Attention heatmap figures (Figure 2 in experiment_playbook.md).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from kuzushiji_ids.dataset import load_image_128, preprocess_pil_image_128
from kuzushiji_ids.ids_tree import (
    IDSMatcher,
    extract_skeleton_and_radicals,
    parse_ids,
    truncate_tree,
)
from kuzushiji_ids.models import RadicalARViT, StructureViT
from kuzushiji_ids.pipeline import TwoStageIDSPipeline
from kuzushiji_ids.vocab import BOS_TOKEN, PAD_TOKEN, SEP_TOKEN, Vocabulary


def save_attention_figure(
    image_tensor: torch.Tensor,
    attn_maps: torch.Tensor,
    radicals: List[str],
    title: str,
    out_path: Path,
) -> None:
    """Save side-by-side image + per-radical Cross-Attention overlay figure."""
    img_np = image_tensor.squeeze().detach().cpu().numpy()
    n = len(radicals)
    fig, axes = plt.subplots(1, n + 1, figsize=(2.6 * (n + 1), 2.8))
    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    for i, rad in enumerate(radicals):
        amap = attn_maps[i].numpy()
        amap_resized = np.kron(
            amap, np.ones((img_np.shape[0] // amap.shape[0], img_np.shape[1] // amap.shape[1]))
        )
        axes[i + 1].imshow(img_np, cmap="gray")
        axes[i + 1].imshow(amap_resized, cmap="jet", alpha=0.45)
        axes[i + 1].set_title(f"Step {i+1}: {rad}")
        axes[i + 1].axis("off")

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Error categorization & Cross-Attention visualization")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["seen", "zeroshot"], default="seen")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--num-vis", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/error_analysis"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out_dir / "attention_maps"
    vis_dir.mkdir(parents=True, exist_ok=True)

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
        matcher=IDSMatcher(char_to_ids),
        max_depth=cfg["ids"]["max_depth"],
    )

    manifest_key = "test_seen_manifest" if args.split == "seen" else "test_zeroshot_manifest"
    samples = [
        json.loads(line)
        for line in Path(cfg["paths"][manifest_key]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_samples]

    error_counts: Counter[str] = Counter()
    error_records: List[dict[str, Any]] = []
    vis_saved = 0

    for idx, sample in enumerate(tqdm(samples, desc=f"Analyze {args.split}")):
        if hf_ds is not None and "hf_index" in sample:
            img = preprocess_pil_image_128(
                hf_ds[int(sample["hf_index"])]["image"],
                size=cfg["image"]["size"],
                in_channels=cfg["image"]["in_channels"],
            ).to(device)
        else:
            img = load_image_128(
                sample["image_path"],
                size=cfg["image"]["size"],
                in_channels=cfg["image"]["in_channels"],
            ).to(device)

        res = pipeline.predict_single(img, top_k=5)
        gt_node = truncate_tree(parse_ids(sample["ids"]), max_depth=cfg["ids"]["max_depth"])
        gt_skel, gt_rads, _ = extract_skeleton_and_radicals(
            gt_node, max_depth=cfg["ids"]["max_depth"]
        )

        is_correct = res.top1_char == sample["char"]
        if not is_correct:
            if res.skeleton_tokens != gt_skel:
                err_type = "TypeA_Structure"
            elif res.predicted_ids != sample["ids"]:
                err_type = "TypeB_Radical"
            else:
                err_type = "TypeC_CollisionOrVariant"
            error_counts[err_type] += 1
            error_records.append(
                {
                    "index": idx,
                    "tier": sample.get("tier", "unknown"),
                    "error_type": err_type,
                    "gt_char": sample["char"],
                    "pred_char": res.top1_char,
                    "gt_ids": sample["ids"],
                    "pred_ids": res.predicted_ids,
                }
            )

        if vis_saved < args.num_vis and res.predicted_radicals:
            prefix_ids = stage2_vocab.encode([BOS_TOKEN, *res.skeleton_tokens, SEP_TOKEN])
            rad_ids = stage2_vocab.encode(res.predicted_radicals)
            attn = stage2.extract_cross_attention(
                img, prefix_ids, res.blank_slot_ids, rad_ids
            )
            tag = "OK" if is_correct else error_records[-1]["error_type"]
            save_attention_figure(
                img,
                attn,
                res.predicted_radicals,
                title=f"[{tag}] GT:{sample['char']}({sample['ids']}) -> Pred:{res.top1_char}({res.predicted_ids})",
                out_path=vis_dir / f"sample_{idx:04d}_{tag}.png",
            )
            vis_saved += 1

    report = {
        "split": args.split,
        "evaluated_samples": len(samples),
        "total_errors": sum(error_counts.values()),
        "error_breakdown": dict(error_counts),
        "sample_errors": error_records[:100],
    }
    (args.out_dir / f"error_report_{args.split}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "sample_errors"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
