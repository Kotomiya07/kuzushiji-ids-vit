"""Parse cjkvi-ids data, normalize to depth <= 3, build vocabularies, and report stats."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from kuzushiji_ids.ids_tree import MAX_DEPTH, parse_ids, truncate_tree
from kuzushiji_ids.vocab import build_stage2_vocab, build_structure_vocab

_REGION_TAG_RE = re.compile(r"\[[A-Z]+\]")


def parse_cjkvi_ids_file(ids_path: Path, prefer_region: str = "J") -> Dict[str, List[str]]:
    """Parse a tab-separated cjkvi-ids file into {char: [ids_strings]}."""
    char_to_ids: Dict[str, List[str]] = {}
    for line in ids_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith(";;"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ch = parts[1].strip()
        raw_entries = parts[2:]
        preferred: List[str] = []
        others: List[str] = []
        for entry in raw_entries:
            if entry.startswith("*"):
                continue
            tags = _REGION_TAG_RE.findall(entry)
            cleaned = _REGION_TAG_RE.sub("", entry).strip()
            if not cleaned:
                continue
            if any(prefer_region in tag for tag in tags):
                preferred.append(cleaned)
            else:
                others.append(cleaned)
        ordered = preferred + others
        if ordered:
            char_to_ids[ch] = ordered
    return char_to_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build depth-3 IDS dictionary and vocabularies")
    parser.add_argument("--ids-file", type=Path, required=True, help="Path to cjkvi-ids text file")
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--prefer-region", type=str, default="J")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_map = parse_cjkvi_ids_file(args.ids_file, prefer_region=args.prefer_region)

    normalized_map: Dict[str, List[str]] = {}
    ids_to_chars: Dict[str, List[str]] = defaultdict(list)
    all_ids: List[str] = []
    skipped = 0

    for ch, ids_list in raw_map.items():
        norm_list: List[str] = []
        for ids_str in ids_list:
            try:
                node = truncate_tree(parse_ids(ids_str), max_depth=args.max_depth)
                norm_ids = node.to_ids()
            except ValueError:
                skipped += 1
                continue
            if norm_ids not in norm_list:
                norm_list.append(norm_ids)
                ids_to_chars[norm_ids].append(ch)
                all_ids.append(norm_ids)
        if norm_list:
            normalized_map[ch] = norm_list

    struct_vocab = build_structure_vocab()
    stage2_vocab = build_stage2_vocab(all_ids, max_depth=args.max_depth)

    struct_vocab.save(args.out_dir / "structure_vocab.json")
    stage2_vocab.save(args.out_dir / "stage2_vocab.json")
    (args.out_dir / "char_to_ids.json").write_text(
        json.dumps(normalized_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    collisions = sum(1 for chars in ids_to_chars.values() if len(chars) > 1)
    stats = {
        "num_chars": len(normalized_map),
        "structure_vocab_size": len(struct_vocab),
        "stage2_vocab_size": len(stage2_vocab),
        "unique_normalized_ids": len(ids_to_chars),
        "colliding_ids_groups": collisions,
        "skipped_entries": skipped,
    }
    (args.out_dir / "vocab_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
