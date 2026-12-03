"""Parse cjkvi-ids data, optionally expand recursively to depth <= max_depth, build vocabularies, and report stats."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

from kuzushiji_ids.ids_tree import (
    IDSNode,
    MAX_DEPTH,
    expand_ids_tree,
    parse_ids,
    truncate_tree,
)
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


def is_bmp_cjk(ch: str) -> bool:
    return len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF


def is_jis_x0208_kanji(ch: str) -> bool:
    if not is_bmp_cjk(ch):
        return False
    try:
        encoded = ch.encode("euc_jp")
        return len(encoded) == 2 and 0xB0 <= encoded[0] <= 0xF4
    except UnicodeEncodeError:
        return False


def filter_charset(
    raw_map: Dict[str, List[str]],
    charset: str = "all",
    char_file: Optional[Path] = None,
) -> Dict[str, List[str]]:
    if char_file is not None:
        allowed: Set[str] = {
            line.strip()
            for line in char_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        return {ch: v for ch, v in raw_map.items() if ch in allowed}
    if charset == "bmp":
        return {ch: v for ch, v in raw_map.items() if is_bmp_cjk(ch)}
    if charset == "jis":
        return {ch: v for ch, v in raw_map.items() if is_jis_x0208_kanji(ch)}
    return raw_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build depth-normalized IDS dictionary and vocabularies"
    )
    parser.add_argument(
        "--ids-file", type=Path, required=True, help="Path to cjkvi-ids text file"
    )
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--prefer-region", type=str, default="J")
    parser.add_argument(
        "--charset",
        type=str,
        choices=["all", "bmp", "jis"],
        default="jis",
        help="Target character subset (default: jis = JIS X 0208 Kanji L1+L2)",
    )
    parser.add_argument(
        "--char-file",
        type=Path,
        default=None,
        help="Optional newline-delimited list of target characters (overrides --charset)",
    )
    parser.add_argument(
        "--no-expand",
        action="store_true",
        help="Disable recursive IDS expansion (ablation mode)",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_raw_map = parse_cjkvi_ids_file(args.ids_file, prefer_region=args.prefer_region)

    # Build primary parsed lookup over the full cjkvi-ids dictionary for recursive expansion
    primary_lookup: Dict[str, IDSNode] = {}
    for ch, ids_list in full_raw_map.items():
        try:
            primary_lookup[ch] = parse_ids(ids_list[0])
        except ValueError:
            continue

    target_map = filter_charset(
        full_raw_map, charset=args.charset, char_file=args.char_file
    )

    normalized_map: Dict[str, List[str]] = {}
    ids_to_chars: Dict[str, List[str]] = defaultdict(list)
    depth_dist: Counter[int] = Counter()
    all_ids: List[str] = []
    skipped = 0

    for ch, ids_list in target_map.items():
        norm_list: List[str] = []
        for idx, ids_str in enumerate(ids_list):
            try:
                parsed = parse_ids(ids_str)
                if args.no_expand:
                    node = truncate_tree(parsed, max_depth=args.max_depth)
                else:
                    node = expand_ids_tree(
                        parsed,
                        primary_lookup,
                        max_depth=args.max_depth,
                        _seen={ch},
                    )
                norm_ids = node.to_ids()
            except ValueError:
                skipped += 1
                continue
            if idx == 0:
                depth_dist[node.depth()] += 1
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

    colliding_groups = [
        {"ids": k, "chars": v} for k, v in ids_to_chars.items() if len(v) > 1
    ]
    colliding_chars = sum(len(g["chars"]) for g in colliding_groups)
    stats = {
        "charset": str(args.char_file) if args.char_file else args.charset,
        "recursive_expand": not args.no_expand,
        "max_depth": args.max_depth,
        "num_chars": len(normalized_map),
        "structure_vocab_size": len(struct_vocab),
        "stage2_vocab_size": len(stage2_vocab),
        "unique_normalized_ids": len(ids_to_chars),
        "colliding_ids_groups": len(colliding_groups),
        "colliding_chars": colliding_chars,
        "collision_char_rate_pct": round(
            100.0 * colliding_chars / max(1, len(normalized_map)), 3
        ),
        "primary_depth_distribution": {str(k): v for k, v in sorted(depth_dist.items())},
        "skipped_entries": skipped,
    }
    (args.out_dir / "vocab_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
