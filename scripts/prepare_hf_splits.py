"""Build Kanji-only Seen (Head/Medium/Tail) and strict Zero-Shot splits + vocabularies
for Kotomiya07/kuzushiji-dataset-characters (default: max_depth=3, recursive expansion).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kuzushiji_ids.ids_tree import (
    IDSNode,
    MAX_DEPTH,
    expand_ids_tree,
    extract_skeleton_and_radicals,
    parse_ids,
    truncate_tree,
)
from kuzushiji_ids.vocab import build_stage2_vocab, build_structure_vocab
from scripts.prepare_ids_vocab import parse_cjkvi_ids_file

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
DEFAULT_REPO = "Kotomiya07/kuzushiji-dataset-characters"
NUM_SHARDS = 26


def is_kanji_char(ch: str, is_pua: bool) -> bool:
    if is_pua or not ch:
        return False
    cp = ord(ch[0])
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2FA1F
        or 0xF900 <= cp <= 0xFAFF
    )


def assign_frequency_tier(count: int) -> str:
    if count >= 100:
        return "head"
    if count >= 10:
        return "medium"
    return "tail"


def select_zeroshot_classes(
    char_to_rads: Dict[str, Set[str]],
    char_to_skel: Dict[str, Tuple[str, ...]],
    char_counts: Dict[str, int],
    num_zeroshot: int = 300,
    min_train_rad_classes: int = 1,
    require_shared_skeleton: bool = True,
    seed: int = 42,
) -> Set[str]:
    """Greedily select held-out Zero-Shot kanji classes while strictly preserving
    training coverage of every radical (and optionally every structure skeleton).
    """
    rng = random.Random(seed)
    rad_class_counts = Counter()
    skel_class_counts = Counter()
    for ch, rads in char_to_rads.items():
        for r in rads:
            rad_class_counts[r] += 1
        skel_class_counts[char_to_skel[ch]] += 1

    candidates = [ch for ch in sorted(char_to_rads) if char_counts.get(ch, 0) >= 2]
    rng.shuffle(candidates)

    selected: Set[str] = set()
    for ch in candidates:
        if len(selected) >= num_zeroshot:
            break
        rads = char_to_rads[ch]
        skel = char_to_skel[ch]
        if any(rad_class_counts[r] - 1 < min_train_rad_classes for r in rads):
            continue
        if require_shared_skeleton and skel_class_counts[skel] - 1 < 1:
            continue
        selected.add(ch)
        for r in rads:
            rad_class_counts[r] -= 1
        skel_class_counts[skel] -= 1

    return selected


def load_rows_from_hf(repo_id: str) -> List[Dict[str, Any]]:
    """Load metadata rows via Hugging Face `datasets` library (without decoding images)."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(repo_id, split="train")
    ds_no_img = ds.remove_columns(["image"])
    rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds_no_img):
        if is_kanji_char(row["char"], bool(row["is_pua"])):
            rows.append(
                {
                    "hf_index": idx,
                    "char": row["char"],
                    "book_id": row["book_id"],
                    "source_image_id": row["source_image_id"],
                }
            )
    return rows


def load_rows_from_remote_parquet(repo_id: str, num_shards: int = NUM_SHARDS) -> List[Dict[str, Any]]:
    """Load metadata rows directly from HF Parquet shards via HTTP Range column pruning."""
    import pyarrow.parquet as pq
    import requests

    class _HTTPRangeFile(io.RawIOBase):
        def __init__(self, url: str) -> None:
            self.session = requests.Session()
            self.session.headers.update({"User-Agent": UA})
            head = self.session.head(url, allow_redirects=True, timeout=30)
            head.raise_for_status()
            self.url = head.url
            self.size = int(head.headers["Content-Length"])
            self.pos = 0

        def readable(self) -> bool:
            return True

        def seekable(self) -> bool:
            return True

        def tell(self) -> int:
            return self.pos

        def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
            if whence == io.SEEK_SET:
                self.pos = offset
            elif whence == io.SEEK_CUR:
                self.pos += offset
            elif whence == io.SEEK_END:
                self.pos = self.size + offset
            return self.pos

        def readinto(self, b: bytearray) -> int:
            if self.pos >= self.size:
                return 0
            end = min(self.pos + len(b) - 1, self.size - 1)
            resp = self.session.get(
                self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60
            )
            resp.raise_for_status()
            data = resp.content
            b[: len(data)] = data
            self.pos += len(data)
            return len(data)

    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/data"
    cols = ["char", "is_pua", "book_id", "source_image_id"]

    def _read_shard(shard_idx: int) -> Tuple[int, int, List[Dict[str, Any]]]:
        url = f"{base_url}/train-{shard_idx:05d}-of-{num_shards:05d}.parquet"
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                with io.BufferedReader(_HTTPRangeFile(url), buffer_size=1024 * 1024) as f:
                    table = pq.read_table(f, columns=cols)
                break
            except Exception as err:
                last_err = err
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed shard {shard_idx}: {last_err}") from last_err

        n_rows = table.num_rows
        chars = table["char"].to_pylist()
        puas = table["is_pua"].to_pylist()
        books = table["book_id"].to_pylist()
        pages = table["source_image_id"].to_pylist()
        local_rows = []
        for local_i, (ch, pua, book, page) in enumerate(zip(chars, puas, books, pages)):
            if is_kanji_char(ch, bool(pua)):
                local_rows.append(
                    {
                        "local_index": local_i,
                        "char": ch,
                        "book_id": book,
                        "source_image_id": page,
                    }
                )
        return shard_idx, n_rows, local_rows

    shard_results: Dict[int, Tuple[int, List[Dict[str, Any]]]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_read_shard, i) for i in range(num_shards)]
        for fut in as_completed(futs):
            s_idx, n_rows, local_rows = fut.result()
            shard_results[s_idx] = (n_rows, local_rows)

    all_rows: List[Dict[str, Any]] = []
    offset = 0
    for s_idx in range(num_shards):
        n_rows, local_rows = shard_results[s_idx]
        for r in local_rows:
            all_rows.append(
                {
                    "hf_index": offset + r["local_index"],
                    "char": r["char"],
                    "book_id": r["book_id"],
                    "source_image_id": r["source_image_id"],
                }
            )
        offset += n_rows
    return all_rows


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Kanji-only Seen & Zero-Shot splits for Kotomiya07/kuzushiji-dataset-characters"
    )
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO)
    parser.add_argument(
        "--source",
        type=str,
        choices=["hf", "remote-parquet"],
        default="hf",
        help="'hf' uses datasets.load_dataset; 'remote-parquet' reads only metadata columns over HTTP",
    )
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--no-expand", action="store_true")
    parser.add_argument("--num-zeroshot-classes", type=int, default=300)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.source == "hf":
        rows = load_rows_from_hf(args.repo_id)
    else:
        rows = load_rows_from_remote_parquet(args.repo_id)

    raw_ids_map = parse_cjkvi_ids_file(args.ids_file, prefer_region="J")
    primary_lookup: Dict[str, IDSNode] = {}
    for ch, ids_list in raw_ids_map.items():
        try:
            primary_lookup[ch] = parse_ids(ids_list[0])
        except ValueError:
            continue

    rows_by_char: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["char"] in primary_lookup:
            rows_by_char[r["char"]].append(r)

    char_counts = {ch: len(rs) for ch, rs in rows_by_char.items()}

    char_to_ids: Dict[str, List[str]] = {}
    char_to_primary_ids: Dict[str, str] = {}
    char_to_rads: Dict[str, Set[str]] = {}
    char_to_skel: Dict[str, Tuple[str, ...]] = {}
    all_ids: List[str] = []

    for ch in sorted(rows_by_char):
        norm_list: List[str] = []
        for idx, ids_str in enumerate(raw_ids_map[ch]):
            try:
                parsed = parse_ids(ids_str)
                if args.no_expand:
                    node = truncate_tree(parsed, max_depth=args.max_depth)
                else:
                    node = expand_ids_tree(
                        parsed, primary_lookup, max_depth=args.max_depth, _seen={ch}
                    )
            except ValueError:
                continue
            norm_ids = node.to_ids()
            if idx == 0:
                skel, rads, _ = extract_skeleton_and_radicals(node, max_depth=args.max_depth)
                char_to_primary_ids[ch] = norm_ids
                char_to_rads[ch] = set(rads)
                char_to_skel[ch] = tuple(skel)
            if norm_ids not in norm_list:
                norm_list.append(norm_ids)
                all_ids.append(norm_ids)
        char_to_ids[ch] = norm_list

    zs_classes = select_zeroshot_classes(
        char_to_rads=char_to_rads,
        char_to_skel=char_to_skel,
        char_counts=char_counts,
        num_zeroshot=args.num_zeroshot_classes,
        require_shared_skeleton=True,
        seed=args.seed,
    )

    rng = random.Random(args.seed)
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    test_seen_recs: List[Dict[str, Any]] = []
    test_zs_recs: List[Dict[str, Any]] = []

    for ch in sorted(rows_by_char):
        ch_rows = list(rows_by_char[ch])
        rng.shuffle(ch_rows)
        tier = assign_frequency_tier(len(ch_rows))
        prim_ids = char_to_primary_ids[ch]

        if ch in zs_classes:
            for r in ch_rows:
                test_zs_recs.append({**r, "ids": prim_ids, "tier": "zeroshot"})
            continue

        n = len(ch_rows)
        if n == 1:
            n_val, n_test = 0, 0
        elif n == 2:
            n_val, n_test = 0, 1
        elif n == 3:
            n_val, n_test = 1, 1
        else:
            n_val = max(1, round(n * args.val_ratio))
            n_test = max(1, round(n * args.test_ratio))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1

        val_slice = ch_rows[:n_val]
        test_slice = ch_rows[n_val : n_val + n_test]
        train_slice = ch_rows[n_val + n_test :]

        for r in train_slice:
            train_recs.append({**r, "ids": prim_ids, "tier": tier})
        for r in val_slice:
            val_recs.append({**r, "ids": prim_ids, "tier": tier})
        for r in test_slice:
            test_seen_recs.append({**r, "ids": prim_ids, "tier": tier})

    train_chars = {r["char"] for r in train_recs}
    train_rads = set().union(*(char_to_rads[c] for c in train_chars))
    train_skels = {char_to_skel[c] for c in train_chars}
    unseen_zs_rads = sum(
        1 for c in zs_classes if not char_to_rads[c].issubset(train_rads)
    )
    unseen_zs_skels = sum(1 for c in zs_classes if char_to_skel[c] not in train_skels)

    struct_vocab = build_structure_vocab()
    stage2_vocab = build_stage2_vocab(all_ids, max_depth=args.max_depth)
    struct_vocab.save(args.out_dir / "structure_vocab.json")
    stage2_vocab.save(args.out_dir / "stage2_vocab.json")
    (args.out_dir / "char_to_ids.json").write_text(
        json.dumps(char_to_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_jsonl(args.out_dir / "train.jsonl", train_recs)
    write_jsonl(args.out_dir / "val.jsonl", val_recs)
    write_jsonl(args.out_dir / "test_seen.jsonl", test_seen_recs)
    write_jsonl(args.out_dir / "test_zeroshot.jsonl", test_zs_recs)

    summary = {
        "repo_id": args.repo_id,
        "max_depth": args.max_depth,
        "recursive_expand": not args.no_expand,
        "seed": args.seed,
        "total_kanji_classes": len(rows_by_char),
        "seen_classes": len(train_chars),
        "zeroshot_classes": len(zs_classes),
        "structure_vocab_size": len(struct_vocab),
        "stage2_vocab_size": len(stage2_vocab),
        "splits": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test_seen": len(test_seen_recs),
            "test_zeroshot": len(test_zs_recs),
        },
        "test_seen_by_tier": dict(Counter(r["tier"] for r in test_seen_recs)),
        "zeroshot_verification": {
            "class_overlap_with_train": len(train_chars & zs_classes),
            "zs_classes_with_unseen_radical": unseen_zs_rads,
            "zs_classes_with_unseen_skeleton": unseen_zs_skels,
        },
    }
    (args.out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
