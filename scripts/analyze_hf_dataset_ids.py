"""Analyze character classes and IDS properties of Kotomiya07/kuzushiji-dataset-characters."""

from __future__ import annotations

import io
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kuzushiji_ids.ids_tree import (
    IDCS,
    IDSNode,
    expand_ids_tree,
    extract_skeleton_and_radicals,
    parse_ids,
    truncate_tree,
)
from scripts.prepare_ids_vocab import parse_cjkvi_ids_file

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
BASE_URL = "https://huggingface.co/datasets/Kotomiya07/kuzushiji-dataset-characters/resolve/main/data"
NUM_SHARDS = 26


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests for Parquet column pruning."""

    def __init__(self, url: str, user_agent: str) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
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
        n = len(b)
        end = min(self.pos + n - 1, self.size - 1)
        resp = self.session.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def read_shard_counts(idx: int) -> dict:
    url = f"{BASE_URL}/train-{idx:05d}-of-{NUM_SHARDS:05d}.parquet"
    cols = ["category", "char", "is_pua", "pua_code"]
    with io.BufferedReader(HTTPRangeFile(url, UA), buffer_size=1024 * 1024) as f:
        table = pq.read_table(f, columns=cols)
    cats = table["category"].to_pylist()
    chars = table["char"].to_pylist()
    puas = table["is_pua"].to_pylist()
    pua_codes = table["pua_code"].to_pylist()

    counts = Counter()
    meta = {}
    for cat, ch, is_pua, pua_code in zip(cats, chars, puas, pua_codes):
        counts[cat] += 1
        if cat not in meta:
            meta[cat] = {
                "char": ch,
                "is_pua": bool(is_pua),
                "pua_code": pua_code or "",
            }
    return {"shard": idx, "rows": len(cats), "counts": dict(counts), "meta": meta}


def classify_script(ch: str, is_pua: bool) -> str:
    if is_pua:
        return "PUA"
    if not ch:
        return "Empty/Other"
    cp = ord(ch[0])
    if (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2FA1F
        or 0xF900 <= cp <= 0xFAFF
    ):
        return "Kanji (CJK)"
    if 0x3040 <= cp <= 0x309F:
        return "Hiragana"
    if 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
        return "Katakana"
    if 0x1B000 <= cp <= 0x1B12F:
        return "Hentaigana/KanaExt"
    return "Symbol/Other"


def main() -> None:
    cache_path = Path("data/raw/hf_kuzushiji_class_counts.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        total_rows = cached["total_rows"]
        total_counts = Counter(cached["counts"])
        meta = cached["meta"]
    else:
        total_counts = Counter()
        meta = {}
        total_rows = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(read_shard_counts, i) for i in range(NUM_SHARDS)]
            for fut in as_completed(futs):
                res = fut.result()
                total_rows += res["rows"]
                total_counts.update(res["counts"])
                meta.update(res["meta"])
        cache_path.write_text(
            json.dumps(
                {"total_rows": total_rows, "counts": dict(total_counts), "meta": meta},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"Total rows: {total_rows:,}")
    print(f"Total unique categories: {len(total_counts):,}")

    # 1. Script breakdown
    script_classes = Counter()
    script_samples = Counter()
    kanji_cats = {}
    for cat, cnt in total_counts.items():
        m = meta[cat]
        sc = classify_script(m["char"], m["is_pua"])
        script_classes[sc] += 1
        script_samples[sc] += cnt
        if sc == "Kanji (CJK)":
            kanji_cats[cat] = (m["char"], cnt)

    print("\n=== 1. Script Breakdown ===")
    for sc, c_cnt in script_classes.most_common():
        s_cnt = script_samples[sc]
        print(
            f"  {sc:20s}: {c_cnt:5d} classes ({100*c_cnt/len(total_counts):5.2f}%) | "
            f"{s_cnt:9,d} samples ({100*s_cnt/total_rows:5.2f}%)"
        )

    # 2. Load cjkvi-ids
    raw_map = parse_cjkvi_ids_file(Path("data/raw/ids.txt"), prefer_region="J")
    primary_lookup: dict[str, IDSNode] = {}
    for ch, ids_list in raw_map.items():
        try:
            primary_lookup[ch] = parse_ids(ids_list[0])
        except ValueError:
            pass

    in_ids_all = sum(1 for cat in total_counts if meta[cat]["char"] in primary_lookup)
    in_ids_all_samples = sum(
        cnt for cat, cnt in total_counts.items() if meta[cat]["char"] in primary_lookup
    )
    kanji_in_ids = {
        cat: (ch, cnt) for cat, (ch, cnt) in kanji_cats.items() if ch in primary_lookup
    }
    kanji_missing = {
        cat: (ch, cnt) for cat, (ch, cnt) in kanji_cats.items() if ch not in primary_lookup
    }
    kanji_total_samples = sum(cnt for _, cnt in kanji_cats.values())
    kanji_in_ids_samples = sum(cnt for _, cnt in kanji_in_ids.values())

    print("\n=== 2. cjkvi-ids Coverage ===")
    print(
        f"  All classes in cjkvi-ids  : {in_ids_all:,} / {len(total_counts):,} "
        f"({100*in_ids_all/len(total_counts):.2f}% classes, {100*in_ids_all_samples/total_rows:.2f}% samples)"
    )
    print(
        f"  Kanji classes in cjkvi-ids: {len(kanji_in_ids):,} / {len(kanji_cats):,} "
        f"({100*len(kanji_in_ids)/len(kanji_cats):.2f}% classes, {100*kanji_in_ids_samples/kanji_total_samples:.2f}% kanji samples)"
    )
    if kanji_missing:
        top_missing = sorted(kanji_missing.items(), key=lambda x: -x[1][1])[:15]
        print(
            "  Missing Kanji (top 15):",
            [(cat, ch, f"U+{ord(ch):04X}", cnt) for cat, (ch, cnt) in top_missing],
        )

    # 3. Frequency tiers (Head >=100, Medium 10-99, Tail 1-9)
    print("\n=== 3. Frequency Tiers (Kanji in cjkvi-ids) ===")
    tiers = {"Head (>=100)": [], "Medium (10-99)": [], "Tail (1-9)": []}
    for cat, (ch, cnt) in kanji_in_ids.items():
        if cnt >= 100:
            tiers["Head (>=100)"].append((cat, ch, cnt))
        elif cnt >= 10:
            tiers["Medium (10-99)"].append((cat, ch, cnt))
        else:
            tiers["Tail (1-9)"].append((cat, ch, cnt))
    for tname, items in tiers.items():
        s = sum(x[2] for x in items)
        print(
            f"  {tname:16s}: {len(items):5d} classes ({100*len(items)/len(kanji_in_ids):5.2f}%) | "
            f"{s:9,d} samples ({100*s/kanji_in_ids_samples:5.2f}%)"
        )

    # 4. Raw vs Expanded across max_depth 2, 3, 4 on dataset Kanji
    print("\n=== 4. Depth & Expansion Analysis on Dataset Kanji ===")
    char_samples = Counter()
    for cat, (ch, cnt) in kanji_in_ids.items():
        char_samples[ch] += cnt
    print(f"  Unique Kanji chars in cjkvi-ids: {len(char_samples):,}")

    for mode in ["raw", "expanded"]:
        for d in [2, 3, 4]:
            ids_to_chars = defaultdict(list)
            leaves = Counter()
            depths = Counter()
            idc_class_cnt = Counter()
            idc_sample_cnt = Counter()
            skel_set = set()
            for ch, s_cnt in char_samples.items():
                if mode == "raw":
                    node = truncate_tree(primary_lookup[ch], max_depth=d)
                else:
                    node = expand_ids_tree(
                        primary_lookup[ch], primary_lookup, max_depth=d, _seen={ch}
                    )
                depths[node.depth()] += 1
                n_ids = node.to_ids()
                ids_to_chars[n_ids].append(ch)
                skel, rads, _ = extract_skeleton_and_radicals(node, max_depth=d)
                skel_set.add(tuple(skel))
                for tok in skel:
                    if tok in IDCS:
                        idc_class_cnt[tok] += 1
                        idc_sample_cnt[tok] += s_cnt
                for lf in rads:
                    leaves[lf] += 1
            coll = [(k, v) for k, v in ids_to_chars.items() if len(v) > 1]
            coll_chars = sum(len(v) for _, v in coll)
            print(
                f"  [{mode:8s}] d={d}: leaves={len(leaves):4d}, unique_skeletons={len(skel_set):4d}, "
                f"coll_groups={len(coll):2d} ({coll_chars} chars, {100*coll_chars/len(char_samples):.2f}%), "
                f"depths={dict(sorted(depths.items()))}"
            )
            if mode == "expanded" and d == 3:
                print("    Colliding pairs (expanded d=3):", coll)
                print("    IDC distribution (class occurrences):", idc_class_cnt.most_common())
                print("    Top 15 radicals (by class count):", leaves.most_common(15))
                singleton_rads = sum(1 for _, c in leaves.items() if c == 1)
                print(
                    f"    Radicals appearing in only 1 kanji class: {singleton_rads} / {len(leaves)}"
                )

                char_rads = {}
                char_skel = {}
                rad_to_chars = defaultdict(set)
                skel_to_chars = defaultdict(set)
                for ch in char_samples:
                    node = expand_ids_tree(
                        primary_lookup[ch], primary_lookup, max_depth=3, _seen={ch}
                    )
                    skel, rads, _ = extract_skeleton_and_radicals(node, max_depth=3)
                    char_rads[ch] = set(rads)
                    char_skel[ch] = tuple(skel)
                    for r in set(rads):
                        rad_to_chars[r].add(ch)
                    skel_to_chars[tuple(skel)].add(ch)

                zs_rad_eligible = [
                    ch
                    for ch in char_samples
                    if all(len(rad_to_chars[r]) >= 2 for r in char_rads[ch])
                ]
                zs_both_eligible = [
                    ch
                    for ch in zs_rad_eligible
                    if len(skel_to_chars[char_skel[ch]]) >= 2
                ]
                print(
                    f"    Zero-shot eligible (all radicals shared with >=1 other kanji): "
                    f"{len(zs_rad_eligible):,} / {len(char_samples):,} ({100*len(zs_rad_eligible)/len(char_samples):.1f}%)"
                )
                print(
                    f"    Zero-shot eligible (all radicals AND skeleton shared): "
                    f"{len(zs_both_eligible):,} / {len(char_samples):,} ({100*len(zs_both_eligible)/len(char_samples):.1f}%)"
                )


if __name__ == "__main__":
    main()
