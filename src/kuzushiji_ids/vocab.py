"""Vocabulary management for Stage 1 (structure) and Stage 2 (radicals)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .ids_tree import (
    BLANK_TOKEN,
    EMPTY_TOKEN,
    IDCS,
    MAX_DEPTH,
    extract_skeleton_and_radicals,
    parse_ids,
    truncate_tree,
)

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
SEP_TOKEN = "<SEP>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"


@dataclass
class Vocabulary:
    """Bidirectional token <-> id mapping."""

    tokens: List[str]

    def __post_init__(self) -> None:
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, seq: Sequence[str], unk_token: str | None = UNK_TOKEN) -> List[int]:
        ids: List[int] = []
        unk_id = self.token_to_id.get(unk_token) if unk_token is not None else None
        for tok in seq:
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            elif unk_id is not None:
                ids.append(unk_id)
            else:
                raise KeyError(f"Unknown token: {tok!r}")
        return ids

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.tokens[i] for i in ids]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.tokens, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        tokens = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tokens=tokens)


def build_structure_vocab() -> Vocabulary:
    """12 IDCs + <BLANK> + <EMPTY> = 14 classes for Stage 1."""
    return Vocabulary(tokens=[*IDCS, BLANK_TOKEN, EMPTY_TOKEN])


def build_stage2_vocab(ids_strings: Iterable[str], max_depth: int = MAX_DEPTH) -> Vocabulary:
    """Build unified decoder vocabulary for Stage 2.

    Contains special tokens, 12 IDCs, <BLANK>, and all leaf radicals observed
    after truncating IDS trees to max_depth.
    """
    specials = [PAD_TOKEN, BOS_TOKEN, SEP_TOKEN, EOS_TOKEN, UNK_TOKEN, BLANK_TOKEN]
    radicals = set()
    for ids_str in ids_strings:
        node = truncate_tree(parse_ids(ids_str), max_depth=max_depth)
        _, rad_tokens, _ = extract_skeleton_and_radicals(node, max_depth=max_depth)
        radicals.update(rad_tokens)

    ordered_radicals = sorted(r for r in radicals if r not in specials and r not in IDCS)
    return Vocabulary(tokens=[*specials, *IDCS, *ordered_radicals])
