"""IDS tree parsing, recursive expansion, depth-3 normalization, 40-slot encoding, and matching."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set, Tuple

BINARY_IDCS: Tuple[str, ...] = (
    "\u2ff0",  # ⿰ Left to Right
    "\u2ff1",  # ⿱ Above to Below
    "\u2ff4",  # ⿴ Full Surround
    "\u2ff5",  # ⿵ Surround from Above
    "\u2ff6",  # ⿶ Surround from Below
    "\u2ff7",  # ⿷ Surround from Left
    "\u2ff8",  # ⿸ Surround from Upper Left
    "\u2ff9",  # ⿹ Surround from Upper Right
    "\u2ffa",  # ⿺ Surround from Lower Left
    "\u2ffb",  # ⿻ Overlaid
)
TERNARY_IDCS: Tuple[str, ...] = (
    "\u2ff2",  # ⿲ Left to Middle and Right
    "\u2ff3",  # ⿳ Above to Middle and Below
)
IDCS: Tuple[str, ...] = (
    "\u2ff0",
    "\u2ff1",
    "\u2ff2",
    "\u2ff3",
    "\u2ff4",
    "\u2ff5",
    "\u2ff6",
    "\u2ff7",
    "\u2ff8",
    "\u2ff9",
    "\u2ffa",
    "\u2ffb",
)
IDC_ARITY: Dict[str, int] = {
    **{c: 2 for c in BINARY_IDCS},
    **{c: 3 for c in TERNARY_IDCS},
}

BLANK_TOKEN = "<BLANK>"
EMPTY_TOKEN = "<EMPTY>"

# Complete ternary tree up to depth 3: 1 + 3 + 9 + 27 = 40 slots.
MAX_DEPTH = 3
MAX_SLOTS = sum(3**d for d in range(MAX_DEPTH + 1))

_ENTITY_RE = re.compile(r"&[^;\s]+;|.")


@dataclass
class IDSNode:
    """Node in an IDS syntax tree."""

    token: str
    children: List["IDSNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def to_ids(self) -> str:
        if self.is_leaf:
            return self.token
        return self.token + "".join(child.to_ids() for child in self.children)

    def depth(self) -> int:
        if self.is_leaf:
            return 0
        return 1 + max(child.depth() for child in self.children)


def tokenize_ids(ids_str: str) -> List[str]:
    """Tokenize an IDS string, keeping &CDP-xxxx; entities intact."""
    return _ENTITY_RE.findall(ids_str.strip())


def parse_ids(ids_str: str) -> IDSNode:
    """Parse a prefix-notation IDS string into an IDSNode tree."""
    tokens = tokenize_ids(ids_str)
    if not tokens:
        raise ValueError("Empty IDS string")

    def _parse(pos: int) -> Tuple[IDSNode, int]:
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of IDS string: {ids_str!r}")
        tok = tokens[pos]
        arity = IDC_ARITY.get(tok, 0)
        if arity == 0:
            return IDSNode(token=tok), pos + 1
        children: List[IDSNode] = []
        next_pos = pos + 1
        for _ in range(arity):
            child, next_pos = _parse(next_pos)
            children.append(child)
        return IDSNode(token=tok, children=children), next_pos

    root, consumed = _parse(0)
    if consumed != len(tokens):
        raise ValueError(
            f"Trailing tokens in IDS string {ids_str!r}: {tokens[consumed:]}"
        )
    return root


def truncate_tree(node: IDSNode, max_depth: int = MAX_DEPTH) -> IDSNode:
    """Truncate an IDS tree so its depth is at most max_depth.

    Any subtree rooted at depth == max_depth is collapsed into a single leaf
    whose token is its serialized IDS string (representing a compound radical).
    """
    if node.is_leaf:
        return IDSNode(token=node.token)
    if max_depth <= 0:
        return IDSNode(token=node.to_ids())
    return IDSNode(
        token=node.token,
        children=[truncate_tree(child, max_depth - 1) for child in node.children],
    )


def expand_ids_tree(
    node: IDSNode,
    lookup: Dict[str, IDSNode],
    max_depth: int = MAX_DEPTH,
    _cur_depth: int = 0,
    _seen: Optional[Set[str]] = None,
) -> IDSNode:
    """Recursively expand shallow cjkvi-ids leaf components up to max_depth."""
    seen = set(_seen) if _seen is not None else set()
    if _cur_depth >= max_depth:
        return IDSNode(token=node.to_ids())
    if node.is_leaf:
        tok = node.token
        if tok in lookup and tok not in seen:
            sub = lookup[tok]
            if not sub.is_leaf:
                return expand_ids_tree(
                    sub,
                    lookup,
                    max_depth=max_depth,
                    _cur_depth=_cur_depth,
                    _seen=seen | {tok},
                )
        return IDSNode(token=tok)
    return IDSNode(
        token=node.token,
        children=[
            expand_ids_tree(
                child,
                lookup,
                max_depth=max_depth,
                _cur_depth=_cur_depth + 1,
                _seen=seen,
            )
            for child in node.children
        ],
    )


def slot_depth(slot_idx: int) -> int:
    """Return depth (0..3) of a slot in the complete ternary tree."""
    if slot_idx == 0:
        return 0
    if slot_idx <= 3:
        return 1
    if slot_idx <= 12:
        return 2
    if slot_idx < MAX_SLOTS:
        return 3
    raise ValueError(f"Slot index out of range: {slot_idx}")


def child_slot(parent_idx: int, child_order: int) -> int:
    """Return the child slot index (child_order in {0, 1, 2})."""
    return 3 * parent_idx + 1 + child_order


def encode_skeleton_to_slots(node: IDSNode, max_depth: int = MAX_DEPTH) -> List[str]:
    """Encode a depth<=max_depth IDSNode tree into fixed ternary-tree slots."""
    num_slots = sum(3**d for d in range(max_depth + 1))
    slots = [EMPTY_TOKEN] * num_slots

    def _fill(curr: IDSNode, idx: int, depth: int) -> None:
        if curr.is_leaf or depth == max_depth:
            slots[idx] = BLANK_TOKEN
            return
        slots[idx] = curr.token
        for k, child in enumerate(curr.children):
            _fill(child, child_slot(idx, k), depth + 1)

    _fill(node, 0, 0)
    return slots


def extract_skeleton_and_radicals(
    node: IDSNode, max_depth: int = MAX_DEPTH
) -> Tuple[List[str], List[str], List[int]]:
    """Extract prefix-order skeleton tokens, ordered radicals, and blank slot IDs."""
    truncated = truncate_tree(node, max_depth=max_depth)
    skeleton_tokens: List[str] = []
    radical_tokens: List[str] = []
    blank_slot_ids: List[int] = []

    def _walk(curr: IDSNode, idx: int) -> None:
        if curr.is_leaf:
            skeleton_tokens.append(BLANK_TOKEN)
            radical_tokens.append(curr.token)
            blank_slot_ids.append(idx)
            return
        skeleton_tokens.append(curr.token)
        for k, child in enumerate(curr.children):
            _walk(child, child_slot(idx, k))

    _walk(truncated, 0)
    return skeleton_tokens, radical_tokens, blank_slot_ids


def decode_slots_to_skeleton(
    slots: Sequence[str], max_depth: int = MAX_DEPTH
) -> Tuple[List[str], List[int]]:
    """Decode fixed ternary-tree slots into prefix-order skeleton and blank slot IDs."""
    skeleton_tokens: List[str] = []
    blank_slot_ids: List[int] = []

    def _walk(idx: int, depth: int) -> None:
        tok = slots[idx]
        if tok == BLANK_TOKEN or depth == max_depth or tok not in IDC_ARITY:
            skeleton_tokens.append(BLANK_TOKEN)
            blank_slot_ids.append(idx)
            return
        skeleton_tokens.append(tok)
        arity = IDC_ARITY[tok]
        for k in range(arity):
            _walk(child_slot(idx, k), depth + 1)

    _walk(0, 0)
    return skeleton_tokens, blank_slot_ids


def fill_skeleton_with_radicals(
    skeleton_tokens: Sequence[str], radicals: Sequence[str]
) -> str:
    """Substitute BLANK_TOKEN slots in a skeleton with predicted radicals."""
    out: List[str] = []
    rad_idx = 0
    for tok in skeleton_tokens:
        if tok == BLANK_TOKEN:
            if rad_idx >= len(radicals):
                raise ValueError("Not enough radicals to fill skeleton blanks")
            out.append(radicals[rad_idx])
            rad_idx += 1
        else:
            out.append(tok)
    if rad_idx != len(radicals):
        raise ValueError("Extra radicals left after filling skeleton blanks")
    return "".join(out)


def repair_slot_predictions(
    slot_logits: Sequence[Sequence[float]],
    id_to_token: Sequence[str],
    max_depth: int = MAX_DEPTH,
) -> List[str]:
    """Decode Stage-1 per-slot logits into a guaranteed-valid ternary tree."""
    num_slots = sum(3**d for d in range(max_depth + 1))
    repaired = [EMPTY_TOKEN] * num_slots
    token_to_id = {tok: i for i, tok in enumerate(id_to_token)}
    empty_id = token_to_id[EMPTY_TOKEN]

    def _best_non_empty(logits: Sequence[float]) -> str:
        best_i = max(
            (i for i in range(len(logits)) if i != empty_id),
            key=lambda i: logits[i],
        )
        return id_to_token[best_i]

    def _assign(idx: int, depth: int) -> None:
        if depth == max_depth:
            repaired[idx] = BLANK_TOKEN
            return
        tok = _best_non_empty(slot_logits[idx])
        if tok == BLANK_TOKEN:
            repaired[idx] = BLANK_TOKEN
            return
        repaired[idx] = tok
        arity = IDC_ARITY[tok]
        for k in range(arity):
            _assign(child_slot(idx, k), depth + 1)

    _assign(0, 0)
    return repaired


def levenshtein_distance(a: Sequence[str], b: Sequence[str], max_dist: Optional[int] = None) -> int:
    """Compute token-level Levenshtein edit distance with optional early-exit bound."""
    if len(a) < len(b):
        a, b = b, a
    if max_dist is not None and (len(a) - len(b)) > max_dist:
        return max_dist + 1
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, tok_b in enumerate(b, start=1):
            cost = 0 if tok_a == tok_b else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


class IDSMatcher:
    """Map generated IDS strings to target character classes with O(1) skeleton index and cached fallback."""

    def __init__(self, char_to_ids: Dict[str, List[str]], max_depth: int = MAX_DEPTH) -> None:
        self.char_to_ids = char_to_ids
        self.max_depth = max_depth
        self.ids_to_chars: Dict[str, List[str]] = {}
        self._tokenized_entries: List[Tuple[str, Tuple[str, ...]]] = []
        self._skeleton_to_radicals: Dict[Tuple[str, ...], List[Tuple[str, ...]]] = {}

        for ch, ids_list in char_to_ids.items():
            for ids_str in ids_list:
                self.ids_to_chars.setdefault(ids_str, []).append(ch)
                self._tokenized_entries.append((ch, tuple(tokenize_ids(ids_str))))

        # Pre-index skeleton -> valid radical tuples once for O(1) Trie lookup during inference
        for ids_str in self.ids_to_chars:
            try:
                node = truncate_tree(parse_ids(ids_str), max_depth=max_depth)
            except ValueError:
                continue
            skel, rads, _ = extract_skeleton_and_radicals(node, max_depth=max_depth)
            self._skeleton_to_radicals.setdefault(tuple(skel), []).append(tuple(rads))

        # Instance-scoped LRU cache for repeated predicted IDS strings
        self._match_cached = lru_cache(maxsize=16384)(self._match_uncached)

    def match(self, pred_ids: str, top_k: int = 5) -> List[Tuple[str, int]]:
        """Return up to top_k (character, edit_distance) candidates."""
        return list(self._match_cached(pred_ids, top_k))

    def _match_uncached(self, pred_ids: str, top_k: int) -> Tuple[Tuple[str, int], ...]:
        if pred_ids in self.ids_to_chars:
            exact = [(ch, 0) for ch in self.ids_to_chars[pred_ids]]
            if len(exact) >= top_k:
                return tuple(exact[:top_k])

        pred_tokens = tuple(tokenize_ids(pred_ids))
        pred_len = len(pred_tokens)
        best_per_char: Dict[str, int] = {}

        # Maintain an upper bound once we have top_k candidates to prune distant entries
        bound: Optional[int] = None
        for ch, ref_tokens in self._tokenized_entries:
            if bound is not None and abs(pred_len - len(ref_tokens)) > bound:
                continue
            dist = levenshtein_distance(pred_tokens, ref_tokens, max_dist=bound)
            if bound is not None and dist > bound:
                continue
            prev_best = best_per_char.get(ch)
            if prev_best is None or dist < prev_best:
                best_per_char[ch] = dist
                if len(best_per_char) >= top_k:
                    # Tighten bound lazily when bucket grows
                    if bound is None or dist < bound:
                        top_dists = sorted(best_per_char.values())[:top_k]
                        bound = top_dists[-1]

        ranked = sorted(best_per_char.items(), key=lambda x: (x[1], x[0]))
        return tuple(ranked[:top_k])

    def allowed_radicals_for_skeleton(
        self, skeleton_tokens: Sequence[str]
    ) -> List[Tuple[str, ...]]:
        """O(1) lookup of all valid radical tuples in the dictionary matching a skeleton."""
        return self._skeleton_to_radicals.get(tuple(skeleton_tokens), [])
