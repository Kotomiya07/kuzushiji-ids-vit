"""Unit tests for IDS tree parsing, recursive expansion, depth-3 truncation, 40-slot encoding, and matching."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kuzushiji_ids.ids_tree import (
    BLANK_TOKEN,
    EMPTY_TOKEN,
    IDCS,
    IDSMatcher,
    MAX_SLOTS,
    decode_slots_to_skeleton,
    encode_skeleton_to_slots,
    expand_ids_tree,
    extract_skeleton_and_radicals,
    fill_skeleton_with_radicals,
    parse_ids,
    repair_slot_predictions,
    truncate_tree,
)
from kuzushiji_ids.vocab import build_stage2_vocab, build_structure_vocab


class TestIDSTree(unittest.TestCase):
    def test_parse_and_roundtrip_with_cdp_entity(self) -> None:
        ids = "⿰亻⿱日&CDP-8C66;"
        node = parse_ids(ids)
        self.assertEqual(node.to_ids(), ids)
        self.assertEqual(node.depth(), 2)

    def test_depth3_truncation(self) -> None:
        # Depth 4 tree: ⿰(木, ⿱(艹, ⿰(日, ⿰(月, 火))))
        deep_ids = "⿰木⿱艹⿰日⿰月火"
        node = parse_ids(deep_ids)
        self.assertEqual(node.depth(), 4)

        trunc = truncate_tree(node, max_depth=3)
        self.assertEqual(trunc.depth(), 3)
        skel, rads, blanks = extract_skeleton_and_radicals(trunc, max_depth=3)
        self.assertEqual(
            skel, ["⿰", BLANK_TOKEN, "⿱", BLANK_TOKEN, "⿰", BLANK_TOKEN, BLANK_TOKEN]
        )
        self.assertEqual(rads, ["木", "艹", "日", "⿰月火"])
        self.assertEqual(len(blanks), 4)
        self.assertEqual(fill_skeleton_with_radicals(skel, rads), deep_ids)

    def test_recursive_expansion_respects_max_depth_and_cycles(self) -> None:
        lookup = {
            "語": parse_ids("⿰言吾"),
            "吾": parse_ids("⿱五口"),
            "五": parse_ids("⿱一𫝀"),
            "A": parse_ids("⿰AB"),  # self-referential cycle guard test
        }
        expanded_d3 = expand_ids_tree(lookup["語"], lookup, max_depth=3, _seen={"語"})
        self.assertEqual(expanded_d3.to_ids(), "⿰言⿱⿱一𫝀口")
        self.assertLessEqual(expanded_d3.depth(), 3)

        expanded_d2 = expand_ids_tree(lookup["語"], lookup, max_depth=2, _seen={"語"})
        self.assertEqual(expanded_d2.to_ids(), "⿰言⿱五口")
        self.assertLessEqual(expanded_d2.depth(), 2)

        # Cycle should terminate without RecursionError
        cyc = expand_ids_tree(lookup["A"], lookup, max_depth=3, _seen={"A"})
        self.assertEqual(cyc.to_ids(), "⿰AB")

    def test_40_slot_encode_decode_roundtrip(self) -> None:
        for ids in ["木", "⿰日月", "⿲彳圭亍", "⿰亻⿱田心"]:
            node = truncate_tree(parse_ids(ids), max_depth=3)
            slots = encode_skeleton_to_slots(node, max_depth=3)
            self.assertEqual(len(slots), MAX_SLOTS)
            skel_from_slots, blanks_from_slots = decode_slots_to_skeleton(
                slots, max_depth=3
            )
            skel_direct, _, blanks_direct = extract_skeleton_and_radicals(
                node, max_depth=3
            )
            self.assertEqual(skel_from_slots, skel_direct)
            self.assertEqual(blanks_from_slots, blanks_direct)

    def test_repair_slot_predictions_enforces_valid_tree(self) -> None:
        vocab = build_structure_vocab()
        num_classes = len(vocab)
        # Adversarial logits: every slot prefers ⿰ (even at depth 3 and unused 3rd child)
        logits = [[0.0] * num_classes for _ in range(MAX_SLOTS)]
        lr_id = vocab.token_to_id["⿰"]
        for i in range(MAX_SLOTS):
            logits[i][lr_id] = 10.0

        repaired = repair_slot_predictions(logits, vocab.tokens, max_depth=3)
        # Root is ⿰ (arity 2), so child 2 (slot 3) must be EMPTY_TOKEN
        self.assertEqual(repaired[0], "⿰")
        self.assertEqual(repaired[3], EMPTY_TOKEN)
        # All active depth-3 slots must be forced to BLANK_TOKEN
        _, blanks = decode_slots_to_skeleton(repaired, max_depth=3)
        self.assertEqual(len(blanks), 8)  # 2^3 leaves
        self.assertTrue(all(repaired[b] == BLANK_TOKEN for b in blanks))

    def test_matcher_and_vocab(self) -> None:
        char_to_ids = {
            "明": ["⿰日月"],
            "時": ["⿰日寺"],
            "街": ["⿲彳圭亍"],
        }
        matcher = IDSMatcher(char_to_ids)
        self.assertEqual(matcher.match("⿰日月", top_k=1)[0], ("明", 0))
        # Unique edit-distance-1 fallback
        self.assertEqual(matcher.match("⿲彳土亍", top_k=1)[0], ("街", 1))
        allowed = matcher.allowed_radicals_for_skeleton(["⿰", BLANK_TOKEN, BLANK_TOKEN])
        self.assertIn(("日", "月"), allowed)
        self.assertIn(("日", "寺"), allowed)

        s2_vocab = build_stage2_vocab(["⿰日月", "⿰日寺", "⿲彳圭亍"])
        for idc in IDCS:
            self.assertIn(idc, s2_vocab.token_to_id)
        self.assertIn("月", s2_vocab.token_to_id)


if __name__ == "__main__":
    unittest.main()
