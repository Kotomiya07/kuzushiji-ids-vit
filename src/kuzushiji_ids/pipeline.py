"""End-to-end 2-stage inference pipeline: Image -> Structure -> Radicals -> Character."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .ids_tree import (
    IDCS,
    IDSMatcher,
    MAX_DEPTH,
    decode_slots_to_skeleton,
    encode_skeleton_to_slots,
    fill_skeleton_with_radicals,
    parse_ids,
    truncate_tree,
)
from .models import RadicalARViT, StructureViT
from .train_utils import amp_autocast
from .vocab import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SEP_TOKEN, UNK_TOKEN, Vocabulary

_NON_RADICAL_SPECIALS = {PAD_TOKEN, BOS_TOKEN, SEP_TOKEN, EOS_TOKEN, UNK_TOKEN, "<BLANK>", *IDCS}


@dataclass
class PredictionResult:
    """Structured output for a single Kuzushiji character image."""

    skeleton_tokens: List[str]
    blank_slot_ids: List[int]
    predicted_radicals: List[str]
    predicted_ids: str
    candidates: List[Tuple[str, int]]  # (char, edit_distance)
    log_prob: float

    @property
    def top1_char(self) -> Optional[str]:
        return self.candidates[0][0] if self.candidates else None


class TwoStageIDSPipeline:
    """Combines StructureViT (Stage 1), RadicalARViT (Stage 2), and IDSMatcher (Stage 3)."""

    def __init__(
        self,
        stage1_model: StructureViT,
        stage2_model: RadicalARViT,
        structure_vocab: Vocabulary,
        stage2_vocab: Vocabulary,
        matcher: IDSMatcher,
        max_depth: int = MAX_DEPTH,
        use_grammar_repair: bool = True,
        use_trie_constraint: bool = True,
        beam_size: int = 4,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.stage1 = stage1_model.eval()
        self.stage2 = stage2_model.eval()
        self.structure_vocab = structure_vocab
        self.stage2_vocab = stage2_vocab
        self.matcher = matcher
        self.max_depth = max_depth
        self.use_grammar_repair = use_grammar_repair
        self.use_trie_constraint = use_trie_constraint
        self.beam_size = beam_size
        self.amp_dtype = amp_dtype

        self.allowed_radical_ids = [
            i
            for i, tok in enumerate(stage2_vocab.tokens)
            if tok not in _NON_RADICAL_SPECIALS
        ]
        # Lazy per-skeleton Trie cache so each unique skeleton Trie is built at most once
        self._trie_cache: Dict[Tuple[str, ...], Optional[Dict[Tuple[int, ...], List[int]]]] = {}

    def _get_skeleton_trie(
        self, skeleton_tokens: List[str], num_blanks: int
    ) -> Optional[Dict[Tuple[int, ...], List[int]]]:
        key = tuple(skeleton_tokens)
        if key in self._trie_cache:
            return self._trie_cache[key]
        rad_tuples = self.matcher.allowed_radicals_for_skeleton(skeleton_tokens)
        tmp_trie: Dict[Tuple[int, ...], set[int]] = {}
        tok2id = self.stage2_vocab.token_to_id
        for r_tuple in rad_tuples:
            if len(r_tuple) != num_blanks or not all(r in tok2id for r in r_tuple):
                continue
            seq = [tok2id[r] for r in r_tuple]
            for step in range(num_blanks):
                tmp_trie.setdefault(tuple(seq[:step]), set()).add(seq[step])
        built = {k: sorted(v) for k, v in tmp_trie.items()} if tmp_trie else None
        self._trie_cache[key] = built
        return built

    @torch.inference_mode()
    def predict_single(
        self,
        image: torch.Tensor,
        top_k: int = 5,
        oracle_ids: Optional[str] = None,
    ) -> PredictionResult:
        """Run end-to-end prediction on a single (1, C, 128, 128) tensor."""
        if image.dim() == 3:
            image = image.unsqueeze(0)

        with amp_autocast(image.device, self.amp_dtype):
            if oracle_ids is not None:
                node = truncate_tree(parse_ids(oracle_ids), max_depth=self.max_depth)
                slots = encode_skeleton_to_slots(node, max_depth=self.max_depth)
            elif self.use_grammar_repair:
                slots = self.stage1.predict_valid_slots(
                    image, self.structure_vocab.tokens, max_depth=self.max_depth
                )[0]
            else:
                logits = self.stage1(image)[0]
                raw_ids = logits.argmax(dim=-1).tolist()
                slots = [self.structure_vocab.tokens[i] for i in raw_ids]

            skeleton_tokens, blank_slot_ids = decode_slots_to_skeleton(
                slots, max_depth=self.max_depth
            )

            trie = (
                self._get_skeleton_trie(skeleton_tokens, len(blank_slot_ids))
                if self.use_trie_constraint
                else None
            )

            prefix_ids = self.stage2_vocab.encode([BOS_TOKEN, *skeleton_tokens, SEP_TOKEN])
            beams = self.stage2.generate_radicals(
                image=image,
                prefix_ids=prefix_ids,
                blank_slot_ids=blank_slot_ids,
                allowed_radical_ids=self.allowed_radical_ids,
                trie=trie,
                beam_size=self.beam_size,
            )

        if beams:
            best_rad_ids, best_log_prob = beams[0]
            pred_radicals = self.stage2_vocab.decode(best_rad_ids)
        else:
            pred_radicals = [UNK_TOKEN] * len(blank_slot_ids)
            best_log_prob = float("-inf")

        pred_ids = fill_skeleton_with_radicals(skeleton_tokens, pred_radicals)
        candidates = self.matcher.match(pred_ids, top_k=top_k)
        return PredictionResult(
            skeleton_tokens=skeleton_tokens,
            blank_slot_ids=blank_slot_ids,
            predicted_radicals=pred_radicals,
            predicted_ids=pred_ids,
            candidates=candidates,
            log_prob=best_log_prob,
        )
