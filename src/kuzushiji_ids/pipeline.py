"""End-to-end 2-stage inference pipeline: Image -> Structure -> Radicals -> Character."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .ids_tree import (
    IDCS,
    IDSMatcher,
    MAX_DEPTH,
    decode_slots_to_skeleton,
    fill_skeleton_with_radicals,
)
from .models import RadicalARViT, StructureViT
from .vocab import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SEP_TOKEN, UNK_TOKEN, Vocabulary

_NON_RADICAL_SPECIALS = {PAD_TOKEN, BOS_TOKEN, SEP_TOKEN, EOS_TOKEN, UNK_TOKEN, "<BLANK>", *IDCS}


@dataclass
class PredictionResult:
    """Structured output for a single Kuzushiji character image."""

    skeleton_tokens: List[str]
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
        use_trie_constraint: bool = True,
        beam_size: int = 4,
    ) -> None:
        self.stage1 = stage1_model.eval()
        self.stage2 = stage2_model.eval()
        self.structure_vocab = structure_vocab
        self.stage2_vocab = stage2_vocab
        self.matcher = matcher
        self.max_depth = max_depth
        self.use_trie_constraint = use_trie_constraint
        self.beam_size = beam_size

        self.allowed_radical_ids = [
            i
            for i, tok in enumerate(stage2_vocab.tokens)
            if tok not in _NON_RADICAL_SPECIALS
        ]

    @torch.no_grad()
    def predict_single(self, image: torch.Tensor, top_k: int = 5) -> PredictionResult:
        """Run end-to-end prediction on a single (1, C, 128, 128) tensor."""
        if image.dim() == 3:
            image = image.unsqueeze(0)

        # Stage 1: Predict valid 40-slot structure tree in parallel
        valid_slots = self.stage1.predict_valid_slots(
            image, self.structure_vocab.tokens, max_depth=self.max_depth
        )[0]
        skeleton_tokens, blank_slot_ids = decode_slots_to_skeleton(
            valid_slots, max_depth=self.max_depth
        )

        # Optional dictionary-constrained sequences for Trie beam search
        valid_sequences: Optional[List[List[int]]] = None
        if self.use_trie_constraint:
            rad_tuples = self.matcher.allowed_radicals_for_skeleton(skeleton_tokens)
            encoded_seqs: List[List[int]] = []
            for r_tuple in rad_tuples:
                if all(r in self.stage2_vocab.token_to_id for r in r_tuple):
                    encoded_seqs.append(
                        [self.stage2_vocab.token_to_id[r] for r in r_tuple]
                    )
            if encoded_seqs:
                valid_sequences = encoded_seqs

        # Stage 2: Autoregressively decode radicals conditioned on structure skeleton
        prefix_ids = self.stage2_vocab.encode([BOS_TOKEN, *skeleton_tokens, SEP_TOKEN])
        beams = self.stage2.generate_radicals(
            image=image,
            prefix_ids=prefix_ids,
            blank_slot_ids=blank_slot_ids,
            allowed_radical_ids=self.allowed_radical_ids,
            valid_sequences=valid_sequences,
            beam_size=self.beam_size,
        )

        if beams:
            best_rad_ids, best_log_prob = beams[0]
            pred_radicals = self.stage2_vocab.decode(best_rad_ids)
        else:
            pred_radicals = [UNK_TOKEN] * len(blank_slot_ids)
            best_log_prob = float("-inf")

        pred_ids = fill_skeleton_with_radicals(skeleton_tokens, pred_radicals)

        # Stage 3: Map IDS string to character class
        candidates = self.matcher.match(pred_ids, top_k=top_k)
        return PredictionResult(
            skeleton_tokens=skeleton_tokens,
            predicted_radicals=pred_radicals,
            predicted_ids=pred_ids,
            candidates=candidates,
            log_prob=best_log_prob,
        )
