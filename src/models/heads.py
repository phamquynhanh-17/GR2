"""
Classification heads for Japanese MDD.

CTCPhonemeHead  – linear projection producing per-frame phoneme logits + CTC loss.
GOPScoringHead  – Goodness-of-Pronunciation scoring and MDD label classification.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ======================================================================
# CTC Phoneme Classification Head
# ======================================================================


class CTCPhonemeHead(nn.Module):
    """Linear CTC classification head.

    Projects encoder hidden states to per-frame phoneme logits and provides a
    convenience method for computing the CTC loss.

    Args:
        hidden_dim: Dimensionality of the encoder hidden states (e.g. 1024).
        num_phonemes: Size of the phoneme vocabulary **including** the CTC
            blank token (index 1 by default in :class:`JapanesePhonemeSet`).
        dropout: Dropout probability applied before the projection.
        blank_id: Index of the CTC blank label.  Defaults to ``1``.
        ctc_reduction: Reduction mode for :class:`torch.nn.CTCLoss`
            (``"mean"`` | ``"sum"`` | ``"none"``).
        ctc_zero_infinity: If ``True``, zero out infinite losses (useful
            when input lengths are shorter than target lengths).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_phonemes: int,
        dropout: float = 0.1,
        blank_id: int = 1,
        ctc_reduction: str = "mean",
        ctc_zero_infinity: bool = True,
    ) -> None:
        super().__init__()
        self.num_phonemes = num_phonemes
        self.blank_id = blank_id

        self.dropout = nn.Dropout(p=dropout)
        self.projection = nn.Linear(hidden_dim, num_phonemes)

        self.ctc_loss_fn = nn.CTCLoss(
            blank=blank_id,
            reduction=ctc_reduction,
            zero_infinity=ctc_zero_infinity,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project hidden states to phoneme logits.

        Args:
            hidden_states: Tensor of shape ``(B, T, D)`` from the encoder.

        Returns:
            Logits of shape ``(B, T, num_phonemes)``.
        """
        hidden_states = self.dropout(hidden_states)
        logits: torch.Tensor = self.projection(hidden_states)
        return logits

    # ------------------------------------------------------------------
    # CTC loss
    # ------------------------------------------------------------------

    def compute_ctc_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the CTC loss.

        Args:
            logits: ``(B, T, num_phonemes)`` — raw (un-softmaxed) logits.
            targets: ``(B, S)`` — target phoneme-id sequences (padded).
            input_lengths: ``(B,)`` — number of valid frames per sample.
            target_lengths: ``(B,)`` — length of each target sequence.

        Returns:
            Scalar CTC loss tensor.
        """
        # CTC loss expects log-probabilities in (T, B, C) layout.
        log_probs = F.log_softmax(logits, dim=-1)  # (B, T, C)
        log_probs = log_probs.transpose(0, 1)  # (T, B, C)

        # Flatten targets to a 1-D tensor as required by CTCLoss.
        flat_targets = self._flatten_targets(targets, target_lengths)

        loss: torch.Tensor = self.ctc_loss_fn(
            log_probs,
            flat_targets,
            input_lengths,
            target_lengths,
        )
        return loss

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _flatten_targets(
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Flatten padded targets to a contiguous 1-D tensor.

        ``CTCLoss`` accepts either a 2-D padded tensor **or** a 1-D
        concatenation.  Using the 1-D form avoids issues with padding values
        leaking into the loss computation.
        """
        flat_parts: list[torch.Tensor] = []
        for i, length in enumerate(target_lengths):
            flat_parts.append(targets[i, : int(length.item())])
        if not flat_parts:
            return targets.new_zeros((0,), dtype=torch.long)
        return torch.cat(flat_parts)


# ======================================================================
# Goodness-of-Pronunciation Scoring Head
# ======================================================================


class GOPScoringHead(nn.Module):
    """Goodness-of-Pronunciation (GOP) scoring head.

    Given CTC logits and canonical (expected) phoneme sequences, this module
    computes per-phoneme GOP scores and classifies each phoneme as correctly
    or incorrectly pronounced.

    The GOP score for a canonical phoneme *p* observed over frames *t₁ … t₂*
    is defined as:

        GOP(p) = (1 / dur) Σ_{t=t₁}^{t₂} [ log P(p | oₜ) − max_{q≠p} log P(q | oₜ) ]

    where ``dur = t₂ − t₁ + 1`` is the phoneme duration in frames.

    A higher (less negative) GOP score indicates better pronunciation.

    Args:
        num_phonemes: Vocabulary size **including** blank.
        blank_id: CTC blank label index. Defaults to ``1``.
    """

    def __init__(
        self,
        num_phonemes: int,
        blank_id: int = 1,
    ) -> None:
        super().__init__()
        self.num_phonemes = num_phonemes
        self.blank_id = blank_id

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        logits: torch.Tensor,
        canonical_phoneme_ids: list[list[int]],
        input_lengths: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Compute GOP scores for every phoneme in each utterance.

        Aligns canonical phonemes to acoustic frames via CTC Viterbi forced
        alignment, falling back cleanly to uniform segmentation on ultra-short
        or degenerate inputs. Numerical sanitization prevents ``NaN``/``Inf``
        under mixed precision.

        Args:
            logits: ``(B, T, C)`` raw logits from the CTC head.
            canonical_phoneme_ids: List of length ``B``, each element a list
                of integer phoneme ids forming the canonical transcription.
            input_lengths: ``(B,)`` number of valid frames per utterance.

        Returns:
            A list of ``B`` tensors, each of shape ``(num_canonical_phonemes,)``
            containing finite float32 GOP scores for every canonical phoneme.
        """
        log_posteriors = F.log_softmax(logits.float(), dim=-1)  # (B, T, C)
        log_posteriors = torch.nan_to_num(
            log_posteriors, nan=-100.0, neginf=-100.0, posinf=0.0
        )

        batch_gop_scores: list[torch.Tensor] = []
        batch_size = logits.size(0)

        for b in range(batch_size):
            seq_len = min(int(input_lengths[b].item()), log_posteriors.size(1))
            phoneme_ids = canonical_phoneme_ids[b]
            num_phonemes_in_seq = len(phoneme_ids)

            if num_phonemes_in_seq == 0:
                batch_gop_scores.append(
                    torch.zeros(0, device=logits.device, dtype=torch.float32)
                )
                continue

            if seq_len <= 0:
                batch_gop_scores.append(
                    torch.full(
                        (num_phonemes_in_seq,),
                        -100.0,
                        device=logits.device,
                        dtype=torch.float32,
                    )
                )
                continue

            frame_log_post = log_posteriors[b, :seq_len, :]  # (T, C)
            boundaries = self._ctc_viterbi_align(
                frame_log_post, phoneme_ids, self.blank_id
            )
            gop_scores = self._compute_gop_for_segments(
                frame_log_post, phoneme_ids, boundaries
            )
            batch_gop_scores.append(gop_scores)

        return batch_gop_scores

    # ------------------------------------------------------------------
    # MDD classification
    # ------------------------------------------------------------------

    def classify_pronunciation(
        self,
        gop_scores: torch.Tensor,
        threshold: float = -5.0,
    ) -> list[str]:
        """Classify each phoneme as *correct* or *incorrect* based on GOP.

        Args:
            gop_scores: 1-D tensor of GOP scores (one per canonical phoneme).
            threshold: GOP threshold below which a phoneme is classified as
                *incorrect* (mispronounced).  Typical values are in
                ``[-10, -2]``.

        Returns:
            List of MDD labels (``"correct"`` / ``"incorrect"``).
        """
        labels: list[str] = []
        for score in gop_scores.tolist():
            labels.append("correct" if score >= threshold else "incorrect")
        return labels

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _uniform_segment(
        num_frames: int,
        num_segments: int,
    ) -> list[tuple[int, int]]:
        """Partition *num_frames* into *num_segments* valid inclusive spans."""
        if num_segments <= 0 or num_frames <= 0:
            return []

        if num_frames < num_segments:
            return [
                (
                    min(int(i * num_frames / num_segments), num_frames - 1),
                    min(int(i * num_frames / num_segments), num_frames - 1),
                )
                for i in range(num_segments)
            ]

        boundaries: list[tuple[int, int]] = []
        base_len = num_frames // num_segments
        remainder = num_frames % num_segments
        start = 0
        for i in range(num_segments):
            # Distribute the remainder frames among the first segments.
            seg_len = base_len + (1 if i < remainder else 0)
            end = min(start + seg_len - 1, num_frames - 1)
            boundaries.append((start, end))
            start = end + 1
        return boundaries

    @classmethod
    def _ctc_viterbi_align(
        cls,
        frame_log_post: torch.Tensor,
        phoneme_ids: list[int],
        blank_id: int,
    ) -> list[tuple[int, int]]:
        """Force-align canonical phonemes to frames via CTC Viterbi decoding."""
        num_frames, num_classes = frame_log_post.shape
        num_phonemes = len(phoneme_ids)
        if num_phonemes == 0 or num_frames == 0:
            return []

        # Minimum frames needed when consecutive identical phonemes require a blank between them.
        min_frames = num_phonemes + sum(
            1 for i in range(1, num_phonemes) if phoneme_ids[i] == phoneme_ids[i - 1]
        )
        if num_frames < min_frames:
            return cls._uniform_segment(num_frames, num_phonemes)

        clamped_ids = [
            pid if 0 <= pid < num_classes else blank_id for pid in phoneme_ids
        ]
        # Extended CTC sequence: [blank, p0, blank, p1, ..., p_{S-1}, blank]
        ext_len = 2 * num_phonemes + 1
        ext = [blank_id] * ext_len
        for k, pid in enumerate(clamped_ids):
            ext[2 * k + 1] = pid

        ext_tensor = torch.tensor(ext, dtype=torch.long)
        emit = (
            frame_log_post[:, ext_tensor].detach().to(device="cpu", dtype=torch.float32)
        )  # (T, L)

        # Transition skip over blank is valid for phoneme states whose label differs from previous phoneme.
        can_skip = torch.zeros(ext_len, dtype=torch.bool)
        for s in range(3, ext_len, 2):
            if ext[s] != ext[s - 2]:
                can_skip[s] = True

        neg_inf = float("-inf")
        dp = torch.full((ext_len,), neg_inf, dtype=torch.float32)
        dp[0] = emit[0, 0]
        dp[1] = emit[0, 1]

        backpointers = torch.zeros((num_frames, ext_len), dtype=torch.int8)
        one_neg = torch.tensor([neg_inf], dtype=torch.float32)
        two_neg = torch.tensor([neg_inf, neg_inf], dtype=torch.float32)

        for t in range(1, num_frames):
            c0 = dp
            c1 = torch.cat((one_neg, dp[:-1]))
            c2_raw = torch.cat((two_neg, dp[:-2]))
            c2 = torch.where(can_skip, c2_raw, one_neg)
            stacked = torch.stack((c0, c1, c2), dim=0)  # (3, L)
            best_vals, best_choice = stacked.max(dim=0)
            dp = best_vals + emit[t]
            backpointers[t] = best_choice.to(dtype=torch.int8)

        end_state = ext_len - 1 if dp[ext_len - 1] >= dp[ext_len - 2] else ext_len - 2
        if not torch.isfinite(dp[end_state]):
            return cls._uniform_segment(num_frames, num_phonemes)

        # Backtrack optimal state sequence.
        path = [0] * num_frames
        cur = end_state
        for t in range(num_frames - 1, -1, -1):
            path[t] = cur
            if t > 0:
                cur = cur - int(backpointers[t, cur].item())

        first_frame = [-1] * ext_len
        last_frame = [-1] * ext_len
        for t, s in enumerate(path):
            if first_frame[s] == -1:
                first_frame[s] = t
            last_frame[s] = t

        boundaries: list[tuple[int, int]] = []
        for k in range(num_phonemes):
            state_idx = 2 * k + 1
            t_start = first_frame[state_idx]
            t_end = last_frame[state_idx]
            if t_start < 0 or t_end < t_start:
                return cls._uniform_segment(num_frames, num_phonemes)
            boundaries.append((t_start, t_end))
        return boundaries

    def _compute_gop_for_segments(
        self,
        frame_log_posteriors: torch.Tensor,
        phoneme_ids: list[int],
        boundaries: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Compute duration-normalised GOP scores for aligned segments.

        Args:
            frame_log_posteriors: ``(T, C)`` log-posterior matrix.
            phoneme_ids: Canonical phoneme id for each segment.
            boundaries: ``(start, end)`` inclusive frame boundaries per segment.

        Returns:
            Tensor of shape ``(num_segments,)`` with finite GOP scores.
        """
        device = frame_log_posteriors.device
        dtype = frame_log_posteriors.dtype
        num_frames = frame_log_posteriors.size(0)
        scores: list[torch.Tensor] = []

        for pid, (t_start, t_end) in zip(phoneme_ids, boundaries):
            t_start = max(0, min(t_start, num_frames - 1))
            t_end = max(t_start, min(t_end, num_frames - 1))
            duration = t_end - t_start + 1

            # Slice the relevant frames.
            segment_log_post = frame_log_posteriors[t_start : t_end + 1, :]  # (dur, C)

            # log P(p | o_t) for the canonical phoneme.
            log_p_canonical = segment_log_post[:, pid]  # (dur,)

            # max_{q != p} log P(q | o_t):
            # Mask out the canonical phoneme column with -inf, then take max.
            masked = segment_log_post.clone()
            masked[:, pid] = float("-inf")
            log_p_best_other, _ = masked.max(dim=-1)  # (dur,)

            # Per-frame GOP and average over duration.
            per_frame_gop = log_p_canonical - log_p_best_other  # (dur,)
            gop = torch.nan_to_num(
                per_frame_gop.sum() / duration,
                nan=-100.0,
                neginf=-100.0,
                posinf=100.0,
            )
            scores.append(gop)

        return torch.stack(scores) if scores else torch.zeros(0, device=device, dtype=dtype)
