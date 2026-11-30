"""
PronunciationScorer: human-readable pronunciation assessment from raw GOP scores.

Converts frame/phoneme-level Goodness of Pronunciation (GOP) values into
0–100 scores, severity grades (``good`` / ``acceptable`` / ``poor``), error
classifications (``substitution`` / ``deletion`` / ``insertion``), fluency
estimates, and JSON-serializable assessment reports.

This module relies exclusively on the Python standard library so it can run
in lightweight environments without PyTorch installed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence

if TYPE_CHECKING:
    from src.utils.japanese_phonemes import JapanesePhonemeSet

# Tokens treated as empty / missing when aligning predicted vs canonical sequences.
_EMPTY_TOKENS: frozenset[str] = frozenset({"", "<eps>", "<pad>", "<blank>", "-"})


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PhonemeScore:
    """Assessment result for a single canonical phoneme.

    Attributes:
        phoneme: Expected IPA phoneme symbol.
        score: Normalized pronunciation quality score in ``[0.0, 100.0]``.
        is_correct: Whether the phoneme passes the correctness threshold.
        error_type: Diagnosis label (``"substitution"``, ``"deletion"``,
            ``"insertion"``, or ``"mispronunciation"``) when incorrect, else
            ``None``.
        raw_gop: Raw margin GOP log-posterior value.
        severity: Qualitative grade (``"good"``, ``"acceptable"``, or ``"poor"``).
    """

    phoneme: str
    score: float
    is_correct: bool
    error_type: Optional[str] = None
    raw_gop: float = 0.0
    severity: str = "good"


@dataclass
class UtteranceScore:
    """Aggregate pronunciation assessment for a full utterance.

    Attributes:
        overall_score: Overall pronunciation score in ``[0.0, 100.0]``.
        phoneme_scores: List of per-phoneme :class:`PhonemeScore` objects.
        error_details: Structured list of detected pronunciation errors.
        fluency_score: Fluency & consistency score in ``[0.0, 100.0]``.
    """

    overall_score: float
    phoneme_scores: list[PhonemeScore] = field(default_factory=list)
    error_details: list[dict[str, Any]] = field(default_factory=list)
    fluency_score: float = 0.0


# ---------------------------------------------------------------------------
# PronunciationScorer
# ---------------------------------------------------------------------------


class PronunciationScorer:
    """Convert raw GOP scores into structured pronunciation assessments.

    Configurable GOP thresholds govern severity classification:
    - ``gop >= good_threshold``: ``"good"`` (native-like)
    - ``acceptable_threshold <= gop < good_threshold``: ``"acceptable"``
    - ``gop < acceptable_threshold``: ``"poor"`` (flagged as mispronounced)

    Args:
        good_threshold: Minimum GOP score for ``"good"`` severity.
            Defaults to ``-2.0``.
        acceptable_threshold: Minimum GOP score for ``"acceptable"`` severity
            and default correctness cutoff. Defaults to ``-5.0``.
        poor_threshold: Reference lower GOP bound used for severe error
            annotations. Defaults to ``-8.0``.
    """

    def __init__(
        self,
        good_threshold: float = -2.0,
        acceptable_threshold: float = -5.0,
        poor_threshold: float = -8.0,
    ) -> None:
        if good_threshold < acceptable_threshold:
            raise ValueError(
                f"good_threshold ({good_threshold}) must be >= "
                f"acceptable_threshold ({acceptable_threshold})."
            )
        if acceptable_threshold < poor_threshold:
            raise ValueError(
                f"acceptable_threshold ({acceptable_threshold}) must be >= "
                f"poor_threshold ({poor_threshold})."
            )

        self.good_threshold = float(good_threshold)
        self.acceptable_threshold = float(acceptable_threshold)
        self.poor_threshold = float(poor_threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_phoneme(
        self,
        gop_score: float,
        threshold: Optional[float] = None,
        phoneme: str = "",
        predicted_phoneme: Optional[str] = None,
    ) -> PhonemeScore:
        """Score an individual phoneme from its raw GOP value.

        Args:
            gop_score: Raw margin GOP score.
            threshold: Correctness cutoff; defaults to
                ``self.acceptable_threshold``.
            phoneme: Canonical phoneme symbol (optional).
            predicted_phoneme: Predicted phoneme symbol aligned to this
                position (optional, used to determine ``error_type``).

        Returns:
            A :class:`PhonemeScore` instance.
        """
        cutoff = self.acceptable_threshold if threshold is None else float(threshold)
        raw_gop = float(gop_score)
        normalized_score = self._gop_to_score(raw_gop, center=cutoff)
        severity = self._classify_severity(raw_gop)
        is_correct = raw_gop >= cutoff

        error_type: Optional[str] = None
        if not is_correct:
            if predicted_phoneme is not None and phoneme:
                err = self.classify_error(predicted_phoneme, phoneme)
                error_type = "substitution" if err == "correct" else err
            else:
                error_type = "mispronunciation"

        return PhonemeScore(
            phoneme=phoneme,
            score=normalized_score,
            is_correct=is_correct,
            error_type=error_type,
            raw_gop=raw_gop,
            severity=severity,
        )

    def score_utterance(
        self,
        gop_scores: Sequence[float],
        phoneme_ids: Sequence[int],
        phoneme_set: JapanesePhonemeSet,
        predicted_ids: Optional[Sequence[int]] = None,
    ) -> UtteranceScore:
        """Compute an utterance-level assessment from per-phoneme GOP scores.

        Args:
            gop_scores: Sequence of raw GOP scores aligned to *phoneme_ids*.
            phoneme_ids: Canonical phoneme integer IDs.
            phoneme_set: Vocabulary instance providing ``decode``.
            predicted_ids: Optional decoded phoneme IDs for error-type
                diagnosis (substitution / deletion / insertion).

        Returns:
            An :class:`UtteranceScore` dataclass.
        """
        canonical_phonemes = phoneme_set.decode(list(phoneme_ids))

        if len(gop_scores) != len(canonical_phonemes):
            raise ValueError(
                f"Length mismatch: {len(gop_scores)} GOP scores vs "
                f"{len(canonical_phonemes)} phoneme IDs."
            )

        if not gop_scores:
            return UtteranceScore(
                overall_score=0.0,
                phoneme_scores=[],
                error_details=[],
                fluency_score=0.0,
            )

        # Align predicted phonemes to canonical sequence if predictions are provided.
        aligned_preds: list[Optional[str]] = [None] * len(canonical_phonemes)
        extra_insertions: list[dict[str, Any]] = []
        if predicted_ids is not None:
            predicted_phonemes = phoneme_set.decode(list(predicted_ids))
            aligned_preds, extra_insertions = self._align_sequences(
                predicted_phonemes, canonical_phonemes
            )

        phoneme_scores: list[PhonemeScore] = []
        error_details: list[dict[str, Any]] = []

        for idx, (gop, can_ph, pred_ph) in enumerate(
            zip(gop_scores, canonical_phonemes, aligned_preds)
        ):
            ps = self.score_phoneme(
                gop_score=float(gop),
                threshold=self.acceptable_threshold,
                phoneme=can_ph,
                predicted_phoneme=pred_ph,
            )
            phoneme_scores.append(ps)

            if not ps.is_correct:
                error_details.append(
                    {
                        "position": idx,
                        "phoneme": can_ph,
                        "expected": can_ph,
                        "predicted": pred_ph,
                        "score": ps.score,
                        "raw_gop": round(ps.raw_gop, 4),
                        "severity": ps.severity,
                        "error_type": ps.error_type,
                    }
                )

        error_details.extend(extra_insertions)

        # Overall score: mean of normalized per-phoneme scores.
        overall_score = sum(ps.score for ps in phoneme_scores) / len(phoneme_scores)
        overall_score = max(0.0, min(100.0, round(overall_score, 2)))

        # Fluency score: combines correctness ratio and score consistency.
        fluency_score = self._compute_fluency_score(
            phoneme_scores, num_insertions=len(extra_insertions)
        )

        return UtteranceScore(
            overall_score=overall_score,
            phoneme_scores=phoneme_scores,
            error_details=error_details,
            fluency_score=fluency_score,
        )

    def classify_error(
        self,
        predicted_phoneme: Optional[str],
        canonical_phoneme: Optional[str],
    ) -> str:
        """Classify a phoneme-level discrepancy into an MDD error category.

        Args:
            predicted_phoneme: Predicted IPA symbol (or ``None`` / ``""`` /
                ``"<eps>"`` if deleted).
            canonical_phoneme: Expected IPA symbol (or ``None`` / ``""`` /
                ``"<eps>"`` if extra insertion).

        Returns:
            One of ``"correct"``, ``"substitution"``, ``"deletion"``, or
            ``"insertion"``.
        """
        pred_clean = "" if predicted_phoneme is None else predicted_phoneme.strip()
        can_clean = "" if canonical_phoneme is None else canonical_phoneme.strip()

        pred_empty = pred_clean in _EMPTY_TOKENS
        can_empty = can_clean in _EMPTY_TOKENS

        if can_empty and not pred_empty:
            return "insertion"
        if pred_empty and not can_empty:
            return "deletion"
        if pred_clean == can_clean:
            return "correct"
        return "substitution"

    def generate_report(
        self,
        utterance_score: UtteranceScore,
        canonical_text: str = "",
    ) -> dict[str, Any]:
        """Convert an :class:`UtteranceScore` into a JSON-serializable report.

        Args:
            utterance_score: Assessed utterance score object.
            canonical_text: Expected Japanese orthography or reading text.

        Returns:
            A plain Python dictionary suitable for ``json.dumps``.
        """
        num_phonemes = len(utterance_score.phoneme_scores)
        num_correct = sum(1 for ps in utterance_score.phoneme_scores if ps.is_correct)
        accuracy = round(num_correct / num_phonemes, 4) if num_phonemes > 0 else 0.0

        if utterance_score.overall_score >= 80.0:
            overall_grade = "good"
        elif utterance_score.overall_score >= 50.0:
            overall_grade = "acceptable"
        else:
            overall_grade = "poor"

        return {
            "canonical_text": str(canonical_text),
            "overall_score": float(round(utterance_score.overall_score, 2)),
            "fluency_score": float(round(utterance_score.fluency_score, 2)),
            "assessment": overall_grade,
            "num_phonemes": int(num_phonemes),
            "num_correct": int(num_correct),
            "num_errors": int(len(utterance_score.error_details)),
            "accuracy": float(accuracy),
            "thresholds": {
                "good": float(self.good_threshold),
                "acceptable": float(self.acceptable_threshold),
                "poor": float(self.poor_threshold),
            },
            "phoneme_scores": [asdict(ps) for ps in utterance_score.phoneme_scores],
            "error_details": list(utterance_score.error_details),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _classify_severity(self, gop_score: float) -> str:
        """Map a raw GOP score to a qualitative severity label."""
        if gop_score >= self.good_threshold:
            return "good"
        if gop_score >= self.acceptable_threshold:
            return "acceptable"
        return "poor"

    @staticmethod
    def _gop_to_score(gop_score: float, center: float = -5.0) -> float:
        """Map a raw margin GOP score smoothly onto ``[0.0, 100.0]``."""
        exponent = -0.5 * (gop_score - center)
        if exponent > 60.0:
            return 0.0
        if exponent < -60.0:
            return 100.0
        value = 100.0 / (1.0 + math.exp(exponent))
        return max(0.0, min(100.0, round(value, 2)))

    @staticmethod
    def _compute_fluency_score(
        phoneme_scores: list[PhonemeScore],
        num_insertions: int = 0,
    ) -> float:
        """Estimate utterance fluency from correctness ratio and consistency."""
        if not phoneme_scores:
            return 0.0

        n = len(phoneme_scores)
        correct_ratio = sum(1 for ps in phoneme_scores if ps.is_correct) / n
        mean_score = sum(ps.score for ps in phoneme_scores) / n
        variance = sum((ps.score - mean_score) ** 2 for ps in phoneme_scores) / n
        std_dev = math.sqrt(variance)

        # Penalize extra insertions and erratic phoneme quality swings.
        insertion_penalty = min(25.0, (num_insertions / max(n, 1)) * 50.0)
        consistency_component = max(0.0, 100.0 - std_dev)
        fluency = (
            0.55 * (correct_ratio * 100.0)
            + 0.45 * consistency_component
            - insertion_penalty
        )
        return max(0.0, min(100.0, round(fluency, 2)))

    def _align_sequences(
        self,
        predicted: list[str],
        canonical: list[str],
    ) -> tuple[list[Optional[str]], list[dict[str, Any]]]:
        """Levenshtein backtrace aligning *predicted* against *canonical*.

        Returns:
            - ``aligned_preds``: list of length ``len(canonical)`` containing
              the aligned predicted phoneme (or ``"<eps>"`` on deletion).
            - ``insertions``: list of error-detail dicts for inserted phonemes.
        """
        m, n = len(predicted), len(canonical)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if predicted[i - 1] == canonical[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,       # insertion
                    dp[i][j - 1] + 1,       # deletion
                    dp[i - 1][j - 1] + cost # match / substitution
                )

        aligned_preds: list[Optional[str]] = [None] * n
        insertions: list[dict[str, Any]] = []

        i, j = m, n
        while i > 0 or j > 0:
            if (
                i > 0
                and j > 0
                and dp[i][j]
                == dp[i - 1][j - 1] + (0 if predicted[i - 1] == canonical[j - 1] else 1)
            ):
                aligned_preds[j - 1] = predicted[i - 1]
                i -= 1
                j -= 1
            elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
                aligned_preds[j - 1] = "<eps>"
                j -= 1
            else:
                insertions.append(
                    {
                        "position": j,
                        "phoneme": "<eps>",
                        "expected": None,
                        "predicted": predicted[i - 1],
                        "score": 0.0,
                        "raw_gop": None,
                        "severity": "poor",
                        "error_type": "insertion",
                    }
                )
                i -= 1

        insertions.reverse()
        return aligned_preds, insertions
