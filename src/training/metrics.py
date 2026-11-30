"""
Evaluation metrics for Japanese Mispronunciation Detection & Diagnosis (MDD).

Implements standard ASR and MDD metrics using pure Python, NumPy, and
scikit-learn (with no hard runtime dependency on PyTorch):

- **PER** (Phoneme Error Rate): Levenshtein edit distance normalized by reference length.
- **FAR** (False Acceptance Rate): Ratio of mispronounced phonemes wrongly accepted as correct.
- **FRR** (False Rejection Rate): Ratio of correct phonemes wrongly rejected as mispronounced.
- **DER** (Diagnostic Error Rate): Misclassification rate across diagnosis error types
  (``correct``, ``substitution``, ``deletion``, ``insertion``).
- **AUC-ROC**: Area Under the ROC Curve for Goodness-of-Pronunciation (GOP) scoring.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

# Labels treated as "correct pronunciation" (positive / accepted = 1).
_CORRECT_STRINGS = frozenset({"correct", "canonical", "true", "1", "ok", "accept", "accepted"})
# Labels treated as "mispronounced" (negative / rejected = 0).
_INCORRECT_STRINGS = frozenset(
    {
        "incorrect",
        "mispronounced",
        "error",
        "false",
        "0",
        "reject",
        "rejected",
        "substitution",
        "deletion",
        "insertion",
        "sub",
        "del",
        "ins",
    }
)


class MDDMetrics:
    """Collection of evaluation metrics for phoneme recognition and MDD.

    All methods are usable both as instance methods (e.g. inside evaluation
    pipelines or callbacks) and as stateless/static utilities.
    """

    # ------------------------------------------------------------------
    # Phoneme Error Rate (PER)
    # ------------------------------------------------------------------

    @classmethod
    def per(
        cls,
        predictions: Sequence[Sequence[str] | str],
        references: Sequence[Sequence[str] | str],
    ) -> float:
        """Compute Phoneme Error Rate (PER) using Levenshtein edit distance.

        .. math::
            \\text{PER} = \\frac{S + D + I}{N_{\\text{ref}}}

        Args:
            predictions: Predicted phoneme sequences (each a list of phoneme
                strings, or a space-separated string).
            references: Ground-truth phoneme sequences matching ``predictions``
                in batch length.

        Returns:
            Phoneme error rate as a float (``0.0`` when perfect; can exceed
            ``1.0`` when insertions outnumber reference phonemes).

        Raises:
            ValueError: If ``predictions`` and ``references`` have different
                numbers of utterances.
        """
        if len(predictions) != len(references):
            raise ValueError(
                f"Length mismatch: got {len(predictions)} predictions vs "
                f"{len(references)} references."
            )

        total_edits = 0
        total_ref_tokens = 0

        for pred, ref in zip(predictions, references):
            hyp_seq = pred.split() if isinstance(pred, str) else list(pred)
            ref_seq = ref.split() if isinstance(ref, str) else list(ref)

            total_edits += cls._edit_distance(hyp_seq, ref_seq)
            total_ref_tokens += len(ref_seq)

        if total_ref_tokens == 0:
            return 0.0 if total_edits == 0 else 1.0

        return float(total_edits) / float(total_ref_tokens)

    @classmethod
    def edit_distance_counts(
        cls,
        prediction: Sequence[Any],
        reference: Sequence[Any],
    ) -> tuple[int, int, int, int]:
        """Compute aligned ``(substitutions, deletions, insertions, hits)`` counts.

        Useful for detailed error analysis and diagnostic breakdowns.
        """
        m, n = len(prediction), len(reference)
        # dp[i][j] = (cost, subs, dels, ins)
        dp: list[list[tuple[int, int, int, int]]] = [
            [(0, 0, 0, 0) for _ in range(n + 1)] for _ in range(m + 1)
        ]

        for i in range(1, m + 1):
            dp[i][0] = (i, 0, 0, i)
        for j in range(1, n + 1):
            dp[0][j] = (j, 0, j, 0)

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if prediction[i - 1] == reference[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    sub = dp[i - 1][j - 1]
                    ins = dp[i - 1][j]
                    dele = dp[i][j - 1]
                    candidates = [
                        (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                        (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                        (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                    ]
                    dp[i][j] = min(candidates, key=lambda x: x[0])

        _, subs, dels, ins = dp[m][n]
        hits = max(0, n - subs - dels)
        return subs, dels, ins, hits

    # ------------------------------------------------------------------
    # False Acceptance Rate (FAR) & False Rejection Rate (FRR)
    # ------------------------------------------------------------------

    @classmethod
    def far(
        cls,
        pred_labels: Sequence[Any],
        true_labels: Sequence[Any],
    ) -> float:
        """Compute False Acceptance Rate (FAR) for MDD.

        FAR measures how often **actually mispronounced** phonemes (label ``0``
        / ``False`` / ``"incorrect"``) are falsely **accepted** as correct
        (predicted ``1`` / ``True`` / ``"correct"``):

        .. math::
            \\text{FAR} = \\frac{\\text{FA}}{\\text{FA} + \\text{TR}}

        Missing annotations (``-1`` or ``None``) are ignored.  Returns ``0.0``
        when there are no actual mispronunciations in ``true_labels``.
        """
        y_pred, y_true = cls._align_binary_labels(pred_labels, true_labels)
        if y_true.size == 0:
            return 0.0

        actual_mispronounced = y_true == 0
        total_mispronounced = int(np.sum(actual_mispronounced))
        if total_mispronounced == 0:
            return 0.0

        false_acceptances = int(np.sum((y_pred == 1) & actual_mispronounced))
        return float(false_acceptances) / float(total_mispronounced)

    @classmethod
    def frr(
        cls,
        pred_labels: Sequence[Any],
        true_labels: Sequence[Any],
    ) -> float:
        """Compute False Rejection Rate (FRR) for MDD.

        FRR measures how often **actually correct** phonemes (label ``1``
        / ``True`` / ``"correct"``) are falsely **rejected** as mispronounced
        (predicted ``0`` / ``False`` / ``"incorrect"``):

        .. math::
            \\text{FRR} = \\frac{\\text{FR}}{\\text{FR} + \\text{TA}}

        Missing annotations (``-1`` or ``None``) are ignored.  Returns ``0.0``
        when there are no actual correct phonemes in ``true_labels``.
        """
        y_pred, y_true = cls._align_binary_labels(pred_labels, true_labels)
        if y_true.size == 0:
            return 0.0

        actual_correct = y_true == 1
        total_correct = int(np.sum(actual_correct))
        if total_correct == 0:
            return 0.0

        false_rejections = int(np.sum((y_pred == 0) & actual_correct))
        return float(false_rejections) / float(total_correct)

    @classmethod
    def mdd_detection_stats(
        cls,
        pred_labels: Sequence[Any],
        true_labels: Sequence[Any],
    ) -> dict[str, float]:
        """Compute comprehensive binary MDD detection statistics.

        Mispronunciations (label ``0``) are treated as the positive detection
        event for precision / recall / F1.
        """
        y_pred, y_true = cls._align_binary_labels(pred_labels, true_labels)
        if y_true.size == 0:
            return {
                "far": 0.0,
                "frr": 0.0,
                "mdd_accuracy": 0.0,
                "mdd_precision": 0.0,
                "mdd_recall": 0.0,
                "mdd_f1": 0.0,
            }

        ta = int(np.sum((y_pred == 1) & (y_true == 1)))  # True Acceptance
        tr = int(np.sum((y_pred == 0) & (y_true == 0)))  # True Rejection
        fa = int(np.sum((y_pred == 1) & (y_true == 0)))  # False Acceptance
        fr = int(np.sum((y_pred == 0) & (y_true == 1)))  # False Rejection

        far_val = float(fa) / float(fa + tr) if (fa + tr) > 0 else 0.0
        frr_val = float(fr) / float(fr + ta) if (fr + ta) > 0 else 0.0
        acc_val = float(ta + tr) / float(y_true.size)

        precision = float(tr) / float(tr + fr) if (tr + fr) > 0 else 0.0
        recall = float(tr) / float(tr + fa) if (tr + fa) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "far": far_val,
            "frr": frr_val,
            "mdd_accuracy": acc_val,
            "mdd_precision": precision,
            "mdd_recall": recall,
            "mdd_f1": f1,
        }

    # ------------------------------------------------------------------
    # Diagnostic Error Rate (DER)
    # ------------------------------------------------------------------

    @classmethod
    def der(
        cls,
        pred_diagnosis: Sequence[Any],
        true_diagnosis: Sequence[Any],
    ) -> float:
        """Compute Diagnostic Error Rate (DER) for error-type classification.

        DER is the fraction of evaluated phonemes whose diagnosed error type
        (e.g. ``correct``, ``substitution``, ``deletion``, ``insertion``) does
        not match the ground-truth diagnosis label:

        .. math::
            \\text{DER} = 1 - \\text{Diagnostic Accuracy}
                        = \\frac{\\text{incorrect diagnoses}}{\\text{total diagnoses}}

        Lower is better (``0.0`` = 100% diagnostic accuracy).  Entries with
        ``None`` or ``-1`` in ``true_diagnosis`` are skipped.
        """
        flat_pred = cls._flatten_items(pred_diagnosis)
        flat_true = cls._flatten_items(true_diagnosis)

        if len(flat_pred) != len(flat_true):
            raise ValueError(
                f"Length mismatch in diagnosis labels: "
                f"{len(flat_pred)} predicted vs {len(flat_true)} true."
            )

        valid_pairs = [
            (str(p).lower(), str(t).lower())
            for p, t in zip(flat_pred, flat_true)
            if t is not None and t != -1
        ]
        if not valid_pairs:
            return 0.0

        mismatches = sum(1 for p, t in valid_pairs if p != t)
        return float(mismatches) / float(len(valid_pairs))

    @classmethod
    def diagnostic_accuracy(
        cls,
        pred_diagnosis: Sequence[Any],
        true_diagnosis: Sequence[Any],
    ) -> float:
        """Compute diagnostic classification accuracy (``1.0 - DER``)."""
        flat_true = [
            t for t in cls._flatten_items(true_diagnosis) if t is not None and t != -1
        ]
        if not flat_true:
            return 0.0
        return 1.0 - cls.der(pred_diagnosis, true_diagnosis)

    # ------------------------------------------------------------------
    # AUC-ROC for Pronunciation Scoring
    # ------------------------------------------------------------------

    @classmethod
    def pronunciation_auc(
        cls,
        gop_scores: Sequence[Any],
        true_labels: Sequence[Any],
    ) -> float:
        """Compute ROC-AUC for Goodness-of-Pronunciation (GOP) scoring.

        Higher GOP scores indicate correct pronunciation (label ``1`` /
        ``True`` / ``"correct"``).

        Args:
            gop_scores: Per-phoneme GOP scores (flat or nested sequence).
            true_labels: Binary ground-truth pronunciation labels matching
                ``gop_scores``.  Entries with ``-1`` or ``None`` are ignored.

        Returns:
            ROC-AUC score in ``[0.0, 1.0]``.  Returns ``0.5`` when fewer than
            two valid samples exist or only one class is present in
            ``true_labels``.
        """
        flat_scores = cls._flatten_items(gop_scores)
        flat_labels = cls._flatten_items(true_labels)

        if len(flat_scores) != len(flat_labels):
            raise ValueError(
                f"Length mismatch: {len(flat_scores)} GOP scores vs "
                f"{len(flat_labels)} labels."
            )

        valid_scores: list[float] = []
        valid_labels: list[int] = []
        for score, label in zip(flat_scores, flat_labels):
            binary = cls._to_binary_label(label)
            if binary is None:
                continue
            try:
                f_score = float(score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(f_score):
                continue
            valid_scores.append(f_score)
            valid_labels.append(binary)

        if len(valid_labels) < 2 or len(set(valid_labels)) < 2:
            logger.debug(
                "Insufficient class diversity for ROC-AUC (n=%d, classes=%s); returning 0.5.",
                len(valid_labels),
                set(valid_labels),
            )
            return 0.5

        return float(roc_auc_score(valid_labels, valid_scores))

    # ------------------------------------------------------------------
    # Unified aggregator
    # ------------------------------------------------------------------

    @classmethod
    def compute_all_metrics(
        cls,
        predictions: Optional[Sequence[Sequence[str] | str]] = None,
        references: Optional[Sequence[Sequence[str] | str]] = None,
        pred_labels: Optional[Sequence[Any]] = None,
        true_labels: Optional[Sequence[Any]] = None,
        pred_diagnosis: Optional[Sequence[Any]] = None,
        true_diagnosis: Optional[Sequence[Any]] = None,
        gop_scores: Optional[Sequence[Any]] = None,
    ) -> dict[str, float]:
        """Compute all applicable MDD metrics in a single call.

        Only metrics whose required inputs are non-``None`` are included in the
        returned dictionary.

        Returns:
            Dictionary mapping metric names to scalar float values.
        """
        results: dict[str, float] = {}

        if predictions is not None and references is not None:
            results["per"] = cls.per(predictions, references)

        if pred_labels is not None and true_labels is not None:
            results.update(cls.mdd_detection_stats(pred_labels, true_labels))

        if pred_diagnosis is not None and true_diagnosis is not None:
            der_val = cls.der(pred_diagnosis, true_diagnosis)
            results["der"] = der_val
            results["diagnostic_accuracy"] = 1.0 - der_val

        if gop_scores is not None and true_labels is not None:
            results["pronunciation_auc"] = cls.pronunciation_auc(gop_scores, true_labels)

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _edit_distance(hyp: Sequence[Any], ref: Sequence[Any]) -> int:
        """Compute Levenshtein edit distance between two token sequences."""
        m, n = len(hyp), len(ref)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, n + 1):
                temp = dp[j]
                if hyp[i - 1] == ref[j - 1]:
                    dp[j] = prev
                else:
                    dp[j] = 1 + min(dp[j], dp[j - 1], prev)
                prev = temp
        return dp[n]

    @classmethod
    def _flatten_items(cls, seq: Any) -> list[Any]:
        """Recursively flatten nested sequences/arrays into a 1-D Python list."""
        if hasattr(seq, "detach") and hasattr(seq, "cpu") and hasattr(seq, "tolist"):
            seq = seq.detach().cpu().tolist()
        elif isinstance(seq, np.ndarray):
            seq = seq.tolist()

        if not isinstance(seq, (list, tuple)) and not (
            isinstance(seq, Iterable) and not isinstance(seq, (str, bytes))
        ):
            return [seq]

        flat: list[Any] = []
        for item in seq:
            if isinstance(item, (list, tuple, np.ndarray)) or (
                hasattr(item, "detach") and hasattr(item, "tolist")
            ):
                flat.extend(cls._flatten_items(item))
            else:
                flat.append(item)
        return flat

    @staticmethod
    def _to_binary_label(value: Any) -> Optional[int]:
        """Convert various label formats to ``1`` (correct) or ``0`` (incorrect).

        Returns ``None`` for missing / ignored annotations (``-1``, ``None``).
        """
        if value is None:
            return None
        if isinstance(value, bool):
            return 1 if value else 0
        if isinstance(value, (int, np.integer)):
            int_val = int(value)
            if int_val == -1:
                return None
            if int_val in (0, 1):
                return int_val
            raise ValueError(f"Unsupported integer MDD label: {int_val}")
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                return None
            int_val = int(value)
            if int_val == -1:
                return None
            if int_val in (0, 1):
                return int_val
            raise ValueError(f"Unsupported float MDD label: {value}")
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("", "-1", "none", "ignore"):
                return None
            if norm in _CORRECT_STRINGS:
                return 1
            if norm in _INCORRECT_STRINGS:
                return 0
            raise ValueError(f"Unknown string MDD label: {value!r}")
        raise TypeError(f"Unsupported MDD label type: {type(value).__name__}")

    @classmethod
    def _align_binary_labels(
        cls,
        pred_labels: Sequence[Any],
        true_labels: Sequence[Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flatten, align, and filter missing labels into binary NumPy arrays."""
        flat_pred = cls._flatten_items(pred_labels)
        flat_true = cls._flatten_items(true_labels)

        if len(flat_pred) != len(flat_true):
            raise ValueError(
                f"Length mismatch: {len(flat_pred)} predicted labels vs "
                f"{len(flat_true)} true labels."
            )

        preds_out: list[int] = []
        trues_out: list[int] = []
        for p, t in zip(flat_pred, flat_true):
            t_bin = cls._to_binary_label(t)
            if t_bin is None:
                continue
            p_bin = cls._to_binary_label(p)
            if p_bin is None:
                continue
            preds_out.append(p_bin)
            trues_out.append(t_bin)

        return np.asarray(preds_out, dtype=np.int64), np.asarray(trues_out, dtype=np.int64)
