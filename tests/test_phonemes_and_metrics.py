"""
Pure-Python unit tests for JapanesePhonemeSet, MDDMetrics, PronunciationScorer,
and YAML configuration consistency.

These tests have zero dependency on ``torch`` or ``torchaudio`` so they run in
any standard Python environment.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.inference.scorer import PronunciationScorer
from src.training.metrics import MDDMetrics
from src.utils.japanese_phonemes import JapanesePhonemeSet

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


# =====================================================================
# JapanesePhonemeSet tests
# =====================================================================


def test_phoneme_inventory_count_and_special_ids(
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """Inventory must have 47 IPA phonemes including 'ts' and fixed special IDs."""
    assert phoneme_set.num_phonemes == 47
    assert len(phoneme_set) == 47
    assert phoneme_set.pad_id == 0
    assert phoneme_set.blank_id == 1
    assert phoneme_set.unk_id == 2
    assert "ts" in phoneme_set
    assert phoneme_set.phoneme_to_id["<pad>"] == 0
    assert phoneme_set.phoneme_to_id["<blank>"] == 1
    assert phoneme_set.phoneme_to_id["<unk>"] == 2


def test_phoneme_encode_decode_roundtrip(phoneme_set: JapanesePhonemeSet) -> None:
    """Encoding then decoding canonical Japanese phonemes should roundtrip cleanly."""
    seq = ["k", "o", "N", "n", "i", "tɕ", "i", "w", "a", "ts", "ɯ", "Q", "pau"]
    ids = phoneme_set.encode(seq)
    assert len(ids) == len(seq)
    assert all(isinstance(i, int) for i in ids)
    decoded = phoneme_set.decode(ids)
    assert decoded == seq


def test_phoneme_unknown_maps_to_unk(phoneme_set: JapanesePhonemeSet) -> None:
    """Unknown phoneme strings must map to unk_id rather than raising."""
    ids = phoneme_set.encode(["k", "NOT_A_PHONEME", "a"])
    assert ids[1] == phoneme_set.unk_id
    assert phoneme_set.decode([9999]) == ["<unk>"]


def test_phoneme_categories_and_vocab_persistence(
    phoneme_set: JapanesePhonemeSet, tmp_path: Path
) -> None:
    """Category helpers and JSON vocab save/load must preserve the full set."""
    assert phoneme_set.is_vowel("a")
    assert phoneme_set.is_vowel("oː")
    assert not phoneme_set.is_vowel("k")

    assert phoneme_set.is_consonant("ts")
    assert phoneme_set.is_consonant("tɕ")
    assert not phoneme_set.is_consonant("a")

    assert phoneme_set.is_special("<blank>")
    assert phoneme_set.is_special("N")
    assert phoneme_set.is_special("Q")

    vocab_file = tmp_path / "phoneme_vocab.json"
    phoneme_set.save_vocab(vocab_file)
    reloaded = JapanesePhonemeSet.load_vocab(vocab_file)
    assert reloaded.num_phonemes == phoneme_set.num_phonemes
    assert reloaded.phoneme_to_id == phoneme_set.phoneme_to_id


# =====================================================================
# MDDMetrics tests
# =====================================================================


def test_metrics_per_exact_and_edits() -> None:
    """PER should be 0.0 for exact matches and reflect edit distance otherwise."""
    assert MDDMetrics.per([["k", "o", "N"]], [["k", "o", "N"]]) == pytest.approx(0.0)
    # 1 substitution out of 4 phonemes -> 0.25
    assert MDDMetrics.per([["k", "a", "N", "o"]], [["k", "o", "N", "o"]]) == pytest.approx(0.25)
    # String input supported as well
    assert MDDMetrics.per(["k a"], ["k o"]) == pytest.approx(0.5)


def test_metrics_far_frr_ignoring_missing_labels() -> None:
    """FAR and FRR must compute rates accurately while ignoring -1 annotations."""
    # True:  [1 (correct), 1, 0 (incorrect), 0, -1 (ignored)]
    # Pred:  [1,           0 (FR), 1 (FA),   0, 0]
    true_labels = [1, 1, 0, 0, -1]
    pred_labels = [1, 0, 1, 0, 0]

    assert MDDMetrics.far(pred_labels, true_labels) == pytest.approx(0.5)
    assert MDDMetrics.frr(pred_labels, true_labels) == pytest.approx(0.5)


def test_metrics_der_and_pronunciation_auc() -> None:
    """DER and ROC-AUC must handle valid sequences and return expected bounds."""
    pred_diag = ["correct", "substitution", "deletion", "correct"]
    true_diag = ["correct", "substitution", "correct", None]
    # 1 mismatch out of 3 valid items -> 1/3
    assert MDDMetrics.der(pred_diag, true_diag) == pytest.approx(1.0 / 3.0)

    # Higher GOP scores for correct (1) than incorrect (0) -> AUC == 1.0
    gop_scores = [-0.5, -1.0, -7.5, -9.0, -3.0]
    true_labels = [1, 1, 0, 0, -1]
    assert MDDMetrics.pronunciation_auc(gop_scores, true_labels) == pytest.approx(1.0)

    # Single-class edge case -> neutral 0.5
    assert MDDMetrics.pronunciation_auc([-1.0, -2.0], [1, 1]) == pytest.approx(0.5)


def test_metrics_compute_all_metrics() -> None:
    """compute_all_metrics aggregates all metrics in one dictionary."""
    summary = MDDMetrics.compute_all_metrics(
        predictions=[["k", "o", "N"]],
        references=[["k", "o", "N"]],
        pred_labels=[1, 1, 0],
        true_labels=[1, 0, 0],
        pred_diagnosis=["correct", "correct", "substitution"],
        true_diagnosis=["correct", "substitution", "substitution"],
        gop_scores=[-0.5, -4.0, -8.5],
    )
    for key in (
        "per",
        "far",
        "frr",
        "mdd_accuracy",
        "mdd_precision",
        "mdd_recall",
        "mdd_f1",
        "der",
        "diagnostic_accuracy",
        "pronunciation_auc",
    ):
        assert key in summary
        assert isinstance(summary[key], float)


# =====================================================================
# PronunciationScorer tests (no torch)
# =====================================================================


def test_scorer_utterance_and_json_report(phoneme_set: JapanesePhonemeSet) -> None:
    """PronunciationScorer should produce bounded scores and JSON-safe reports."""
    scorer = PronunciationScorer(good_threshold=-2.0, acceptable_threshold=-5.0)
    ids = phoneme_set.encode(["k", "o", "N"])
    gops = [-0.5, -3.5, -7.5]

    utt = scorer.score_utterance(gops, ids, phoneme_set)
    assert 0.0 <= utt.overall_score <= 100.0
    assert 0.0 <= utt.fluency_score <= 100.0
    assert [ps.severity for ps in utt.phoneme_scores] == ["good", "acceptable", "poor"]
    assert [ps.is_correct for ps in utt.phoneme_scores] == [True, True, False]

    report = scorer.generate_report(utt, canonical_text="こん")
    assert report["num_phonemes"] == 3
    assert report["num_correct"] == 2
    assert report["num_errors"] == 1


# =====================================================================
# YAML config consistency checks
# =====================================================================


def test_yaml_configs_consistency() -> None:
    """Verify Hydra YAML configurations align with JapanesePhonemeSet & scripts."""
    ctc_cfg = yaml.safe_load((CONFIG_DIR / "model" / "wav2vec2_ctc.yaml").read_text(encoding="utf-8"))
    mdd_cfg = yaml.safe_load((CONFIG_DIR / "model" / "wav2vec2_mdd.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((CONFIG_DIR / "data" / "japanese_mdd.yaml").read_text(encoding="utf-8"))
    train_cfg = yaml.safe_load((CONFIG_DIR / "training" / "default.yaml").read_text(encoding="utf-8"))
    infer_cfg = yaml.safe_load((CONFIG_DIR / "inference" / "default.yaml").read_text(encoding="utf-8"))

    phoneme_set = JapanesePhonemeSet()
    assert ctc_cfg["num_phonemes"] == phoneme_set.num_phonemes == 47
    assert ctc_cfg["blank_id"] == phoneme_set.blank_id == 1

    assert mdd_cfg["gop_enabled"] is True
    assert mdd_cfg["mdd_threshold"] == -5.0

    assert data_cfg["sample_rate"] == 16000
    assert train_cfg["batch_size"] == 8
    assert train_cfg["accumulate_grad_batches"] == 4
    assert infer_cfg["gop_threshold"] == -5.0
