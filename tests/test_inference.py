"""
Unit tests for PronunciationScorer and MDDPredictor.

The PronunciationScorer tests run with pure Python (no PyTorch dependency).
The MDDPredictor tests use ``pytest.importorskip("torch")`` and mock checkpoint
loading so they run fast without real model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.inference.scorer import PronunciationScorer
from src.utils.japanese_phonemes import JapanesePhonemeSet
from tests.conftest import write_sine_wav


# =====================================================================
# PronunciationScorer tests (no torch required)
# =====================================================================


def test_pronunciation_scorer_score_range(phoneme_set: JapanesePhonemeSet) -> None:
    """Scores returned by score_phoneme and score_utterance stay in [0, 100]."""
    scorer = PronunciationScorer(good_threshold=-2.0, acceptable_threshold=-5.0)

    for extreme_gop in (-500.0, -10.0, -5.0, -2.0, 0.0, 5.0, 500.0):
        ps = scorer.score_phoneme(extreme_gop, threshold=-5.0, phoneme="a")
        assert 0.0 <= ps.score <= 100.0

    ids = phoneme_set.encode(["k", "o", "N", "n", "i"])
    utt = scorer.score_utterance(
        gop_scores=[2.0, -1.0, -5.0, -9.0, -30.0],
        phoneme_ids=ids,
        phoneme_set=phoneme_set,
    )
    assert 0.0 <= utt.overall_score <= 100.0
    assert 0.0 <= utt.fluency_score <= 100.0
    assert len(utt.phoneme_scores) == 5


def test_error_classification() -> None:
    """classify_error distinguishes correct, substitution, deletion, and insertion."""
    scorer = PronunciationScorer()

    assert scorer.classify_error("k", "k") == "correct"
    assert scorer.classify_error("t", "k") == "substitution"
    assert scorer.classify_error("<eps>", "k") == "deletion"
    assert scorer.classify_error("", "k") == "deletion"
    assert scorer.classify_error(None, "k") == "deletion"
    assert scorer.classify_error("k", "<eps>") == "insertion"
    assert scorer.classify_error("k", None) == "insertion"


def test_report_generation_is_json_serializable(
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """generate_report returns a dictionary that serializes cleanly with json.dumps."""
    scorer = PronunciationScorer()
    can_ids = phoneme_set.encode(["k", "o", "N"])
    pred_ids = phoneme_set.encode(["k", "a", "N"])

    utt = scorer.score_utterance(
        gop_scores=[-0.5, -7.2, -1.0],
        phoneme_ids=can_ids,
        phoneme_set=phoneme_set,
        predicted_ids=pred_ids,
    )
    report = scorer.generate_report(utt, canonical_text="こん")
    encoded = json.dumps(report, ensure_ascii=False)
    decoded = json.loads(encoded)

    assert decoded["canonical_text"] == "こん"
    assert decoded["num_phonemes"] == 3
    assert decoded["error_details"][0]["error_type"] == "substitution"


# =====================================================================
# MDDPredictor tests (torch + torchaudio guarded)
# =====================================================================


def test_predictor_handles_short_audio(tmp_path: Path, sample_config: Any) -> None:
    """MDDPredictor pads ultra-short audio and returns valid MDDResult without error."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")

    from src.inference.predictor import MDDPredictor, MDDResult

    short_wav = write_sine_wav(
        tmp_path / "short_10ms.wav",
        duration_s=0.01,  # 160 samples (< 400-sample Wav2Vec2 CNN window)
        sample_rate=16_000,
    )
    fake_ckpt = tmp_path / "dummy.ckpt"
    fake_ckpt.write_bytes(b"dummy")

    class _FakeModel(torch.nn.Module):
        def __init__(self, cfg: Any) -> None:
            super().__init__()
            self.cfg = cfg
            self.blank_id = cfg.model.blank_id
            self.gop_head = None

        def freeze(self) -> None:
            for p in self.parameters():
                p.requires_grad = False

        def forward(
            self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> torch.Tensor:
            # Verify predictor padded short waveform to >= 400 samples.
            assert input_values.size(1) >= 400
            num_frames = max(1, input_values.size(1) // 320)
            logits = torch.full((input_values.size(0), num_frames, 47), -8.0)
            logits[:, :, 3] = 2.0  # Predict phoneme id 3 ('a')
            return logits

    with patch(
        "src.inference.predictor.MDDLightningModule.load_from_checkpoint",
        return_value=_FakeModel(sample_config),
    ):
        predictor = MDDPredictor(checkpoint_path=fake_ckpt, device="cpu", cfg=sample_config)
        result = predictor.predict(short_wav, canonical_phonemes="k o N")

    assert isinstance(result, MDDResult)
    assert len(result.gop_scores) == 3
    assert len(result.mdd_labels) == 3
    assert 0.0 <= result.utterance_score <= 100.0
    assert result.predicted_phonemes == "a"
