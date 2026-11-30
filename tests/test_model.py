"""
Unit tests for SpeechEncoder, CTCPhonemeHead, GOPScoringHead, and
MDDLightningModule.

Mocks ``Wav2Vec2Model.from_pretrained`` with a lightweight fake backbone so no
pretrained weights are downloaded during unit testing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")
pytest.importorskip("omegaconf")

import torch.nn as nn

from src.models.encoder import SpeechEncoder
from src.models.heads import CTCPhonemeHead, GOPScoringHead
from src.models.mdd_model import MDDLightningModule


class _FakeFeatureExtractor(nn.Module):
    """Minimal mock of Wav2Vec2FeatureEncoder with CNN downsampling."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 8, kernel_size=320, stride=320)

    def _freeze_parameters(self) -> None:
        for param in self.parameters():
            param.requires_grad = False


class _FakeWav2Vec2Model(nn.Module):
    """Lightweight drop-in replacement for HuggingFace Wav2Vec2Model."""

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.feature_extractor = _FakeFeatureExtractor()
        self.encoder = nn.Linear(8, hidden_size)

    def _get_feat_extract_output_lengths(
        self, input_lengths: torch.Tensor
    ) -> torch.Tensor:
        return torch.clamp(input_lengths // 320, min=1)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        # Downsample (B, T_samples) -> (B, T_frames, hidden_size)
        feats = self.feature_extractor.conv(input_values.unsqueeze(1))  # (B, 8, T_f)
        hidden = self.encoder(feats.transpose(1, 2))  # (B, T_f, D)
        return SimpleNamespace(last_hidden_state=hidden)

    def gradient_checkpointing_enable(self) -> None:
        pass

    def gradient_checkpointing_disable(self) -> None:
        pass


@pytest.fixture
def patched_wav2vec2():
    """Patch Wav2Vec2Model.from_pretrained to return _FakeWav2Vec2Model."""
    with patch(
        "src.models.encoder.Wav2Vec2Model.from_pretrained",
        side_effect=lambda *args, **kwargs: _FakeWav2Vec2Model(hidden_size=32),
    ) as mock_fn:
        yield mock_fn


def test_encoder_forward_shape(patched_wav2vec2: Any) -> None:
    """SpeechEncoder returns (B, T_frames, D) and accurate feature output lengths."""
    encoder = SpeechEncoder(
        model_name="facebook/wav2vec2-xls-r-300m",
        freeze_feature_encoder=True,
        freeze_base_model=False,
    )
    assert encoder.get_output_dim() == 32

    x = torch.randn(2, 3200)  # 3200 / 320 = 10 frames
    mask = torch.ones(2, 3200, dtype=torch.long)
    out = encoder(x, attention_mask=mask)
    assert out.shape == (2, 10, 32)

    lengths = encoder.get_feat_extract_output_lengths(torch.tensor([3200, 1600]))
    assert lengths.tolist() == [10, 5]


def test_ctc_head_output_shape() -> None:
    """CTCPhonemeHead projects hidden states to (B, T, num_phonemes) and computes loss."""
    head = CTCPhonemeHead(hidden_dim=32, num_phonemes=47, dropout=0.0, blank_id=1)
    hidden = torch.randn(2, 20, 32)
    logits = head(hidden)
    assert logits.shape == (2, 20, 47)

    targets = torch.tensor([[3, 4, 5], [6, 7, -100]], dtype=torch.long)
    input_lengths = torch.tensor([20, 18], dtype=torch.long)
    target_lengths = torch.tensor([3, 2], dtype=torch.long)
    loss = head.compute_ctc_loss(logits, targets, input_lengths, target_lengths)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_gop_scoring_computation() -> None:
    """GOPScoringHead assigns higher GOP scores when canonical logits dominate."""
    gop_head = GOPScoringHead(num_phonemes=10, blank_id=1)

    # Create logits where frame 0-4 strongly predict phoneme 3, frame 5-9 predict phoneme 4.
    logits = torch.full((1, 10, 10), -10.0)
    logits[0, :5, 3] = 5.0
    logits[0, 5:, 4] = 5.0

    # Canonical [3, 4] matches -> high positive GOP scores.
    good_scores = gop_head(logits, [[3, 4]], torch.tensor([10]))[0]
    assert good_scores.shape == (2,)
    assert torch.all(good_scores > 0.0)
    assert gop_head.classify_pronunciation(good_scores, threshold=-5.0) == [
        "correct",
        "correct",
    ]

    # Canonical [6, 7] mismatches -> strongly negative GOP scores.
    bad_scores = gop_head(logits, [[6, 7]], torch.tensor([10]))[0]
    assert torch.all(bad_scores < -5.0)
    assert gop_head.classify_pronunciation(bad_scores, threshold=-5.0) == [
        "incorrect",
        "incorrect",
    ]


def test_lightning_module_training_step(
    patched_wav2vec2: Any, sample_config: Any
) -> None:
    """MDDLightningModule.training_step returns a finite scalar loss."""
    model = MDDLightningModule(sample_config)
    batch = {
        "input_values": torch.randn(2, 6400),  # 20 frames
        "attention_mask": torch.ones(2, 6400, dtype=torch.long),
        "labels": torch.tensor([[3, 4, 5], [6, 7, -100]], dtype=torch.long),
        "target_lengths": torch.tensor([3, 2], dtype=torch.long),
    }

    loss = model.training_step(batch, batch_idx=0)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_greedy_decode_removes_blanks_and_repeats(
    patched_wav2vec2: Any, sample_config: Any
) -> None:
    """greedy_decode collapses consecutive identical tokens and removes blank_id=1."""
    model = MDDLightningModule(sample_config)
    num_classes = sample_config.model.num_phonemes
    blank = sample_config.model.blank_id  # 1

    # Frame argmax sequence: [blank, 3, 3, blank, 4, 4, 4, 3, blank] -> [3, 4, 3]
    seq = [blank, 3, 3, blank, 4, 4, 4, 3, blank]
    logits = torch.full((1, len(seq), num_classes), -10.0)
    for t, token_id in enumerate(seq):
        logits[0, t, token_id] = 10.0

    decoded = model.greedy_decode(logits)
    assert decoded == [[3, 4, 3]]


def test_configure_optimizers_returns_correct_structure(
    patched_wav2vec2: Any, sample_config: Any
) -> None:
    """configure_optimizers reads nested training.optimizer.* and scheduler.* configs."""
    model = MDDLightningModule(sample_config)
    opt_cfg = model.configure_optimizers()

    assert "optimizer" in opt_cfg
    assert "lr_scheduler" in opt_cfg
    assert isinstance(opt_cfg["optimizer"], torch.optim.AdamW)

    sched_dict = opt_cfg["lr_scheduler"]
    assert sched_dict["interval"] == "step"
    assert isinstance(sched_dict["scheduler"], torch.optim.lr_scheduler.LambdaLR)


def test_gop_handles_nan_extreme_and_short_inputs() -> None:
    """GOPScoringHead produces finite scores under NaN/Inf logits and ultra-short frames."""
    gop_head = GOPScoringHead(num_phonemes=10, blank_id=1)

    extreme_logits = torch.full((1, 2, 10), -1e4, dtype=torch.bfloat16)
    extreme_logits[0, 0, 3] = 1e4
    extreme_logits[0, 1, 4] = float("nan")
    scores = gop_head(extreme_logits, [[3, 4, 5, 6]], torch.tensor([2]))[0]
    assert scores.shape == (4,)
    assert torch.all(torch.isfinite(scores))

    zero_frame_scores = gop_head(extreme_logits, [[3, 4]], torch.tensor([0]))[0]
    assert zero_frame_scores.shape == (2,)
    assert torch.all(torch.isfinite(zero_frame_scores))


def test_gop_ctc_alignment_handles_sparse_blanks() -> None:
    """CTC forced alignment locates sparse phoneme peaks surrounded by blanks."""
    gop_head = GOPScoringHead(num_phonemes=10, blank_id=1)

    # 30 frames dominated by blank (id=1), with phoneme 3 at frames 10..11 and phoneme 4 at frame 24.
    logits = torch.full((1, 30, 10), -10.0)
    logits[0, :, 1] = 8.0
    logits[0, 10:12, 1] = -10.0
    logits[0, 10:12, 3] = 8.0
    logits[0, 24, 1] = -10.0
    logits[0, 24, 4] = 8.0

    # Uniform segmentation would smear over blanks and tank scores; CTC alignment isolates peaks.
    scores = gop_head(logits, [[3, 4]], torch.tensor([30]))[0]
    assert torch.all(scores > 0.0)

    # Mispronounced second phoneme (expected 5, spoken 4) gets a sharply negative GOP score.
    mismatch_scores = gop_head(logits, [[3, 5]], torch.tensor([30]))[0]
    assert mismatch_scores[0] > 0.0
    assert mismatch_scores[1] < -5.0
