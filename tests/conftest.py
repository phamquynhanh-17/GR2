"""
Shared pytest fixtures for the Japanese MDD test suite.

Audio and manifest fixtures rely solely on Python's standard library (``wave``,
``struct``, ``math``, ``json``) so pure-Python tests can execute even in
lightweight environments without ``torch`` or ``torchaudio``.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Ensure project root is importable during pytest runs.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.japanese_phonemes import JapanesePhonemeSet


def write_sine_wav(
    path: Path,
    duration_s: float = 2.0,
    sample_rate: int = 16_000,
    num_channels: int = 1,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
) -> Path:
    """Create a deterministic PCM 16-bit WAV file containing a sine wave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = max(1, int(round(duration_s * sample_rate)))
    scale = int(32767 * max(0.0, min(1.0, amplitude)))

    frames = bytearray()
    for n in range(num_frames):
        sample_val = int(
            scale * math.sin(2.0 * math.pi * freq_hz * (n / float(sample_rate)))
        )
        packed = struct.pack("<h", sample_val)
        for _ in range(num_channels):
            frames.extend(packed)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(num_channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return path


@pytest.fixture
def tmp_audio_file(tmp_path: Path) -> Path:
    """Create a temporary 16 kHz mono 2-second sine-wave WAV file."""
    return write_sine_wav(
        tmp_path / "sample_2s.wav",
        duration_s=2.0,
        sample_rate=16_000,
        num_channels=1,
    )


@pytest.fixture
def tmp_manifest(tmp_path: Path) -> Path:
    """Create a temporary JSONL manifest with 5 sample entries and WAV files."""
    durations = [1.0, 1.5, 2.0, 2.5, 3.0]
    entries = [
        {
            "audio_path": str(
                write_sine_wav(tmp_path / f"utt_{idx}.wav", duration_s=dur)
            ),
            "text": "こんにちは",
            "phonemes": "k o N n i tɕ i w a",
            "duration_s": dur,
            "speaker_id": f"spk_{idx % 2:02d}",
            "mdd_labels": "1 1 1 1 1 1 1 1 1",
        }
        for idx, dur in enumerate(durations)
    ]

    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return manifest_path


@pytest.fixture
def phoneme_set() -> JapanesePhonemeSet:
    """Return a default JapanesePhonemeSet instance (47 IPA phonemes)."""
    return JapanesePhonemeSet()


@pytest.fixture
def sample_config(tmp_path: Path) -> Any:
    """Return a minimal OmegaConf DictConfig mirroring Hydra config structure."""
    omegaconf = pytest.importorskip("omegaconf")
    OmegaConf = omegaconf.OmegaConf

    return OmegaConf.create(
        {
            "seed": 42,
            "experiment_name": "test_japanese_mdd",
            "output_dir": str(tmp_path / "outputs"),
            "model": {
                "pretrained_model_name": "facebook/wav2vec2-xls-r-300m",
                "freeze_feature_encoder": True,
                "freeze_base_model_steps": 10,
                "ctc_loss_reduction": "mean",
                "num_phonemes": 47,
                "blank_id": 1,
                "hidden_dropout": 0.1,
                "attention_dropout": 0.1,
                "feat_proj_dropout": 0.0,
                "mask_time_prob": 0.05,
                "layerdrop": 0.1,
                "gop_enabled": True,
                "mdd_threshold": -5.0,
                "diagnosis_labels": [
                    "correct",
                    "substitution",
                    "deletion",
                    "insertion",
                ],
            },
            "data": {
                "data_dir": str(tmp_path),
                "sample_rate": 16_000,
                "max_duration_s": 15.0,
                "min_duration_s": 0.5,
                "normalize_audio": True,
                "num_workers": 0,
                "pin_memory": False,
                "augmentation": {
                    "enabled": True,
                    "specaugment": {
                        "enabled": True,
                        "freq_masks": 2,
                        "freq_mask_max_width": 27,
                        "time_masks": 2,
                        "time_mask_max_width": 50,
                    },
                    "noise": {
                        "enabled": True,
                        "noise_dir": str(tmp_path / "noise"),
                        "snr_range": [5, 20],
                        "probability": 0.5,
                    },
                    "speed_perturb": {
                        "enabled": True,
                        "factors": [0.9, 1.0, 1.1],
                        "probability": 0.5,
                    },
                },
            },
            "training": {
                "max_epochs": 2,
                "batch_size": 2,
                "accumulate_grad_batches": 1,
                "estimated_batches_per_epoch": 10,
                "optimizer": {
                    "name": "adamw",
                    "learning_rate": 3.0e-5,
                    "weight_decay": 0.01,
                    "betas": [0.9, 0.999],
                    "eps": 1.0e-8,
                },
                "scheduler": {
                    "name": "linear_with_warmup",
                    "warmup_steps": 5,
                    "min_lr": 0.0,
                },
                "gradient_clip_val": 1.0,
                "precision": {"enabled": False, "dtype": "32"},
                "early_stopping": {
                    "enabled": True,
                    "monitor": "val_loss",
                    "patience": 2,
                    "min_delta": 0.001,
                    "mode": "min",
                },
                "checkpoint": {
                    "dirpath": "checkpoints",
                    "filename": "{epoch:02d}-{val_loss:.4f}",
                    "monitor": "val_loss",
                    "mode": "min",
                    "save_top_k": 1,
                    "save_last": True,
                },
                "logging": {
                    "wandb": {"enabled": False, "log_every_n_steps": 1},
                    "tensorboard": {"enabled": False, "log_dir": "tb_logs"},
                },
            },
            "inference": {
                "checkpoint_path": None,
                "batch_size": 1,
                "device": "cpu",
                "beam_size": 1,
                "gop_threshold": -5.0,
                "output_format": "json",
            },
        }
    )


@pytest.fixture
def mock_processor() -> Any:
    """Mock HuggingFace Wav2Vec2Processor returning normalized float tensors."""
    torch = pytest.importorskip("torch")

    class _MockProcessor:
        def __call__(
            self,
            audio: Any,
            sampling_rate: int = 16_000,
            return_tensors: str = "pt",
            padding: bool | str = False,
        ) -> SimpleNamespace:
            if isinstance(audio, (list, tuple)) and len(audio) > 0 and hasattr(audio[0], "__len__"):
                tensors = [torch.as_tensor(a, dtype=torch.float32) for a in audio]
                max_len = max(t.numel() for t in tensors)
                input_values = torch.zeros((len(tensors), max_len), dtype=torch.float32)
                attention_mask = torch.zeros((len(tensors), max_len), dtype=torch.long)
                for idx, t in enumerate(tensors):
                    input_values[idx, : t.numel()] = t
                    attention_mask[idx, : t.numel()] = 1
                return SimpleNamespace(
                    input_values=input_values,
                    attention_mask=attention_mask,
                )

            wav = torch.as_tensor(audio, dtype=torch.float32)
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            mask = torch.ones_like(wav, dtype=torch.long)
            return SimpleNamespace(input_values=wav, attention_mask=mask)

    return _MockProcessor()
