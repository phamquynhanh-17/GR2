"""
Unit tests for MDDDataset, MDDDataCollator, and AudioAugmentor.

Skips automatically when PyTorch or torchaudio is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")

from src.data.augmentation import AudioAugmentor
from src.data.collator import MDDDataCollator
from src.data.dataset import MDDDataset
from src.utils.japanese_phonemes import JapanesePhonemeSet
from tests.conftest import write_sine_wav


def test_dataset_loads_manifest(
    tmp_manifest: Path,
    mock_processor: Any,
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """MDDDataset loads all valid entries from a JSONL manifest."""
    dataset = MDDDataset(
        manifest_path=tmp_manifest,
        processor=mock_processor,
        phoneme_set=phoneme_set,
        min_duration_s=0.5,
        max_duration_s=15.0,
    )
    assert len(dataset) == 5


def test_dataset_filters_by_duration(
    tmp_path: Path,
    mock_processor: Any,
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """Samples outside [min_duration_s, max_duration_s] must be filtered out."""
    durations = [0.2, 1.0, 2.0, 20.0]
    manifest = tmp_path / "filtered_manifest.json"
    with open(manifest, "w", encoding="utf-8") as fh:
        for idx, dur in enumerate(durations):
            wav_path = write_sine_wav(tmp_path / f"dur_{idx}.wav", duration_s=dur)
            fh.write(
                json.dumps(
                    {
                        "audio_path": str(wav_path),
                        "text": "あ",
                        "phonemes": "a",
                        "duration_s": dur,
                    }
                )
                + "\n"
            )

    dataset = MDDDataset(
        manifest_path=manifest,
        processor=mock_processor,
        phoneme_set=phoneme_set,
        min_duration_s=0.5,
        max_duration_s=15.0,
    )
    assert len(dataset) == 2
    assert [s["duration_s"] for s in dataset.samples] == [1.0, 2.0]


def test_dataset_returns_correct_keys(
    tmp_manifest: Path,
    mock_processor: Any,
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """__getitem__ returns expected keys and tensor shapes."""
    dataset = MDDDataset(
        manifest_path=tmp_manifest,
        processor=mock_processor,
        phoneme_set=phoneme_set,
    )
    item = dataset[0]
    expected_keys = {
        "input_values",
        "attention_mask",
        "labels",
        "mdd_labels",
        "canonical_phonemes",
    }
    assert expected_keys.issubset(item.keys())
    assert isinstance(item["input_values"], torch.Tensor)
    assert item["input_values"].dim() == 1
    assert isinstance(item["attention_mask"], torch.Tensor)
    assert isinstance(item["labels"], torch.Tensor)
    assert item["labels"].dtype == torch.long
    assert isinstance(item["mdd_labels"], torch.Tensor)
    assert isinstance(item["canonical_phonemes"], list)


def test_dataset_phoneme_encoding(
    tmp_manifest: Path,
    mock_processor: Any,
    phoneme_set: JapanesePhonemeSet,
) -> None:
    """Labels tensor matches JapanesePhonemeSet encoding of canonical phonemes."""
    dataset = MDDDataset(
        manifest_path=tmp_manifest,
        processor=mock_processor,
        phoneme_set=phoneme_set,
    )
    item = dataset[0]
    expected_ids = phoneme_set.encode(item["canonical_phonemes"])
    assert item["labels"].tolist() == expected_ids


def test_collator_pads_correctly() -> None:
    """MDDDataCollator pads inputs with 0, labels with -100, and mdd_labels with -1."""
    collator = MDDDataCollator()
    features = [
        {
            "input_values": torch.ones(1600, dtype=torch.float32),
            "attention_mask": torch.ones(1600, dtype=torch.long),
            "labels": torch.tensor([3, 4, 5], dtype=torch.long),
            "mdd_labels": torch.tensor([1, 1, 0], dtype=torch.long),
            "canonical_phonemes": ["a", "i", "ɯ"],
        },
        {
            "input_values": torch.ones(800, dtype=torch.float32) * 2.0,
            "attention_mask": torch.ones(800, dtype=torch.long),
            "labels": torch.tensor([6], dtype=torch.long),
            "mdd_labels": torch.tensor([1], dtype=torch.long),
            "canonical_phonemes": ["e"],
        },
    ]

    batch = collator(features)
    assert batch["input_values"].shape == (2, 1600)
    assert batch["attention_mask"].shape == (2, 1600)
    assert batch["labels"].shape == (2, 3)
    assert batch["mdd_labels"].shape == (2, 3)

    # Check padding values on shorter second sample.
    assert torch.all(batch["input_values"][1, 800:] == 0.0)
    assert torch.all(batch["attention_mask"][1, 800:] == 0)
    assert batch["labels"][1, 1:].tolist() == [-100, -100]
    assert batch["mdd_labels"][1, 1:].tolist() == [-1, -1]

    # Check length metadata tensors.
    assert batch["target_lengths"].tolist() == [3, 1]
    assert batch["input_sample_lengths"].tolist() == [1600, 800]


def test_collator_handles_variable_lengths() -> None:
    """pad_to_multiple_of rounds padded sequence lengths up properly."""
    collator = MDDDataCollator(pad_to_multiple_of=8)
    features = [
        {
            "input_values": torch.zeros(101, dtype=torch.float32),
            "attention_mask": torch.ones(101, dtype=torch.long),
            "labels": torch.tensor([3, 4], dtype=torch.long),
            "mdd_labels": torch.tensor([1, 0], dtype=torch.long),
            "canonical_phonemes": ["a", "i"],
        },
        {
            "input_values": torch.zeros(50, dtype=torch.float32),
            "attention_mask": torch.ones(50, dtype=torch.long),
            "labels": torch.tensor([5, 6, 7], dtype=torch.long),
            "mdd_labels": torch.tensor([1, 1, 1], dtype=torch.long),
            "canonical_phonemes": ["ɯ", "e", "o"],
        },
    ]

    batch = collator(features)
    assert batch["input_values"].shape == (2, 104)  # next multiple of 8 >= 101
    assert batch["labels"].shape == (2, 8)          # next multiple of 8 >= 3
    assert batch["target_lengths"].tolist() == [2, 3]
    assert batch["input_sample_lengths"].tolist() == [101, 50]


def test_augmentor_from_nested_hydra_config(sample_config: Any) -> None:
    """AudioAugmentor.from_config builds transforms from nested Hydra DictConfig."""
    augmentor = AudioAugmentor.from_config(sample_config.data.augmentation)
    assert len(augmentor.transforms) == 3

    waveform = torch.randn(16_000, dtype=torch.float32)
    augmented = augmentor(waveform, 16_000)
    assert augmented.dim() == 1
    assert augmented.numel() > 0


def test_augmentor_from_flat_config() -> None:
    """AudioAugmentor.from_config handles flat dicts and disabled configs."""
    flat_cfg = {
        "speed_perturb": {"prob": 0.0, "min_speed": 0.9, "max_speed": 1.1},
        "additive_noise": {"prob": 1.0, "min_snr_db": 15.0, "max_snr_db": 20.0},
        "volume_perturb": {"prob": 0.0},
        "time_shift": {"prob": 0.0},
    }
    augmentor = AudioAugmentor.from_config(flat_cfg)
    assert len(augmentor.transforms) == 4

    waveform = torch.ones(8000, dtype=torch.float32)
    out = augmentor(waveform, 16_000)
    assert out.shape == waveform.shape

    disabled = AudioAugmentor.from_config({"enabled": False, "noise": {"enabled": True}})
    assert len(disabled.transforms) == 0
