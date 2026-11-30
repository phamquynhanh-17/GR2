"""
MDDDataset – PyTorch Dataset for Japanese Mispronunciation Detection.

Reads a JSON-Lines manifest where each line contains:
    {
        "audio_path": "path/to/audio.wav",
        "text": "こんにちは",
        "phonemes": "k o N n i tɕ i w a",
        "duration_s": 2.3,
        "mdd_labels": "1 1 1 0 1 1 1 1 1"   # optional; 1=correct, 0=incorrect
    }

The dataset filters samples by duration, loads & resamples audio to 16 kHz,
encodes phoneme sequences to integer label IDs via a
:class:`~src.utils.japanese_phonemes.JapanesePhonemeSet`, and optionally
applies on-the-fly augmentation.
"""

from __future__ import annotations

import json
import math
import logging
from pathlib import Path
from typing import Any

import torch
import torchaudio
from torch.utils.data import Dataset
from transformers import Wav2Vec2Processor

from src.data.augmentation import AudioAugmentor
from src.utils.japanese_phonemes import JapanesePhonemeSet

logger = logging.getLogger(__name__)

# Target sample rate expected by wav2vec2 models.
_TARGET_SR: int = 16_000


def _extract_processor_field(encoded: Any, key: str) -> torch.Tensor | None:
    """Safely retrieve a tensor field from a BatchFeature, dict, or mock."""
    if isinstance(encoded, dict):
        val = encoded.get(key)
        return val if isinstance(val, torch.Tensor) else None

    try:
        if key in encoded:
            val = encoded[key]
            if isinstance(val, torch.Tensor):
                return val
    except (TypeError, KeyError):
        pass

    val = getattr(encoded, key, None)
    return val if isinstance(val, torch.Tensor) else None


class MDDDataset(Dataset):
    """Torch dataset for MDD training / evaluation.

    Parameters
    ----------
    manifest_path : str | Path
        Path to a JSON-Lines manifest file.
    processor : Wav2Vec2Processor
        HuggingFace processor (or feature extractor) used to extract input
        features from raw audio.
    max_duration_s : float
        Maximum audio duration in seconds – longer clips are discarded.
    min_duration_s : float
        Minimum audio duration in seconds – shorter clips are discarded.
    augmentor : AudioAugmentor | None
        Optional augmentation pipeline applied during training.
    phoneme_set : JapanesePhonemeSet | None
        Phoneme vocabulary.  When *None* a default set is instantiated.
    sample_rate : int
        Target sample rate (defaults to 16000 Hz).
    """

    def __init__(
        self,
        manifest_path: str | Path,
        processor: Wav2Vec2Processor,
        max_duration_s: float = 15.0,
        min_duration_s: float = 0.5,
        augmentor: AudioAugmentor | None = None,
        phoneme_set: JapanesePhonemeSet | None = None,
        sample_rate: int = _TARGET_SR,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.processor = processor
        self.max_duration_s = max_duration_s
        self.min_duration_s = min_duration_s
        self.augmentor = augmentor
        self.phoneme_set = phoneme_set or JapanesePhonemeSet()
        self.sample_rate = sample_rate
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

        # Load & filter manifest entries.
        self.samples: list[dict[str, Any]] = self._load_manifest()
        logger.info(
            "MDDDataset: loaded %d samples from %s (filtered by %.1f–%.1f s)",
            len(self.samples),
            self.manifest_path,
            self.min_duration_s,
            self.max_duration_s,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a single processed sample.

        Returns
        -------
        dict with keys:
            - ``input_values``       : ``torch.Tensor``  – processed audio features
            - ``attention_mask``     : ``torch.Tensor``  – attention mask (1 = valid)
            - ``labels``             : ``torch.Tensor``  – phoneme label IDs (long)
            - ``mdd_labels``         : ``torch.Tensor``  – per-phoneme MDD labels (long, -1 = missing)
            - ``canonical_phonemes`` : ``list[str]``     – original phoneme strings
        """
        sample = self.samples[index]
        audio_path: str = sample["audio_path"]

        # --- Audio loading & resampling ---
        waveform, sr = torchaudio.load(audio_path)

        # Convert to mono if multi-channel.
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to target rate when necessary.
        if sr != self.sample_rate:
            if sr not in self._resamplers:
                self._resamplers[sr] = torchaudio.transforms.Resample(
                    orig_freq=sr, new_freq=self.sample_rate
                )
            waveform = self._resamplers[sr](waveform)

        # Remove channel dimension → (num_samples,)
        waveform = waveform.squeeze(0).float()

        # Crop a manifest segment before feature extraction.
        start_s = sample.get("start_s")
        end_s = sample.get("end_s")
        if start_s is not None or end_s is not None:
            if start_s is None or end_s is None:
                raise ValueError("A manifest segment must include both start_s and end_s.")
            start_s = float(start_s)
            end_s = float(end_s)
            if not math.isfinite(start_s) or not math.isfinite(end_s) or start_s < 0 or end_s <= start_s:
                raise ValueError(f"Invalid audio segment [{start_s}, {end_s}] for {audio_path}.")
            start_idx = int(round(start_s * self.sample_rate))
            end_idx = int(round(end_s * self.sample_rate))
            if start_idx >= waveform.numel() or end_idx > waveform.numel() or end_idx <= start_idx:
                raise ValueError(
                    f"Audio segment [{start_s}, {end_s}] is outside {audio_path} "
                    f"({waveform.numel() / self.sample_rate:.3f} seconds)."
                )
            waveform = waveform[start_idx:end_idx]

        # --- Augmentation (training-time only) ---
        if self.augmentor is not None:
            waveform = self.augmentor(waveform, self.sample_rate)

        # --- Feature extraction via Wav2Vec2Processor ---
        encoded = self.processor(
            waveform.numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=False,
        )
        raw_iv = _extract_processor_field(encoded, "input_values")
        if raw_iv is None:
            raise KeyError("Processor output did not contain 'input_values' tensor.")
        input_values: torch.Tensor = raw_iv.squeeze(0) if raw_iv.dim() > 1 else raw_iv

        raw_am = _extract_processor_field(encoded, "attention_mask")
        if raw_am is not None:
            attention_mask = raw_am.squeeze(0) if raw_am.dim() > 1 else raw_am
        else:
            attention_mask = torch.ones_like(input_values, dtype=torch.long)

        # --- Phoneme label encoding ---
        raw_phonemes = sample.get("phonemes", "")
        if isinstance(raw_phonemes, str):
            phoneme_list: list[str] = raw_phonemes.split() if raw_phonemes else []
        else:
            phoneme_list = [str(p) for p in raw_phonemes]

        labels = torch.tensor(
            self.phoneme_set.encode(phoneme_list), dtype=torch.long
        )

        # --- MDD labels (optional) ---
        mdd_raw = sample.get("mdd_labels")
        if isinstance(mdd_raw, str) and mdd_raw.strip():
            mdd_labels = torch.tensor(
                [int(x) for x in mdd_raw.split()], dtype=torch.long
            )
        elif isinstance(mdd_raw, (list, tuple)) and len(mdd_raw) > 0:
            mdd_labels = torch.tensor(
                [int(x) for x in mdd_raw], dtype=torch.long
            )
        else:
            # -1 indicates "no MDD annotation available" for this sample.
            mdd_labels = torch.full((len(phoneme_list),), -1, dtype=torch.long)

        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
            "labels": labels,
            "mdd_labels": mdd_labels,
            "canonical_phonemes": phoneme_list,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_manifest(self) -> list[dict[str, Any]]:
        """Read the JSONL manifest and filter by duration bounds."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        samples: list[dict[str, Any]] = []
        skipped = 0

        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Manifest line %d: invalid JSON – %s", line_no, exc
                    )
                    continue

                if "audio_path" not in entry:
                    logger.warning(
                        "Manifest line %d: missing 'audio_path' – skipped",
                        line_no,
                    )
                    continue

                # Resolve segment duration before applying the configured limits.
                has_start = entry.get("start_s") is not None
                has_end = entry.get("end_s") is not None
                if has_start != has_end:
                    raise ValueError(
                        f"Manifest line {line_no}: start_s and end_s must be set together."
                    )
                if has_start:
                    start_s = float(entry["start_s"])
                    end_s = float(entry["end_s"])
                    if (
                        not math.isfinite(start_s)
                        or not math.isfinite(end_s)
                        or start_s < 0
                        or end_s <= start_s
                    ):
                        raise ValueError(
                            f"Manifest line {line_no}: invalid segment [{start_s}, {end_s}]."
                        )
                    entry["start_s"] = start_s
                    entry["end_s"] = end_s
                    duration = end_s - start_s
                    entry["duration_s"] = duration
                else:
                    duration = entry.get("duration_s", entry.get("duration"))
                    if duration is not None:
                        duration = float(duration)

                if duration is not None:
                    if duration < self.min_duration_s or duration > self.max_duration_s:
                        skipped += 1
                        continue

                samples.append(entry)

        if skipped:
            logger.info(
                "Filtered out %d samples outside duration range [%.1f, %.1f]",
                skipped,
                self.min_duration_s,
                self.max_duration_s,
            )

        return samples
