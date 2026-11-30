"""
AudioPreprocessor – thin wrapper around HuggingFace Wav2Vec2Processor.

Handles resampling, waveform normalisation, and both single-sample and
batch feature extraction, producing tensors ready for wav2vec2 models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torchaudio
from transformers import Wav2Vec2Processor

logger = logging.getLogger(__name__)

# Default sample rate expected by wav2vec2 models.
_TARGET_SR: int = 16_000


def _extract_field(encoded: Any, key: str) -> torch.Tensor | None:
    """Safely extract a tensor field from a BatchFeature, dict, or mock."""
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


@dataclass
class AudioPreprocessor:
    """Extracts model-ready features from raw audio waveforms.

    Parameters
    ----------
    processor : Wav2Vec2Processor
        Pre-trained HuggingFace processor (tokenizer + feature extractor).
    target_sr : int
        Target sample rate.  Audio at a different rate is resampled.
    normalize : bool
        If *True* the waveform is peak-normalised to [-1, 1] before
        feature extraction.
    """

    processor: Wav2Vec2Processor
    target_sr: int = _TARGET_SR
    normalize: bool = True

    # Cache resamplers keyed by source sample rate to avoid repeated init.
    _resamplers: dict[int, torchaudio.transforms.Resample] = field(
        default_factory=dict, init=False, repr=False
    )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_audio(
        self,
        waveform: torch.Tensor,
        sr: int,
    ) -> dict[str, torch.Tensor]:
        """Process a single waveform.

        Parameters
        ----------
        waveform : torch.Tensor
            Raw audio tensor of shape ``(channels, num_samples)`` or
            ``(num_samples,)``.
        sr : int
            Source sample rate of *waveform*.

        Returns
        -------
        dict
            ``input_values`` – ``(1, T)`` float tensor,
            ``attention_mask`` – ``(1, T)`` long tensor.
        """
        waveform = self._prepare(waveform, sr)

        encoded = self.processor(
            waveform.numpy(),
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=False,
        )

        input_values = _extract_field(encoded, "input_values")
        if input_values is None:
            raise KeyError("Processor output did not contain 'input_values' tensor.")
        attention_mask = _extract_field(encoded, "attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones(input_values.shape, dtype=torch.long)

        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
        }

    def process_batch(
        self,
        waveforms: Sequence[torch.Tensor],
        sample_rates: Sequence[int],
    ) -> dict[str, torch.Tensor]:
        """Process a batch of waveforms with dynamic padding.

        Parameters
        ----------
        waveforms : sequence of torch.Tensor
            Each element is a 1-D or 2-D raw audio tensor.
        sample_rates : sequence of int
            Per-waveform sample rates.

        Returns
        -------
        dict
            ``input_values`` – ``(B, T_max)`` padded float tensor,
            ``attention_mask`` – ``(B, T_max)`` long tensor (1 = real, 0 = pad).
        """
        if len(waveforms) != len(sample_rates):
            raise ValueError(
                f"Length mismatch: {len(waveforms)} waveforms vs "
                f"{len(sample_rates)} sample rates."
            )

        prepared = [
            self._prepare(w, sr).numpy()
            for w, sr in zip(waveforms, sample_rates)
        ]

        encoded = self.processor(
            prepared,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding="longest",
        )

        input_values = _extract_field(encoded, "input_values")
        if input_values is None:
            raise KeyError("Processor output did not contain 'input_values' tensor.")
        attention_mask = _extract_field(encoded, "attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones(input_values.shape, dtype=torch.long)

        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Ensure mono, resample, normalise.  Returns a 1-D tensor."""
        # Ensure 2-D (channels, samples).
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Downmix to mono.
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed.
        if sr != self.target_sr:
            waveform = self._get_resampler(sr)(waveform)

        # Remove channel dim → (num_samples,).
        waveform = waveform.squeeze(0)

        # Peak normalisation.
        if self.normalize:
            peak = waveform.abs().max()
            if peak > 0:
                waveform = waveform / peak

        return waveform

    def _get_resampler(
        self, orig_sr: int
    ) -> torchaudio.transforms.Resample:
        """Return a cached resampler for *orig_sr* → *target_sr*."""
        if orig_sr not in self._resamplers:
            self._resamplers[orig_sr] = torchaudio.transforms.Resample(
                orig_freq=orig_sr, new_freq=self.target_sr
            )
            logger.debug(
                "Created resampler %d → %d Hz", orig_sr, self.target_sr
            )
        return self._resamplers[orig_sr]
