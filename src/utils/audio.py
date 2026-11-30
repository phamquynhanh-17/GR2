"""
AudioUtils – static utility methods for audio I/O and processing.

All methods rely on :mod:`torchaudio` for loading, saving, and
resampling, so the underlying backends (SoX, SoundFile, FFmpeg) are
selected automatically.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchaudio

logger = logging.getLogger(__name__)


class AudioUtils:
    """Collection of audio helper functions.

    Every method is a ``@staticmethod`` – there is no instance state.
    """

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    @staticmethod
    def load_audio(
        path: str | Path, target_sr: int = 16_000
    ) -> tuple[torch.Tensor, int]:
        """Load an audio file and resample to *target_sr*.

        Parameters
        ----------
        path : str | Path
            Path to an audio file readable by torchaudio.
        target_sr : int
            Desired sample rate.

        Returns
        -------
        waveform : torch.Tensor
            Mono waveform of shape ``(num_samples,)``.
        sr : int
            Always equal to *target_sr*.
        """
        waveform, sr = torchaudio.load(str(path))

        # Downmix to mono.
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample when necessary.
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr, new_freq=target_sr
            )
            waveform = resampler(waveform)
            sr = target_sr

        return waveform.squeeze(0), sr

    @staticmethod
    def save_audio(
        waveform: torch.Tensor,
        path: str | Path,
        sr: int = 16_000,
    ) -> None:
        """Save a waveform to disk.

        Parameters
        ----------
        waveform : torch.Tensor
            1-D or 2-D tensor.  A 1-D tensor is treated as single-channel.
        path : str | Path
            Destination file path (format inferred from extension).
        sr : int
            Sample rate.
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(path), waveform, sr)
        logger.debug("Saved audio to %s (%d Hz)", path, sr)

    @staticmethod
    def get_duration(path: str | Path) -> float:
        """Return the duration of an audio file in seconds.

        Uses ``torchaudio.info`` when available (avoiding full decoding) and
        falls back to ``torchaudio.load`` if the backend lacks metadata query
        support.

        Parameters
        ----------
        path : str | Path
            Path to an audio file.

        Returns
        -------
        float
            Duration in seconds.
        """
        if hasattr(torchaudio, "info"):
            try:
                info = torchaudio.info(str(path))
                return float(info.num_frames) / float(info.sample_rate)
            except Exception:
                pass
        waveform, sr = torchaudio.load(str(path))
        return float(waveform.shape[-1]) / float(sr)

    # ------------------------------------------------------------------
    # Signal processing
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
        """Peak-normalise a waveform to the range [-1, 1].

        Parameters
        ----------
        waveform : torch.Tensor
            Raw audio tensor (any shape).

        Returns
        -------
        torch.Tensor
            Normalised tensor of the same shape.
        """
        peak = waveform.abs().max()
        if peak > 0:
            return waveform / peak
        return waveform

    @staticmethod
    def trim_silence(
        waveform: torch.Tensor,
        sr: int,
        threshold_db: float = -40.0,
    ) -> torch.Tensor:
        """Trim leading and trailing silence from a waveform.

        Silence is defined as contiguous frames whose energy is below
        *threshold_db* relative to the peak.

        Parameters
        ----------
        waveform : torch.Tensor
            1-D audio tensor.
        sr : int
            Sample rate (used for frame-size calculation).
        threshold_db : float
            Silence threshold in dB below peak.

        Returns
        -------
        torch.Tensor
            Trimmed 1-D tensor.
        """
        if waveform.dim() == 1:
            waveform_2d = waveform.unsqueeze(0)
        else:
            waveform_2d = waveform

        # Use torchaudio's Vad (Voice Activity Detection) or manual energy.
        # Manual approach: compute frame energies, find voiced region.
        frame_length = int(sr * 0.025)  # 25 ms frames
        hop_length = int(sr * 0.010)    # 10 ms hop

        # Compute per-frame RMS energy.
        num_samples = waveform_2d.shape[-1]
        if num_samples < frame_length:
            return waveform

        # Unfold into frames.
        frames = waveform_2d.squeeze(0).unfold(0, frame_length, hop_length)
        rms = frames.pow(2).mean(dim=-1).sqrt()

        # Threshold in linear amplitude.
        peak_rms = rms.max()
        if peak_rms == 0:
            return waveform
        threshold_linear = peak_rms * (10.0 ** (threshold_db / 20.0))

        # Find first and last frame above threshold.
        active = (rms >= threshold_linear).nonzero(as_tuple=True)[0]
        if len(active) == 0:
            return waveform

        start_frame = active[0].item()
        end_frame = active[-1].item()

        start_sample = start_frame * hop_length
        end_sample = min(
            end_frame * hop_length + frame_length, num_samples
        )

        return waveform[..., start_sample:end_sample]

    @staticmethod
    def compute_snr(signal: torch.Tensor, noise: torch.Tensor) -> float:
        """Compute Signal-to-Noise Ratio in dB.

        Parameters
        ----------
        signal : torch.Tensor
            Clean signal tensor.
        noise : torch.Tensor
            Noise tensor (same shape as *signal*).

        Returns
        -------
        float
            SNR in decibels.
        """
        signal_power = signal.pow(2).mean()
        noise_power = noise.pow(2).mean()
        if noise_power == 0:
            return float("inf")
        snr = 10.0 * torch.log10(signal_power / noise_power)
        return snr.item()
