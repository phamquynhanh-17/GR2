"""
AudioAugmentor – configurable augmentation pipeline for speech audio.

All augmentations operate on 1-D ``torch.Tensor`` waveforms and respect a
per-augmentation probability so that each transform is applied stochastically.

Supported transforms
--------------------
* **SpecAugment** – frequency and time masking applied in the waveform domain
  (via STFT → mask → iSTFT) for compatibility with raw-waveform pipelines.
* **Speed perturbation** – resamples the waveform to simulate speed changes
  (0.9×–1.1× by default or sampled from explicit ``factors``).
* **Additive noise** – mixes background noise (from ``noise_dir`` when
  available, or Gaussian white noise fallback) at a random SNR.
* **Volume perturbation** – random gain change in dB.
* **Time shift** – circular shift by a random number of samples.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torchaudio

logger = logging.getLogger(__name__)


# =====================================================================
# Helpers
# =====================================================================


def _to_plain_dict(cfg: Any) -> dict[str, Any]:
    """Convert an OmegaConf DictConfig or Mapping into a plain dict."""
    if cfg is None:
        return {}
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            resolved = OmegaConf.to_container(cfg, resolve=True)
            return dict(resolved) if isinstance(resolved, Mapping) else {}
    except ImportError:
        pass
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError(f"Expected dict or DictConfig, got {type(cfg).__name__}")


# =====================================================================
# Individual augmentation transforms
# =====================================================================


@dataclass
class _AugmentBase:
    """Mixin providing a probability gate."""

    prob: float = 0.5

    def should_apply(self) -> bool:
        return random.random() < self.prob


@dataclass
class SpeedPerturbation(_AugmentBase):
    """Change playback speed by resampling.

    Parameters
    ----------
    min_speed : float
        Lower bound of speed factor (e.g. 0.9) when ``factors`` is None.
    max_speed : float
        Upper bound of speed factor (e.g. 1.1) when ``factors`` is None.
    factors : list[float] | None
        Optional discrete list of speed factors (e.g. ``[0.9, 1.0, 1.1]``).
    """

    min_speed: float = 0.9
    max_speed: float = 1.1
    factors: list[float] | None = None

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if waveform.numel() == 0 or not self.should_apply():
            return waveform

        if self.factors:
            speed = float(random.choice(self.factors))
        else:
            speed = random.uniform(self.min_speed, self.max_speed)

        if abs(speed - 1.0) < 1e-6 or speed <= 0:
            return waveform

        # Resample from an intermediate rate back to sr to change speed
        # without altering the output sample rate.
        orig_freq = max(1, int(round(sr * speed)))
        resampler = torchaudio.transforms.Resample(
            orig_freq=orig_freq, new_freq=sr
        )
        return resampler(waveform.float().unsqueeze(0)).squeeze(0)


@dataclass
class AdditiveNoise(_AugmentBase):
    """Add background or Gaussian noise at a random SNR.

    Parameters
    ----------
    min_snr_db : float
        Minimum signal-to-noise ratio in dB.
    max_snr_db : float
        Maximum signal-to-noise ratio in dB.
    noise_dir : str | Path | None
        Optional directory containing noise audio files (``.wav``, ``.flac``,
        ``.ogg``).  Falls back to Gaussian noise if missing or empty.
    """

    min_snr_db: float = 10.0
    max_snr_db: float = 30.0
    noise_dir: str | Path | None = None
    _noise_files: list[Path] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.noise_dir is not None:
            noise_path = Path(self.noise_dir)
            if noise_path.is_dir():
                exts = {".wav", ".flac", ".ogg"}
                self._noise_files = sorted(
                    p for p in noise_path.rglob("*") if p.suffix.lower() in exts
                )
                if not self._noise_files:
                    logger.debug(
                        "No audio files in noise_dir=%s; falling back to Gaussian noise.",
                        noise_path,
                    )

    def _sample_noise(self, num_samples: int, sr: int, template: torch.Tensor) -> torch.Tensor:
        """Load and align a random noise clip, or synthesize Gaussian noise."""
        if self._noise_files:
            noise_file = random.choice(self._noise_files)
            try:
                noise_wav, noise_sr = torchaudio.load(str(noise_file))
                if noise_wav.shape[0] > 1:
                    noise_wav = noise_wav.mean(dim=0, keepdim=True)
                if noise_sr != sr:
                    noise_wav = torchaudio.transforms.Resample(
                        orig_freq=noise_sr, new_freq=sr
                    )(noise_wav)
                noise_1d = noise_wav.squeeze(0).to(
                    device=template.device, dtype=template.dtype
                )
                if noise_1d.numel() > 0:
                    if noise_1d.numel() < num_samples:
                        repeats = (num_samples // noise_1d.numel()) + 1
                        noise_1d = noise_1d.repeat(repeats)
                    max_start = noise_1d.numel() - num_samples
                    start = random.randint(0, max_start) if max_start > 0 else 0
                    return noise_1d[start : start + num_samples]
            except Exception as exc:
                logger.warning("Failed to load noise file %s: %s", noise_file, exc)

        return torch.randn_like(template)

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if waveform.numel() == 0 or not self.should_apply():
            return waveform

        signal_power = waveform.pow(2).mean()
        if signal_power <= 0:
            return waveform

        snr_db = random.uniform(self.min_snr_db, self.max_snr_db)
        noise = self._sample_noise(waveform.shape[0], sr, waveform)
        raw_noise_power = noise.pow(2).mean()
        if raw_noise_power <= 0:
            return waveform

        target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        scale = (target_noise_power / raw_noise_power).sqrt()
        return waveform + noise * scale


@dataclass
class VolumePerturbation(_AugmentBase):
    """Apply a random gain change in dB.

    Parameters
    ----------
    min_gain_db : float
        Minimum gain in dB (negative = quieter).
    max_gain_db : float
        Maximum gain in dB (positive = louder).
    """

    min_gain_db: float = -6.0
    max_gain_db: float = 6.0

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if waveform.numel() == 0 or not self.should_apply():
            return waveform

        gain_db = random.uniform(self.min_gain_db, self.max_gain_db)
        gain_linear = 10.0 ** (gain_db / 20.0)
        return waveform * gain_linear


@dataclass
class TimeShift(_AugmentBase):
    """Circularly shift the waveform by a random amount.

    Parameters
    ----------
    max_shift_ms : float
        Maximum absolute shift in milliseconds.
    """

    max_shift_ms: float = 50.0

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if waveform.numel() == 0 or not self.should_apply():
            return waveform

        max_shift_samples = int(sr * self.max_shift_ms / 1000.0)
        if max_shift_samples <= 0:
            return waveform

        shift = random.randint(-max_shift_samples, max_shift_samples)
        return torch.roll(waveform, shifts=shift, dims=0)


@dataclass
class SpecAugment(_AugmentBase):
    """Frequency & time masking in the waveform domain.

    The waveform is converted to a complex spectrogram, random contiguous
    bands are zeroed, and the signal is reconstructed via iSTFT.

    Parameters
    ----------
    freq_mask_param : int
        Maximum number of consecutive frequency bins to mask.
    time_mask_param : int
        Maximum number of consecutive time frames to mask.
    num_freq_masks : int
        Number of frequency masks to apply.
    num_time_masks : int
        Number of time masks to apply.
    """

    freq_mask_param: int = 27
    time_mask_param: int = 50
    num_freq_masks: int = 2
    num_time_masks: int = 2

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if not self.should_apply():
            return waveform

        n_fft = 512
        hop_length = 160
        win_length = 400

        if waveform.numel() < n_fft:
            return waveform

        window = torch.hann_window(win_length, device=waveform.device)
        spec = torch.stft(
            waveform.float(),
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
        )

        num_freq, num_time = spec.shape
        if num_freq < 2 or num_time < 2:
            return waveform

        # Frequency masking.
        max_f = min(self.freq_mask_param, num_freq - 1)
        if max_f > 0:
            for _ in range(self.num_freq_masks):
                f = random.randint(0, max_f)
                f0 = random.randint(0, num_freq - f)
                spec[f0 : f0 + f, :] = 0.0

        # Time masking.
        max_t = min(self.time_mask_param, num_time - 1)
        if max_t > 0:
            for _ in range(self.num_time_masks):
                t = random.randint(0, max_t)
                t0 = random.randint(0, num_time - t)
                spec[:, t0 : t0 + t] = 0.0

        augmented = torch.istft(
            spec,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            length=waveform.shape[0],
        )

        return augmented.to(dtype=waveform.dtype)


# =====================================================================
# Main augmentation pipeline
# =====================================================================


@dataclass
class AudioAugmentor:
    """Composable augmentation pipeline.

    Applies a sequence of augmentation transforms in order.  Each
    transform decides independently whether to fire according to its
    own probability.

    Parameters
    ----------
    transforms : list
        Ordered list of augmentation callables.  Each must accept
        ``(waveform: Tensor, sr: int)`` and return a ``Tensor``.
    """

    transforms: list[Any] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: Any) -> AudioAugmentor:
        """Build an augmentor from either a nested Hydra config or a flat dict.

        Supports:
        1. Nested Hydra config (``configs/data/japanese_mdd.yaml``)::

            enabled: true
            specaugment:
              enabled: true
              freq_masks: 2
              freq_mask_max_width: 27
              time_masks: 2
              time_mask_max_width: 100
            noise:
              enabled: true
              noise_dir: "data/noise"
              snr_range: [5, 20]
              probability: 0.5
            speed_perturb:
              enabled: true
              factors: [0.9, 1.0, 1.1]
              probability: 0.5

        2. Flat config dict::

            {
                "speed_perturb": {"prob": 0.5, "min_speed": 0.9, "max_speed": 1.1},
                "additive_noise": {"prob": 0.3, "min_snr_db": 10, "max_snr_db": 30},
                "volume_perturb": {"prob": 0.5, "min_gain_db": -6, "max_gain_db": 6},
                "time_shift": {"prob": 0.3, "max_shift_ms": 50},
                "spec_augment": {
                    "prob": 0.8,
                    "freq_mask_param": 27,
                    "time_mask_param": 50,
                    "num_freq_masks": 2,
                    "num_time_masks": 2,
                },
            }

        Returns
        -------
        AudioAugmentor
        """
        plain_cfg = _to_plain_dict(cfg)
        if not plain_cfg or not plain_cfg.get("enabled", True):
            return cls(transforms=[])

        transforms: list[Any] = []
        for name, raw_params in plain_cfg.items():
            if name == "enabled":
                continue
            if not isinstance(raw_params, Mapping):
                logger.warning("Augmentation entry '%s' is not a mapping – skipping.", name)
                continue

            params = dict(raw_params)
            if not params.pop("enabled", True):
                logger.debug("Augmentation '%s' is disabled – skipping.", name)
                continue

            # Normalise shared probability key.
            if "probability" in params and "prob" not in params:
                params["prob"] = params.pop("probability")
            else:
                params.pop("probability", None)

            if name == "speed_perturb":
                factors = params.pop("factors", None)
                if factors is not None:
                    params["factors"] = [float(f) for f in factors]
                transforms.append(SpeedPerturbation(**params))

            elif name in ("additive_noise", "noise"):
                snr_range = params.pop("snr_range", None)
                if snr_range is not None:
                    if len(snr_range) != 2:
                        raise ValueError(f"snr_range must have 2 elements, got {snr_range}")
                    params.setdefault("min_snr_db", float(snr_range[0]))
                    params.setdefault("max_snr_db", float(snr_range[1]))
                transforms.append(AdditiveNoise(**params))

            elif name in ("volume_perturb", "volume"):
                transforms.append(VolumePerturbation(**params))

            elif name == "time_shift":
                transforms.append(TimeShift(**params))

            elif name in ("spec_augment", "specaugment"):
                if "freq_masks" in params and "num_freq_masks" not in params:
                    params["num_freq_masks"] = params.pop("freq_masks")
                if "freq_mask_max_width" in params and "freq_mask_param" not in params:
                    params["freq_mask_param"] = params.pop("freq_mask_max_width")
                if "time_masks" in params and "num_time_masks" not in params:
                    params["num_time_masks"] = params.pop("time_masks")
                if "time_mask_max_width" in params and "time_mask_param" not in params:
                    params["time_mask_param"] = params.pop("time_mask_max_width")
                # In Hydra specaugment blocks with enabled=true and no explicit prob,
                # apply SpecAugment on every utterance.
                if name == "specaugment" and "prob" not in params:
                    params["prob"] = 1.0
                transforms.append(SpecAugment(**params))

            else:
                logger.warning("Unknown augmentation '%s' – skipping.", name)
                continue

            logger.debug("Added augmentation: %s(%s)", name, params)

        return cls(transforms=transforms)

    # ------------------------------------------------------------------
    # Callable
    # ------------------------------------------------------------------

    def __call__(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Apply all transforms sequentially.

        Parameters
        ----------
        waveform : torch.Tensor
            1-D raw audio tensor.
        sr : int
            Sample rate.

        Returns
        -------
        torch.Tensor
            Augmented waveform (1-D, same dtype).
        """
        for transform in self.transforms:
            waveform = transform(waveform, sr)
        return waveform
