"""
MDDPredictor: end-to-end inference pipeline for Japanese Mispronunciation Detection.

This module loads a trained :class:`~src.models.mdd_model.MDDLightningModule`
checkpoint and provides single-file and batched inference returning predicted
phoneme sequences, Goodness of Pronunciation (GOP) scores, and binary MDD
labels.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn.functional as F
import torchaudio
from omegaconf import DictConfig, OmegaConf

from src.models.heads import GOPScoringHead
from src.models.mdd_model import MDDLightningModule
from src.utils.japanese_phonemes import JapanesePhonemeSet

logger = logging.getLogger(__name__)

# Minimum number of raw samples required by Wav2Vec2's 7-layer CNN encoder.
_MIN_WAV2VEC2_SAMPLES: int = 400


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PhonemeDetail:
    """Detail record for a single phoneme in the prediction."""

    phoneme: str
    """Predicted IPA symbol."""

    log_prob: float
    """Mean log-posterior or GOP value associated with this position."""

    gop_score: float
    """Goodness of Pronunciation (margin GOP) score (higher = better)."""

    is_correct: bool
    """Whether the phoneme meets or exceeds the GOP threshold."""

    canonical: Optional[str] = None
    """Expected phoneme from the canonical sequence (``None`` when omitted)."""


@dataclass
class MDDResult:
    """Structured output of a single-utterance inference pass.

    Attributes:
        predicted_phonemes: Space-separated string of predicted IPA phonemes.
        gop_scores: Per-phoneme GOP scores aligned to *canonical_phonemes*.
        mdd_labels: Per-phoneme binary labels (``True`` = correct).
        phoneme_details: Fine-grained per-phoneme records.
        utterance_score: Aggregate pronunciation score in ``[0.0, 100.0]``.
    """

    predicted_phonemes: str
    gop_scores: list[float] = field(default_factory=list)
    mdd_labels: list[bool] = field(default_factory=list)
    phoneme_details: list[PhonemeDetail] = field(default_factory=list)
    utterance_score: float = 0.0


# ---------------------------------------------------------------------------
# MDDPredictor
# ---------------------------------------------------------------------------


class MDDPredictor:
    """End-to-end inference pipeline for Japanese mispronunciation detection.

    Example::

        predictor = MDDPredictor("outputs/checkpoints/best.ckpt", device="auto")
        result = predictor.predict("sample.wav", canonical_phonemes="k o N n i tɕ i w a")
        print(result.predicted_phonemes, result.utterance_score)

    Args:
        checkpoint_path: Path to a PyTorch Lightning checkpoint (``.ckpt``).
        device: Torch device string (``"auto"``, ``"cpu"``, ``"cuda"``, …).
        cfg: Optional Hydra / OmegaConf config overriding checkpoint hparams.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cpu",
        cfg: Optional[DictConfig] = None,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        ckpt_path = Path(checkpoint_path)
        logger.info("Loading checkpoint from %s onto %s", ckpt_path, self.device)

        # The checkpoint's saved hyperparameters define the model architecture.
        # Do not pass the runtime Hydra config to load_from_checkpoint: Lightning
        # merges kwargs into checkpoint hyperparameters, and inserting an
        # OmegaConf DictConfig there can fail (then trigger a costly second load).
        load_kwargs: dict[str, Any] = {"map_location": self.device, "weights_only": False}

        try:
            self.model: MDDLightningModule = MDDLightningModule.load_from_checkpoint(
                str(ckpt_path),
                **load_kwargs,
            )
        except (torch.cuda.OutOfMemoryError, MemoryError):
            # Retrying an OOM by loading the same checkpoint again can exhaust
            # GPU/host memory further; surface the original resource failure.
            raise
        except Exception:
            if not ckpt_path.exists():
                raise
            raw_ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            resolved_cfg = (
                cfg
                if cfg is not None
                else OmegaConf.create(raw_ckpt.get("hyper_parameters", {}))
            )
            self.model = MDDLightningModule(resolved_cfg)
            self.model.load_state_dict(raw_ckpt["state_dict"], strict=True)
            del raw_ckpt
        self.model.to(self.device)
        self.model.eval()
        self.model.freeze()

        model_cfg: DictConfig = (
            cfg if cfg is not None else getattr(self.model, "cfg", OmegaConf.create())
        )

        # Load persisted vocabulary if present, otherwise use default inventory.
        vocab_path = OmegaConf.select(model_cfg, "data.phoneme_vocab_path", default=None)
        if vocab_path is not None and Path(str(vocab_path)).exists():
            self.phoneme_set = JapanesePhonemeSet.load_vocab(vocab_path)
        else:
            self.phoneme_set = JapanesePhonemeSet()

        self.blank_id: int = int(
            getattr(
                self.phoneme_set,
                "blank_id",
                self.phoneme_set.phoneme_to_id.get("<blank>", 1),
            )
        )
        self.unk_id: int = int(
            getattr(
                self.phoneme_set,
                "unk_id",
                self.phoneme_set.phoneme_to_id.get("<unk>", 2),
            )
        )

        # Resolve GOP threshold, sample rate, and decoding beam size from config.
        default_thresh = OmegaConf.select(model_cfg, "model.mdd_threshold", default=-5.0)
        self.gop_threshold: float = float(
            OmegaConf.select(model_cfg, "inference.gop_threshold", default=default_thresh)
        )
        self.sample_rate: int = int(
            OmegaConf.select(model_cfg, "data.sample_rate", default=16_000)
        )
        self.beam_size: int = int(
            OmegaConf.select(model_cfg, "inference.beam_size", default=1)
        )

        logger.info(
            "MDDPredictor ready on %s (gop_threshold=%.2f, sr=%d, beam_size=%d)",
            self.device,
            self.gop_threshold,
            self.sample_rate,
            self.beam_size,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def predict(
        self,
        audio_path: Union[str, Path],
        canonical_phonemes: Optional[str] = None,
    ) -> MDDResult:
        """Run end-to-end inference on a single audio file.

        Args:
            audio_path: Path to a WAV audio file.
            canonical_phonemes: Optional space-separated canonical IPA sequence
                (e.g. ``"k o N n i tɕ i w a"``).  When provided, per-phoneme
                GOP scores and MDD labels are computed against this sequence.

        Returns:
            An :class:`MDDResult` instance containing predicted phonemes, GOP
            scores, MDD labels, per-phoneme details, and utterance score.
        """
        with torch.no_grad():
            waveform = self._load_audio(audio_path)
            input_values = self._preprocess(waveform)
            attention_mask = torch.ones_like(input_values, dtype=torch.long)

            logits = self.model(input_values, attention_mask=attention_mask)
            predicted_phonemes = self._decode(logits)

            canonical_list = (
                canonical_phonemes.strip().split() if canonical_phonemes else []
            )
            canonical_ids: Optional[list[int]] = (
                [
                    self.phoneme_set.phoneme_to_id.get(p, self.unk_id)
                    for p in canonical_list
                ]
                if canonical_list
                else None
            )

            gop_scores = self._compute_gop(logits, canonical_ids)
            mdd_labels = [s >= self.gop_threshold for s in gop_scores]

            phoneme_details = self._build_details(
                predicted=predicted_phonemes.split() if predicted_phonemes else [],
                gop_scores=gop_scores,
                mdd_labels=mdd_labels,
                canonical=canonical_list,
            )
            utterance_score = self._utterance_score(gop_scores)

        return MDDResult(
            predicted_phonemes=predicted_phonemes,
            gop_scores=gop_scores,
            mdd_labels=mdd_labels,
            phoneme_details=phoneme_details,
            utterance_score=utterance_score,
        )

    @torch.inference_mode()
    def predict_batch(
        self,
        audio_paths: Sequence[Union[str, Path]],
        canonical_phonemes_list: Sequence[Optional[str]],
    ) -> list[MDDResult]:
        """Run inference across multiple audio files.

        Processes files sequentially to avoid padding artifacts across
        widely varying utterance durations.

        Args:
            audio_paths: Sequence of paths to audio files.
            canonical_phonemes_list: Matching canonical phoneme strings (or
                ``None`` entries where no reference is available).

        Returns:
            List of :class:`MDDResult` instances, one per input file.
        """
        if len(audio_paths) != len(canonical_phonemes_list):
            raise ValueError(
                f"Length mismatch: {len(audio_paths)} audio paths vs "
                f"{len(canonical_phonemes_list)} canonical sequences."
            )

        results: list[MDDResult] = []
        for path, canonical in zip(audio_paths, canonical_phonemes_list):
            try:
                results.append(self.predict(path, canonical))
            except Exception:
                logger.exception("Failed to run inference on %s", path)
                results.append(MDDResult(predicted_phonemes="", utterance_score=0.0))

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_audio(self, path: Union[str, Path]) -> torch.Tensor:
        """Load an audio file, downmix to mono, and resample if needed.

        Args:
            path: Filesystem path to an audio file.

        Returns:
            1-D float tensor of shape ``(num_samples,)``.
        """
        audio_path = Path(path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        waveform, sr = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.sample_rate,
            )
            waveform = resampler(waveform)

        return waveform.squeeze(0).to(dtype=torch.float32)

    def _preprocess(self, waveform: torch.Tensor) -> torch.Tensor:
        """Normalize waveform to zero-mean unit-variance and add batch dimension.

        Matches ``Wav2Vec2FeatureExtractor`` normalization used during training
        and pads ultra-short clips so the CNN feature encoder never errors.

        Args:
            waveform: 1-D float waveform tensor.

        Returns:
            Normalized tensor of shape ``(1, T_samples)`` on ``self.device``.
        """
        if waveform.numel() == 0:
            raise ValueError("Cannot preprocess an empty waveform.")

        if waveform.numel() < _MIN_WAV2VEC2_SAMPLES:
            waveform = F.pad(waveform, (0, _MIN_WAV2VEC2_SAMPLES - waveform.numel()))

        mean = waveform.mean()
        std = (
            waveform.std(unbiased=False)
            if waveform.numel() > 1
            else torch.tensor(0.0, device=waveform.device, dtype=waveform.dtype)
        )
        normalized = (waveform - mean) / (std + 1e-7)
        return normalized.unsqueeze(0).to(self.device)

    def _decode(self, logits: torch.Tensor) -> str:
        """Decode CTC logits into a space-separated IPA phoneme string.

        Args:
            logits: Tensor of shape ``(1, T_frames, num_phonemes)``.

        Returns:
            Space-separated decoded IPA phonemes.
        """
        if self.beam_size > 1 and hasattr(self.model, "beam_decode"):
            decoded_ids: list[int] = self.model.beam_decode(
                logits, beam_size=self.beam_size
            )[0]
        else:
            pred_ids = logits.argmax(dim=-1).squeeze(0).tolist()
            decoded_ids = []
            prev: Optional[int] = None
            for idx in pred_ids:
                if idx != prev:
                    if idx != self.blank_id:
                        decoded_ids.append(idx)
                    prev = idx

        id_map = self.phoneme_set.id_to_phoneme
        phonemes = [id_map.get(i, "<unk>") for i in decoded_ids]
        return " ".join(phonemes)

    def _compute_gop(
        self,
        logits: torch.Tensor,
        canonical: Optional[Union[str, Sequence[int]]],
    ) -> list[float]:
        """Compute margin-based Goodness of Pronunciation (GOP) scores.

        Follows :class:`~src.models.heads.GOPScoringHead`::

            GOP(p) = mean_t [ log P(p | o_t) - max_{q != p} log P(q | o_t) ]

        Args:
            logits: Logits tensor of shape ``(1, T_frames, V)`` or ``(T_frames, V)``.
            canonical: Canonical phoneme sequence as a space-separated string or
                a sequence of phoneme IDs.

        Returns:
            List of float GOP scores aligned to *canonical*.
        """
        if canonical is None:
            return []

        if isinstance(canonical, str):
            tokens = canonical.strip().split()
            canonical_ids = [
                self.phoneme_set.phoneme_to_id.get(p, self.unk_id) for p in tokens
            ]
        else:
            canonical_ids = list(canonical)

        if not canonical_ids:
            return []

        if logits.dim() == 2:
            logits = logits.unsqueeze(0)

        num_frames = logits.size(1)
        num_phonemes = len(canonical_ids)
        if num_frames == 0:
            return [-100.0] * num_phonemes

        # Always align and score through GOPScoringHead (CTC Viterbi forced alignment)
        # so inference matches evaluation and avoids NaN/Inf.
        gop_head = getattr(self.model, "gop_head", None)
        if gop_head is None:
            gop_head = GOPScoringHead(
                num_phonemes=logits.size(-1),
                blank_id=self.blank_id,
            )
        input_lengths = torch.tensor([num_frames], dtype=torch.long, device=logits.device)
        scores_tensor = gop_head(logits, [canonical_ids], input_lengths)[0]
        return [
            float(x) if math.isfinite(x) else -100.0 for x in scores_tensor.tolist()
        ]

    def _build_details(
        self,
        predicted: list[str],
        gop_scores: list[float],
        mdd_labels: list[bool],
        canonical: list[str],
    ) -> list[PhonemeDetail]:
        """Construct per-phoneme detail records aligned to canonical or predicted."""
        if canonical:
            details: list[PhonemeDetail] = []
            for i, can_ph in enumerate(canonical):
                pred_ph = predicted[i] if i < len(predicted) else "<eps>"
                gop = gop_scores[i] if i < len(gop_scores) else -100.0
                correct = mdd_labels[i] if i < len(mdd_labels) else False
                details.append(
                    PhonemeDetail(
                        phoneme=pred_ph,
                        log_prob=gop,
                        gop_score=gop,
                        is_correct=correct,
                        canonical=can_ph,
                    )
                )
            return details

        return [
            PhonemeDetail(
                phoneme=pred_ph,
                log_prob=0.0,
                gop_score=0.0,
                is_correct=True,
                canonical=None,
            )
            for pred_ph in predicted
        ]

    @staticmethod
    def _utterance_score(gop_scores: list[float]) -> float:
        """Map mean margin GOP scores into a ``[0.0, 100.0]`` quality score.

        Uses a smooth logistic curve centered at ``gop_threshold = -5.0`` so
        that native-like positive/near-zero margins approach 90–100, borderline
        margins around ``-5.0`` score ~50, and strongly negative margins drop
        toward 0.
        """
        if not gop_scores:
            return 0.0
        mean_gop = sum(gop_scores) / len(gop_scores)
        exponent = -0.5 * (mean_gop + 5.0)
        if exponent > 60.0:
            return 0.0
        if exponent < -60.0:
            return 100.0
        score = 100.0 / (1.0 + math.exp(exponent))
        return max(0.0, min(100.0, round(score, 2)))
