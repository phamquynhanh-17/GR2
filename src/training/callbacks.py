"""
Custom PyTorch Lightning callbacks for Japanese MDD training.

Provides:
- :class:`GradualUnfreezingCallback`: Epoch/step-based gradual unfreezing of
  Wav2Vec2 transformer layers.
- :class:`MetricLoggerCallback`: Detailed per-phoneme metrics and confusion
  matrix visualization logged to W&B / TensorBoard at validation epoch end.
- :class:`ExamplePredictionCallback`: Logs audio, canonical phonemes, predicted
  phonemes, and GOP scores to W&B at the end of each validation epoch.
- :class:`MDDCallbacks`: Factory/container helper to instantiate callbacks from
  Hydra config.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Optional

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf

from src.utils.japanese_phonemes import JapanesePhonemeSet

logger = logging.getLogger(__name__)


def _find_wandb_logger(trainer: pl.Trainer) -> Any | None:
    """Return the active WandbLogger from ``trainer`` if one is attached."""
    loggers = list(getattr(trainer, "loggers", []) or [])
    if getattr(trainer, "logger", None) is not None and trainer.logger not in loggers:
        loggers.append(trainer.logger)

    for lg in loggers:
        if type(lg).__name__ == "WandbLogger":
            return lg
    return None


def _find_tb_logger(trainer: pl.Trainer) -> Any | None:
    """Return the active TensorBoardLogger from ``trainer`` if attached."""
    loggers = list(getattr(trainer, "loggers", []) or [])
    if getattr(trainer, "logger", None) is not None and trainer.logger not in loggers:
        loggers.append(trainer.logger)

    for lg in loggers:
        if type(lg).__name__ == "TensorBoardLogger":
            return lg
    return None


# ======================================================================
# 1. Gradual Unfreezing Callback
# ======================================================================


class GradualUnfreezingCallback(pl.Callback):
    """Gradually unfreeze Wav2Vec2 transformer layers during fine-tuning.

    Supports both:
    - **Epoch-based progressive unfreezing**: Starting at ``unfreeze_at_epoch``,
      unfreeze ``layers_per_epoch`` transformer layers from top (closest to the
      CTC head) to bottom each epoch.  If ``layers_per_epoch`` is ``None``, all
      transformer layers are unfrozen at once when reaching ``unfreeze_at_epoch``.
    - **Step-based unfreezing**: Unfreeze the base transformer model once
      ``trainer.global_step >= unfreeze_at_step``.

    Note that the CNN feature extractor remains frozen when
    ``keep_feature_encoder_frozen=True``.

    Args:
        unfreeze_at_epoch: Epoch index at which to begin unfreezing transformer
            layers (``None`` disables epoch-triggered unfreezing).
        unfreeze_at_step: Global step threshold at which to unfreeze the entire
            transformer encoder (``None`` disables step-triggered unfreezing).
        layers_per_epoch: Number of transformer layers to unfreeze per epoch
            from top to bottom.  ``None`` unfreezes all layers immediately.
        keep_feature_encoder_frozen: Whether to keep the CNN feature extractor
            frozen after unfreezing the transformer.
    """

    def __init__(
        self,
        unfreeze_at_epoch: Optional[int] = None,
        unfreeze_at_step: Optional[int] = None,
        layers_per_epoch: Optional[int] = None,
        keep_feature_encoder_frozen: bool = True,
    ) -> None:
        super().__init__()
        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.unfreeze_at_step = unfreeze_at_step
        self.layers_per_epoch = layers_per_epoch
        self.keep_feature_encoder_frozen = keep_feature_encoder_frozen
        self._fully_unfrozen: bool = False
        self._unfrozen_layer_count: int = 0

    def on_train_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Check whether transformer layers should be unfrozen this epoch."""
        if self._fully_unfrozen:
            return

        encoder = getattr(pl_module, "encoder", None)
        if encoder is None:
            return

        current_epoch = trainer.current_epoch

        # Step-based check at epoch boundary.
        if (
            self.unfreeze_at_step is not None
            and trainer.global_step >= self.unfreeze_at_step
        ):
            self._unfreeze_all_transformer(encoder, pl_module)
            return

        if self.unfreeze_at_epoch is None or current_epoch < self.unfreeze_at_epoch:
            return

        # All at once if layers_per_epoch is unset.
        if self.layers_per_epoch is None or self.layers_per_epoch <= 0:
            self._unfreeze_all_transformer(encoder, pl_module)
            return

        # Progressive top-down layer unfreezing.
        layers = self._get_transformer_layers(encoder)
        if not layers:
            self._unfreeze_all_transformer(encoder, pl_module)
            return

        epochs_since_start = current_epoch - self.unfreeze_at_epoch + 1
        target_unfrozen = min(len(layers), epochs_since_start * self.layers_per_epoch)

        if target_unfrozen > self._unfrozen_layer_count:
            for layer in layers[len(layers) - target_unfrozen :]:
                for param in layer.parameters():
                    param.requires_grad = True
            self._unfrozen_layer_count = target_unfrozen
            logger.info(
                "Epoch %d: unfrozen top %d/%d transformer layers.",
                current_epoch,
                self._unfrozen_layer_count,
                len(layers),
            )

        if self._unfrozen_layer_count >= len(layers):
            self._unfreeze_all_transformer(encoder, pl_module)

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Handle exact step-based unfreezing mid-epoch if configured."""
        if self._fully_unfrozen or self.unfreeze_at_step is None:
            return

        if trainer.global_step >= self.unfreeze_at_step:
            encoder = getattr(pl_module, "encoder", None)
            if encoder is not None:
                self._unfreeze_all_transformer(encoder, pl_module)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_transformer_layers(encoder: Any) -> list[torch.nn.Module]:
        """Extract transformer encoder layers from ``SpeechEncoder``."""
        wav2vec2 = getattr(encoder, "wav2vec2", None)
        if wav2vec2 is None:
            return []
        inner_encoder = getattr(wav2vec2, "encoder", None)
        if inner_encoder is None:
            return []
        layers = getattr(inner_encoder, "layers", None)
        return list(layers) if layers is not None else []

    def _unfreeze_all_transformer(self, encoder: Any, pl_module: pl.LightningModule) -> None:
        """Unfreeze all transformer parameters via ``SpeechEncoder``."""
        if hasattr(encoder, "unfreeze_base_model"):
            encoder.unfreeze_base_model()
        if not self.keep_feature_encoder_frozen and hasattr(encoder, "wav2vec2"):
            for param in encoder.wav2vec2.feature_extractor.parameters():
                param.requires_grad = True
        if hasattr(pl_module, "_base_unfrozen"):
            pl_module._base_unfrozen = True  # type: ignore[attr-defined]
        self._fully_unfrozen = True
        logger.info("GradualUnfreezingCallback: base transformer model fully unfrozen.")


# Backwards-compatible alias matching initial design spec name.
GradualUnfreezing = GradualUnfreezingCallback


# ======================================================================
# 2. Detailed Per-Phoneme Metric & Confusion Matrix Callback
# ======================================================================


class MetricLoggerCallback(pl.Callback):
    """Logs detailed per-phoneme precision/recall/F1 and confusion matrix.

    At the end of every validation epoch:
    1. Aligns decoded phoneme sequences against reference phoneme sequences.
    2. Computes per-phoneme accuracy/F1 and logs summary statistics.
    3. Generates a phoneme confusion matrix image and logs it to W&B (and
       TensorBoard if attached).

    Args:
        phoneme_set: Optional :class:`JapanesePhonemeSet` for converting IDs to
            human-readable IPA symbols.
        top_k_phonemes: Maximum number of most frequent phonemes shown in the
            confusion matrix figure so plots remain legible.
        log_every_n_epochs: Frequency (in epochs) to render and upload the
            confusion matrix image.
    """

    def __init__(
        self,
        phoneme_set: Optional[JapanesePhonemeSet] = None,
        top_k_phonemes: int = 25,
        log_every_n_epochs: int = 1,
    ) -> None:
        super().__init__()
        self.phoneme_set = phoneme_set or JapanesePhonemeSet()
        self.top_k_phonemes = top_k_phonemes
        self.log_every_n_epochs = max(1, log_every_n_epochs)

        self._aligned_refs: list[str] = []
        self._aligned_preds: list[str] = []

    def on_validation_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Reset accumulated validation alignments at the start of each epoch."""
        self._aligned_refs.clear()
        self._aligned_preds.clear()

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Collect decoded predictions and ground-truth references from batch."""
        if not isinstance(batch, dict) or "labels" not in batch:
            return

        decoded_ids: Optional[list[list[int]]] = None
        if isinstance(outputs, dict) and "decoded_ids" in outputs:
            decoded_ids = outputs["decoded_ids"]
        elif hasattr(pl_module, "greedy_decode") and "input_values" in batch:
            with torch.no_grad():
                logits = pl_module(batch["input_values"], batch.get("attention_mask"))
                decoded_ids = pl_module.greedy_decode(logits)  # type: ignore[operator]

        if decoded_ids is None:
            return

        labels = batch["labels"]
        target_lengths = batch.get("target_lengths")
        id_map = self.phoneme_set.id_to_phoneme

        for i, pred_seq in enumerate(decoded_ids):
            if target_lengths is not None:
                ref_len = int(target_lengths[i].item())
                ref_ids = [t for t in labels[i][:ref_len].cpu().tolist() if t != -100]
            else:
                ref_ids = [t for t in labels[i].cpu().tolist() if t != -100]

            pred_syms = [id_map.get(idx, "<unk>") for idx in pred_seq]
            ref_syms = [id_map.get(idx, "<unk>") for idx in ref_ids]

            aligned_p, aligned_r = self._align_sequences(pred_syms, ref_syms)
            self._aligned_preds.extend(aligned_p)
            self._aligned_refs.extend(aligned_r)

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Compute per-phoneme metrics and upload confusion matrix image."""
        if not self._aligned_refs:
            return

        # Compute per-phoneme F1 and macro F1.
        per_phoneme_stats = self._compute_per_phoneme_stats(
            self._aligned_refs, self._aligned_preds
        )
        f1_values = [
            stats["f1"]
            for sym, stats in per_phoneme_stats.items()
            if sym != "<eps>" and stats["support"] > 0
        ]
        if f1_values:
            macro_f1 = float(sum(f1_values) / len(f1_values))
            pl_module.log("val_macro_phoneme_f1", macro_f1, sync_dist=False)

        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return

        # Only generate figures on rank 0.
        if not getattr(trainer, "is_global_zero", True):
            return

        fig = self._build_confusion_matrix_figure(self._aligned_refs, self._aligned_preds)
        if fig is None:
            return

        try:
            wandb_logger = _find_wandb_logger(trainer)
            if wandb_logger is not None:
                try:
                    import wandb

                    wandb_logger.experiment.log(
                        {
                            "val/confusion_matrix": wandb.Image(fig),
                            "epoch": trainer.current_epoch,
                        }
                    )
                except Exception as exc:  # pragma: no cover
                    logger.warning("Failed to log confusion matrix to W&B: %s", exc)

            tb_logger = _find_tb_logger(trainer)
            if tb_logger is not None and hasattr(tb_logger.experiment, "add_figure"):
                try:
                    tb_logger.experiment.add_figure(
                        "val/confusion_matrix",
                        fig,
                        global_step=trainer.global_step,
                    )
                except Exception as exc:  # pragma: no cover
                    logger.warning("Failed to log confusion matrix to TensorBoard: %s", exc)
        finally:
            try:
                import matplotlib.pyplot as plt

                plt.close(fig)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Sequence alignment & plotting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _align_sequences(
        pred: list[str],
        ref: list[str],
    ) -> tuple[list[str], list[str]]:
        """Align predicted and reference phoneme lists using Levenshtein DP.

        Insertions align against ``"<eps>"`` in the reference; deletions align
        against ``"<eps>"`` in the prediction.
        """
        m, n = len(pred), len(ref)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if pred[i - 1] == ref[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j - 1] + cost,  # match / sub
                    dp[i - 1][j] + 1,         # insertion
                    dp[i][j - 1] + 1,         # deletion
                )

        aligned_p: list[str] = []
        aligned_r: list[str] = []
        i, j = m, n
        while i > 0 or j > 0:
            if i > 0 and j > 0:
                cost = 0 if pred[i - 1] == ref[j - 1] else 1
                if dp[i][j] == dp[i - 1][j - 1] + cost:
                    aligned_p.append(pred[i - 1])
                    aligned_r.append(ref[j - 1])
                    i -= 1
                    j -= 1
                    continue
            if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                aligned_p.append(pred[i - 1])
                aligned_r.append("<eps>")
                i -= 1
            else:
                aligned_p.append("<eps>")
                aligned_r.append(ref[j - 1])
                j -= 1

        aligned_p.reverse()
        aligned_r.reverse()
        return aligned_p, aligned_r

    @staticmethod
    def _compute_per_phoneme_stats(
        refs: list[str],
        preds: list[str],
    ) -> dict[str, dict[str, float]]:
        """Compute precision, recall, F1, and support per phoneme symbol."""
        tp: Counter[str] = Counter()
        fp: Counter[str] = Counter()
        fn: Counter[str] = Counter()
        support: Counter[str] = Counter()

        for r, p in zip(refs, preds):
            support[r] += 1
            if r == p:
                tp[r] += 1
            else:
                fn[r] += 1
                fp[p] += 1

        stats: dict[str, dict[str, float]] = {}
        for sym in set(refs) | set(preds):
            tp_c = tp[sym]
            prec = tp_c / (tp_c + fp[sym]) if (tp_c + fp[sym]) > 0 else 0.0
            rec = tp_c / (tp_c + fn[sym]) if (tp_c + fn[sym]) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            stats[sym] = {
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": float(support[sym]),
            }
        return stats

    def _build_confusion_matrix_figure(
        self,
        refs: list[str],
        preds: list[str],
    ) -> Any | None:
        """Render a confusion matrix figure using matplotlib (and seaborn if available)."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import confusion_matrix
        except ImportError as exc:
            logger.warning("Cannot render confusion matrix (missing dependency): %s", exc)
            return None

        counts = Counter(refs)
        labels = [sym for sym, _ in counts.most_common(self.top_k_phonemes)]
        if not labels:
            return None

        filtered_pairs = [
            (r, p) for r, p in zip(refs, preds) if r in labels and p in labels
        ]
        if not filtered_pairs:
            return None

        y_true = [r for r, _ in filtered_pairs]
        y_pred = [p for _, p in filtered_pairs]
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Row-normalize for readability while preserving zero rows safely.
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums != 0,
        )

        fig_size = max(8.0, len(labels) * 0.45)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

        try:
            import seaborn as sns

            sns.heatmap(
                cm_norm,
                xticklabels=labels,
                yticklabels=labels,
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                square=True,
                cbar_kws={"label": "Normalized frequency"},
                ax=ax,
            )
        except ImportError:
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            fig.colorbar(im, ax=ax, label="Normalized frequency")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)

        ax.set_xlabel("Predicted Phoneme")
        ax.set_ylabel("Reference Phoneme")
        ax.set_title("Validation Phoneme Confusion Matrix (Normalized)")
        fig.tight_layout()
        return fig


# ======================================================================
# 3. Example Prediction Logger Callback
# ======================================================================


class ExamplePredictionCallback(pl.Callback):
    """Logs N qualitative validation examples (audio, canonical, predicted, GOP).

    At the end of each validation epoch, logs a W&B ``Table`` containing audio
    clips, canonical phoneme sequences, decoded phoneme predictions, and
    per-phoneme GOP scores (when available).

    Args:
        num_examples: Number of examples to log per validation epoch.
        sample_rate: Audio sample rate for W&B audio playback (default 16000 Hz).
        phoneme_set: Optional :class:`JapanesePhonemeSet` for decoding IDs.
    """

    def __init__(
        self,
        num_examples: int = 5,
        sample_rate: int = 16_000,
        phoneme_set: Optional[JapanesePhonemeSet] = None,
    ) -> None:
        super().__init__()
        self.num_examples = max(1, num_examples)
        self.sample_rate = sample_rate
        self.phoneme_set = phoneme_set or JapanesePhonemeSet()
        self._examples: list[dict[str, Any]] = []

    def on_validation_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Clear cached examples at the beginning of each validation epoch."""
        self._examples.clear()

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Capture up to ``num_examples`` samples from early validation batches."""
        if len(self._examples) >= self.num_examples or not isinstance(batch, dict):
            return

        input_values = batch.get("input_values")
        if input_values is None:
            return

        decoded_ids: Optional[list[list[int]]] = None
        gop_scores_list: list[Any] = []
        if isinstance(outputs, dict):
            decoded_ids = outputs.get("decoded_ids")
            gop_scores_list = outputs.get("gop_scores") or []

        if decoded_ids is None and hasattr(pl_module, "greedy_decode"):
            with torch.no_grad():
                logits = pl_module(input_values, batch.get("attention_mask"))
                decoded_ids = pl_module.greedy_decode(logits)  # type: ignore[operator]

        id_map = self.phoneme_set.id_to_phoneme
        labels = batch.get("labels")
        target_lengths = batch.get("target_lengths")
        canonical_strs = batch.get("canonical_phonemes")
        attention_mask = batch.get("attention_mask")

        remaining = self.num_examples - len(self._examples)
        take = min(remaining, input_values.size(0))

        for i in range(take):
            # Trim padded trailing zeros using attention_mask when available.
            wav = input_values[i].detach().cpu()
            if attention_mask is not None:
                valid_len = int(attention_mask[i].sum().item())
                if valid_len > 0:
                    wav = wav[:valid_len]

            if canonical_strs is not None and i < len(canonical_strs):
                canonical = " ".join(canonical_strs[i])
            elif labels is not None:
                if target_lengths is not None:
                    ref_ids = [
                        t
                        for t in labels[i][: int(target_lengths[i].item())].cpu().tolist()
                        if t != -100
                    ]
                else:
                    ref_ids = [t for t in labels[i].cpu().tolist() if t != -100]
                canonical = " ".join(id_map.get(idx, "<unk>") for idx in ref_ids)
            else:
                canonical = ""

            pred_seq = decoded_ids[i] if decoded_ids is not None and i < len(decoded_ids) else []
            predicted = " ".join(id_map.get(idx, "<unk>") for idx in pred_seq)

            gop_vals: list[float] = []
            if i < len(gop_scores_list):
                g = gop_scores_list[i]
                gop_vals = g.detach().cpu().tolist() if isinstance(g, torch.Tensor) else list(g)

            self._examples.append(
                {
                    "audio": wav.numpy().astype(np.float32),
                    "canonical": canonical,
                    "predicted": predicted,
                    "gop_scores": gop_vals,
                }
            )

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Log captured examples to W&B Table and Python logger."""
        if not self._examples or not getattr(trainer, "is_global_zero", True):
            return

        epoch = trainer.current_epoch
        for idx, ex in enumerate(self._examples):
            valid_gops = [s for s in ex["gop_scores"] if math.isfinite(s)]
            mean_gop_str = (
                f"{(sum(valid_gops) / len(valid_gops)):.3f}" if valid_gops else "N/A"
            )
            logger.info(
                "[Epoch %d | Sample %d] canon='%s' | pred='%s' | mean_gop=%s",
                epoch,
                idx,
                ex["canonical"],
                ex["predicted"],
                mean_gop_str,
            )

        wandb_logger = _find_wandb_logger(trainer)
        if wandb_logger is not None:
            try:
                import wandb

                table = wandb.Table(
                    columns=[
                        "epoch",
                        "sample_idx",
                        "audio",
                        "canonical",
                        "predicted",
                        "gop_scores",
                        "mean_gop",
                    ]
                )
                for idx, ex in enumerate(self._examples):
                    scores = [s for s in ex["gop_scores"] if math.isfinite(s)]
                    mean_gop = sum(scores) / len(scores) if scores else 0.0
                    gop_str = " ".join(f"{s:.2f}" for s in scores) if scores else ""
                    table.add_data(
                        epoch,
                        idx,
                        wandb.Audio(ex["audio"], sample_rate=self.sample_rate),
                        ex["canonical"],
                        ex["predicted"],
                        gop_str,
                        mean_gop,
                    )
                wandb_logger.experiment.log({"val/example_predictions": table})
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to log example predictions to W&B: %s", exc)


# ======================================================================
# 4. Callback bundle / factory
# ======================================================================


class MDDCallbacks:
    """Namespace and factory for building MDD custom callbacks from config."""

    GradualUnfreezing = GradualUnfreezingCallback
    GradualUnfreezingCallback = GradualUnfreezingCallback
    MetricLoggerCallback = MetricLoggerCallback
    ExamplePredictionCallback = ExamplePredictionCallback

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        phoneme_set: Optional[JapanesePhonemeSet] = None,
    ) -> list[pl.Callback]:
        """Construct standard custom callbacks from Hydra configuration."""
        callbacks: list[pl.Callback] = []

        freeze_steps = int(
            OmegaConf.select(cfg, "model.freeze_base_model_steps", default=0) or 0
        )
        unfreeze_epoch = OmegaConf.select(cfg, "training.unfreeze_at_epoch", default=None)
        layers_per_epoch = OmegaConf.select(cfg, "training.layers_per_epoch", default=None)
        keep_cnn_frozen = bool(
            OmegaConf.select(cfg, "model.freeze_feature_encoder", default=True)
        )

        if freeze_steps > 0 or unfreeze_epoch is not None:
            callbacks.append(
                GradualUnfreezingCallback(
                    unfreeze_at_epoch=unfreeze_epoch,
                    unfreeze_at_step=freeze_steps if freeze_steps > 0 else None,
                    layers_per_epoch=layers_per_epoch,
                    keep_feature_encoder_frozen=keep_cnn_frozen,
                )
            )

        sample_rate = int(OmegaConf.select(cfg, "data.sample_rate", default=16_000))
        callbacks.append(MetricLoggerCallback(phoneme_set=phoneme_set))
        callbacks.append(
            ExamplePredictionCallback(
                num_examples=int(OmegaConf.select(cfg, "training.num_log_examples", default=5)),
                sample_rate=sample_rate,
                phoneme_set=phoneme_set,
            )
        )
        return callbacks
