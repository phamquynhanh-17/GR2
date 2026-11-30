"""
MDDLightningModule – PyTorch Lightning module for Japanese MDD.

Orchestrates the SpeechEncoder, CTCPhonemeHead, and GOPScoringHead components
and implements training / validation / test loops with proper metric logging,
optimizer configuration (discriminative LR, warmup, cosine/linear decay), and
gradual unfreezing of the pretrained encoder.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.models.encoder import SpeechEncoder
from src.models.heads import CTCPhonemeHead, GOPScoringHead

logger = logging.getLogger(__name__)


class MDDLightningModule(pl.LightningModule):
    """End-to-end Mispronunciation Detection & Diagnosis module.

    This module:
    1. Extracts frame-level features with :class:`SpeechEncoder`.
    2. Predicts per-frame phoneme posteriors with :class:`CTCPhonemeHead`.
    3. (Optionally) computes GOP scores with :class:`GOPScoringHead` and
       classifies pronunciation quality.

    Args:
        cfg: Hydra/OmegaConf configuration dictionary.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg

        # ----- model config -----
        model_cfg = cfg.model
        self.num_phonemes: int = int(model_cfg.num_phonemes)
        self.blank_id: int = int(model_cfg.get("blank_id", 1))
        self.gop_enabled: bool = bool(model_cfg.get("gop_enabled", False))
        self.gop_threshold: float = float(
            model_cfg.get("gop_threshold", model_cfg.get("mdd_threshold", -5.0))
        )
        self.freeze_feature_encoder_flag: bool = bool(
            model_cfg.get("freeze_feature_encoder", True)
        )
        self.freeze_base_model_steps: int = int(
            model_cfg.get("freeze_base_model_steps", 0)
        )
        self._base_unfrozen: bool = self.freeze_base_model_steps <= 0

        # ----- sub-modules -----
        self.encoder = SpeechEncoder(
            model_name=model_cfg.pretrained_model_name,
            freeze_feature_encoder=self.freeze_feature_encoder_flag,
            freeze_base_model=self.freeze_base_model_steps > 0,
        )
        if bool(model_cfg.get("gradient_checkpointing", False)):
            self.encoder.enable_gradient_checkpointing()

        hidden_dim = self.encoder.get_output_dim()

        self.ctc_head = CTCPhonemeHead(
            hidden_dim=hidden_dim,
            num_phonemes=self.num_phonemes,
            dropout=float(model_cfg.get("hidden_dropout", 0.1)),
            blank_id=self.blank_id,
            ctc_reduction=str(model_cfg.get("ctc_loss_reduction", "mean")),
        )

        if self.gop_enabled:
            self.gop_head: Optional[GOPScoringHead] = GOPScoringHead(
                num_phonemes=self.num_phonemes,
                blank_id=self.blank_id,
            )
        else:
            self.gop_head = None

        # ----- test predictions store -----
        self._test_predictions: list[dict[str, Any]] = []

        # ----- phoneme id→str mapping (populated externally or via config) -----
        self._id2phoneme: dict[int, str] | None = None

    # ==================================================================
    # Forward
    # ==================================================================

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run encoder + CTC head.

        Args:
            input_values: ``(B, T_samples)`` raw 16 kHz waveforms.
            attention_mask: ``(B, T_samples)`` optional padding mask.

        Returns:
            Logits of shape ``(B, T_frames, num_phonemes)``.
        """
        hidden_states = self.encoder(input_values, attention_mask)
        logits = self.ctc_head(hidden_states)
        return logits

    # ==================================================================
    # Training
    # ==================================================================

    def training_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Single training step.

        Expected batch keys:
            - ``input_values``: ``(B, T_samples)``
            - ``attention_mask``: ``(B, T_samples)`` (optional)
            - ``labels``: ``(B, S)`` padded phoneme-id targets (padded with ``-100``)
            - ``input_lengths``: ``(B,)`` valid frame counts (optional)
            - ``target_lengths``: ``(B,)`` target sequence lengths (optional)
        """
        logits = self(batch["input_values"], batch.get("attention_mask"))

        input_lengths = self._get_input_lengths(logits, batch)
        target_lengths = self._get_target_lengths(batch["labels"], batch)
        loss = self.ctc_head.compute_ctc_loss(
            logits=logits,
            targets=batch["labels"],
            input_lengths=input_lengths,
            target_lengths=target_lengths,
        )

        # --- logging ---
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)

        # Phoneme Error Rate on a training batch (sampled periodically).
        training_cfg = self.cfg.get("training", OmegaConf.create())
        log_every_n_steps = int(
            OmegaConf.select(
                self.cfg,
                "training.logging.wandb.log_every_n_steps",
                default=training_cfg.get("log_every_n_steps", 50),
            )
        )
        if log_every_n_steps > 0 and batch_idx % log_every_n_steps == 0:
            with torch.no_grad():
                decoded = self.greedy_decode(logits)
                per = self._compute_per_from_ids(decoded, batch["labels"], target_lengths)
                self.log("train_per", per, prog_bar=False, on_step=True, on_epoch=False)

        return loss

    # ==================================================================
    # Validation
    # ==================================================================

    def validation_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> dict[str, Any]:
        """Run validation on a single batch and log CTC/PER/GOP/MDD metrics."""
        logits = self(batch["input_values"], batch.get("attention_mask"))
        input_lengths = self._get_input_lengths(logits, batch)
        target_lengths = self._get_target_lengths(batch["labels"], batch)

        # ---- CTC loss ----
        loss = self.ctc_head.compute_ctc_loss(
            logits=logits,
            targets=batch["labels"],
            input_lengths=input_lengths,
            target_lengths=target_lengths,
        )
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)

        # ---- decode & PER ----
        decoded = self._decode_logits(logits)
        per = self._compute_per_from_ids(decoded, batch["labels"], target_lengths)
        self.log("val_per", per, prog_bar=True, sync_dist=True)

        # ---- GOP + MDD metrics ----
        gop_scores_list: list[torch.Tensor] = []
        if self.gop_enabled and self.gop_head is not None:
            canonical_ids = self._extract_canonical_ids(batch)
            gop_scores_list = self.gop_head(logits, canonical_ids, input_lengths)
            self._log_mdd_metrics(
                prefix="val",
                gop_scores_list=gop_scores_list,
                mdd_labels_batch=batch.get("mdd_labels"),
            )

        return {
            "val_loss": loss.detach(),
            "val_per": per,
            "decoded_ids": decoded,
            "gop_scores": gop_scores_list,
        }

    # ==================================================================
    # Test
    # ==================================================================

    def test_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> dict[str, Any]:
        """Evaluate on test batch and accumulate predictions for export."""
        logits = self(batch["input_values"], batch.get("attention_mask"))
        input_lengths = self._get_input_lengths(logits, batch)
        target_lengths = self._get_target_lengths(batch["labels"], batch)

        # ---- loss ----
        loss = self.ctc_head.compute_ctc_loss(
            logits=logits,
            targets=batch["labels"],
            input_lengths=input_lengths,
            target_lengths=target_lengths,
        )
        self.log("test_loss", loss, sync_dist=True)

        # ---- decode & PER ----
        decoded = self._decode_logits(logits)
        per = self._compute_per_from_ids(decoded, batch["labels"], target_lengths)
        self.log("test_per", per, sync_dist=True)

        # ---- GOP ----
        gop_results: list[dict[str, Any]] = []
        if self.gop_enabled and self.gop_head is not None:
            canonical_ids = self._extract_canonical_ids(batch)
            gop_scores_list = self.gop_head(logits, canonical_ids, input_lengths)
            self._log_mdd_metrics(
                prefix="test",
                gop_scores_list=gop_scores_list,
                mdd_labels_batch=batch.get("mdd_labels"),
            )
            for gop_scores, canon in zip(gop_scores_list, canonical_ids):
                mdd_labels = (
                    self.gop_head.classify_pronunciation(gop_scores, self.gop_threshold)
                    if len(gop_scores) > 0
                    else []
                )
                gop_results.append(
                    {
                        "canonical_phoneme_ids": canon,
                        "gop_scores": gop_scores.cpu().tolist() if len(gop_scores) > 0 else [],
                        "mdd_labels": mdd_labels,
                    }
                )

        # ---- save predictions ----
        batch_size = logits.size(0)
        for i in range(batch_size):
            ref_len = int(target_lengths[i].item())
            pred_record: dict[str, Any] = {
                "decoded_ids": decoded[i],
                "reference_ids": [
                    t for t in batch["labels"][i][:ref_len].cpu().tolist() if t != -100
                ],
            }
            if gop_results:
                pred_record["gop"] = gop_results[i]
            self._test_predictions.append(pred_record)

        return {"test_loss": loss.detach(), "test_per": per}

    def on_test_epoch_end(self) -> None:
        """Persist test predictions to JSON."""
        output_dir = Path(self.cfg.get("output_dir", "outputs"))
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "test_predictions.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self._test_predictions, f, ensure_ascii=False, indent=2)
        logger.info("Saved %d test predictions to %s", len(self._test_predictions), output_path)
        self._test_predictions.clear()

    # ==================================================================
    # Optimizers & Schedulers
    # ==================================================================

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure AdamW with discriminative LR and warmup + decay schedule.

        Supports both nested Hydra config (``training.optimizer.*`` and
        ``training.scheduler.*``) and flat fallback keys
        (``training.learning_rate``, ``training.warmup_steps``, etc.).

        The encoder uses a smaller learning rate than the classification head
        to preserve pretrained representations.
        """
        training_cfg = self.cfg.training

        # ----- optimizer hyperparameters (nested with flat fallbacks) -----
        head_lr = float(
            OmegaConf.select(
                self.cfg,
                "training.optimizer.learning_rate",
                default=training_cfg.get("learning_rate", 3.0e-5),
            )
        )
        encoder_lr = float(
            OmegaConf.select(
                self.cfg,
                "training.optimizer.encoder_lr",
                default=training_cfg.get("encoder_lr", head_lr * 0.1),
            )
        )
        weight_decay = float(
            OmegaConf.select(
                self.cfg,
                "training.optimizer.weight_decay",
                default=training_cfg.get("weight_decay", 0.01),
            )
        )
        betas_cfg = OmegaConf.select(self.cfg, "training.optimizer.betas", default=None)
        if betas_cfg is not None:
            betas = (float(betas_cfg[0]), float(betas_cfg[1]))
        else:
            betas = (
                float(training_cfg.get("adam_beta1", 0.9)),
                float(training_cfg.get("adam_beta2", 0.999)),
            )
        eps = float(
            OmegaConf.select(
                self.cfg,
                "training.optimizer.eps",
                default=training_cfg.get("adam_eps", 1.0e-8),
            )
        )

        no_decay = {"bias", "LayerNorm.weight", "layer_norm.weight"}

        # Include non-CNN encoder parameters even if initially frozen so that
        # gradual unfreezing later in training updates their weights properly.
        def _is_permanently_frozen(param_name: str, param: torch.nn.Parameter) -> bool:
            if self.freeze_feature_encoder_flag and param_name.startswith("wav2vec2.feature_extractor."):
                return True
            return self.freeze_base_model_steps <= 0 and not param.requires_grad

        encoder_params_decay = [
            p
            for n, p in self.encoder.named_parameters()
            if not _is_permanently_frozen(n, p) and not any(nd in n for nd in no_decay)
        ]
        encoder_params_no_decay = [
            p
            for n, p in self.encoder.named_parameters()
            if not _is_permanently_frozen(n, p) and any(nd in n for nd in no_decay)
        ]

        head_params_decay = [
            p
            for n, p in self.ctc_head.named_parameters()
            if p.requires_grad and not any(nd in n for nd in no_decay)
        ]
        head_params_no_decay = [
            p
            for n, p in self.ctc_head.named_parameters()
            if p.requires_grad and any(nd in n for nd in no_decay)
        ]

        raw_groups = [
            {"params": encoder_params_decay, "lr": encoder_lr, "weight_decay": weight_decay},
            {"params": encoder_params_no_decay, "lr": encoder_lr, "weight_decay": 0.0},
            {"params": head_params_decay, "lr": head_lr, "weight_decay": weight_decay},
            {"params": head_params_no_decay, "lr": head_lr, "weight_decay": 0.0},
        ]
        optimizer_groups = [g for g in raw_groups if g["params"]]

        optimizer = torch.optim.AdamW(optimizer_groups, betas=betas, eps=eps)

        # ----- scheduler (DictConfig/dict or str) -----
        sched_cfg = training_cfg.get("scheduler", "linear_with_warmup")
        if isinstance(sched_cfg, str):
            scheduler_type = sched_cfg
            warmup_steps = int(training_cfg.get("warmup_steps", 500))
            min_lr_ratio = 0.0
        else:
            scheduler_type = str(
                OmegaConf.select(
                    self.cfg,
                    "training.scheduler.name",
                    default="linear_with_warmup",
                )
            )
            warmup_steps = int(
                OmegaConf.select(
                    self.cfg,
                    "training.scheduler.warmup_steps",
                    default=training_cfg.get("warmup_steps", 500),
                )
            )
            min_lr = float(
                OmegaConf.select(
                    self.cfg,
                    "training.scheduler.min_lr",
                    default=0.0,
                )
            )
            min_lr_ratio = min_lr / head_lr if head_lr > 0 else 0.0

        total_steps = self._estimate_total_steps()
        scheduler = self._build_scheduler(
            optimizer=optimizer,
            scheduler_type=scheduler_type,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=min_lr_ratio,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    # ------------------------------------------------------------------
    # Scheduler builders
    # ------------------------------------------------------------------

    def _build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler_type: str,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Build a warmup + decay LR scheduler."""
        floor = max(0.0, min(1.0, min_lr_ratio))

        if scheduler_type in ("cosine_with_warmup", "cosine"):

            def lr_lambda(current_step: int) -> float:
                if current_step < warmup_steps:
                    return max(float(current_step) / max(warmup_steps, 1), 0.0)
                progress = float(current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                progress = min(max(progress, 0.0), 1.0)
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return max(floor + (1.0 - floor) * cosine_decay, floor)

        else:
            # linear_with_warmup (default)
            def lr_lambda(current_step: int) -> float:
                if current_step < warmup_steps:
                    return max(float(current_step) / max(warmup_steps, 1), 0.0)
                remaining = max(total_steps - current_step, 0)
                total_decay = max(total_steps - warmup_steps, 1)
                linear_decay = float(remaining) / total_decay
                return max(floor + (1.0 - floor) * linear_decay, floor)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _estimate_total_steps(self) -> int:
        """Estimate total training steps from trainer and config."""
        try:
            if self.trainer and self.trainer.estimated_stepping_batches:
                return int(self.trainer.estimated_stepping_batches)
        except Exception:
            pass
        training_cfg = self.cfg.training
        max_epochs = int(training_cfg.get("max_epochs", 50))
        estimated_batches_per_epoch = int(training_cfg.get("estimated_batches_per_epoch", 1000))
        accumulate = int(training_cfg.get("accumulate_grad_batches", 1))
        return max(1, (max_epochs * estimated_batches_per_epoch) // max(accumulate, 1))

    # ==================================================================
    # Gradual unfreezing
    # ==================================================================

    def on_train_epoch_start(self) -> None:
        """Handle step-based unfreezing of the base encoder model."""
        if self._base_unfrozen:
            return

        if self.global_step >= self.freeze_base_model_steps:
            logger.info(
                "Unfreezing encoder base model at global_step=%d (threshold=%d).",
                self.global_step,
                self.freeze_base_model_steps,
            )
            self.encoder.unfreeze_base_model()
            self._base_unfrozen = True

    # ==================================================================
    # Decoding
    # ==================================================================

    def _decode_logits(self, logits: torch.Tensor) -> list[list[int]]:
        """Decode logits using configured beam size (1 = greedy)."""
        beam_size = int(OmegaConf.select(self.cfg, "inference.beam_size", default=1))
        if beam_size > 1:
            return self.beam_decode(logits, beam_size=beam_size)
        return self.greedy_decode(logits)

    def greedy_decode(self, logits: torch.Tensor) -> list[list[int]]:
        """CTC greedy decoding: collapse repeats and remove blanks.

        Args:
            logits: ``(B, T, C)`` logits.

        Returns:
            List of ``B`` decoded phoneme-id sequences.
        """
        pred_ids = torch.argmax(logits, dim=-1)  # (B, T)
        return [self._collapse_ctc(pred_ids[b].tolist()) for b in range(pred_ids.size(0))]

    def beam_decode(
        self,
        logits: torch.Tensor,
        beam_size: int = 5,
    ) -> list[list[int]]:
        """Prefix beam search CTC decoding.

        Args:
            logits: ``(B, T, C)`` logits.
            beam_size: Number of beams to keep.

        Returns:
            List of ``B`` decoded phoneme-id sequences (best beam).
        """
        log_probs = F.log_softmax(logits, dim=-1)
        return [
            self._prefix_beam_search(log_probs[b], beam_size)
            for b in range(log_probs.size(0))
        ]

    # ------------------------------------------------------------------
    # Decoding helpers
    # ------------------------------------------------------------------

    def _collapse_ctc(self, token_ids: list[int]) -> list[int]:
        """Collapse consecutive duplicates and remove blank tokens."""
        collapsed: list[int] = []
        prev: int | None = None
        for tid in token_ids:
            if tid != prev:
                if tid != self.blank_id:
                    collapsed.append(tid)
                prev = tid
        return collapsed

    def _prefix_beam_search(
        self,
        frame_log_probs: torch.Tensor,
        beam_size: int,
    ) -> list[int]:
        """Simple prefix beam search over CTC output."""
        num_frames, num_classes = frame_log_probs.shape
        neg_inf = float("-inf")

        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

        for t in range(num_frames):
            new_beams: dict[tuple[int, ...], tuple[float, float]] = {}

            for prefix, (p_b, p_nb) in beams.items():
                p_total = self._log_add(p_b, p_nb)

                for c in range(num_classes):
                    lp = float(frame_log_probs[t, c].item())
                    if c == self.blank_id:
                        key = prefix
                        old = new_beams.get(key, (neg_inf, neg_inf))
                        new_beams[key] = (self._log_add(old[0], p_total + lp), old[1])
                    else:
                        if prefix and prefix[-1] == c:
                            key = prefix
                            old = new_beams.get(key, (neg_inf, neg_inf))
                            new_beams[key] = (old[0], self._log_add(old[1], p_nb + lp))

                            new_prefix = prefix + (c,)
                            old2 = new_beams.get(new_prefix, (neg_inf, neg_inf))
                            new_beams[new_prefix] = (old2[0], self._log_add(old2[1], p_b + lp))
                        else:
                            new_prefix = prefix + (c,)
                            old = new_beams.get(new_prefix, (neg_inf, neg_inf))
                            new_beams[new_prefix] = (
                                old[0],
                                self._log_add(old[1], p_total + lp),
                            )

            sorted_beams = sorted(
                new_beams.items(),
                key=lambda x: self._log_add(x[1][0], x[1][1]),
                reverse=True,
            )
            beams = dict(sorted_beams[:beam_size])

        best_prefix = max(beams, key=lambda k: self._log_add(beams[k][0], beams[k][1]))
        return list(best_prefix)

    @staticmethod
    def _log_add(a: float, b: float) -> float:
        """Numerically stable log-sum-exp of two values."""
        if a == float("-inf"):
            return b
        if b == float("-inf"):
            return a
        if a > b:
            return a + math.log1p(math.exp(b - a))
        return b + math.log1p(math.exp(a - b))

    # ==================================================================
    # Metric helpers
    # ==================================================================

    def _log_mdd_metrics(
        self,
        prefix: str,
        gop_scores_list: list[torch.Tensor],
        mdd_labels_batch: Optional[torch.Tensor],
    ) -> None:
        """Log GOP ratio and, when ground-truth MDD labels exist, accuracy/FAR/FRR."""
        assert self.gop_head is not None

        pred_correct_count = 0
        pred_total_count = 0

        mdd_matches = 0
        mdd_valid_total = 0
        false_accepts = 0
        actual_incorrect = 0
        false_rejects = 0
        actual_correct = 0

        for idx, gop_scores in enumerate(gop_scores_list):
            if len(gop_scores) == 0:
                continue

            pred_binary = (gop_scores >= self.gop_threshold).long()
            pred_correct_count += int(pred_binary.sum().item())
            pred_total_count += len(gop_scores)

            if mdd_labels_batch is not None and idx < mdd_labels_batch.size(0):
                gt = mdd_labels_batch[idx]
                n = min(len(pred_binary), gt.size(0))
                gt_slice = gt[:n].to(pred_binary.device)
                pred_slice = pred_binary[:n]
                valid_mask = gt_slice != -1
                if valid_mask.any():
                    gt_valid = gt_slice[valid_mask]
                    pred_valid = pred_slice[valid_mask]
                    mdd_matches += int((pred_valid == gt_valid).sum().item())
                    mdd_valid_total += int(valid_mask.sum().item())

                    actual_incorrect += int((gt_valid == 0).sum().item())
                    actual_correct += int((gt_valid == 1).sum().item())
                    false_accepts += int(((pred_valid == 1) & (gt_valid == 0)).sum().item())
                    false_rejects += int(((pred_valid == 0) & (gt_valid == 1)).sum().item())

        if pred_total_count > 0:
            self.log(
                f"{prefix}_gop_correct_ratio",
                pred_correct_count / pred_total_count,
                sync_dist=True,
            )

        if mdd_valid_total > 0:
            self.log(
                f"{prefix}_mdd_acc",
                mdd_matches / mdd_valid_total,
                prog_bar=(prefix == "val"),
                sync_dist=True,
            )
            if actual_incorrect > 0:
                self.log(f"{prefix}_far", false_accepts / actual_incorrect, sync_dist=True)
            if actual_correct > 0:
                self.log(f"{prefix}_frr", false_rejects / actual_correct, sync_dist=True)

    def _compute_per_from_ids(
        self,
        predictions: list[list[int]],
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> float:
        """Compute Phoneme Error Rate from integer id sequences."""
        total_edits = 0
        total_length = 0

        for pred, i in zip(predictions, range(targets.size(0))):
            ref_len = int(target_lengths[i].item())
            ref = [t for t in targets[i][:ref_len].cpu().tolist() if t != -100]
            edits = self._edit_distance(pred, ref)
            total_edits += edits
            total_length += len(ref)

        return total_edits / max(total_length, 1)

    @staticmethod
    def _edit_distance(hyp: list[int], ref: list[int]) -> int:
        """Compute Levenshtein edit distance between two integer sequences."""
        m, n = len(hyp), len(ref)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, n + 1):
                temp = dp[j]
                if hyp[i - 1] == ref[j - 1]:
                    dp[j] = prev
                else:
                    dp[j] = 1 + min(dp[j], dp[j - 1], prev)
                prev = temp
        return dp[n]

    # ==================================================================
    # Utility helpers
    # ==================================================================

    def _get_input_lengths(
        self,
        logits: torch.Tensor,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        """Determine valid frame counts for each sample in the batch.

        Resolution order:
        1. ``batch["input_lengths"]`` if provided directly.
        2. ``encoder.get_feat_extract_output_lengths(attention_mask.sum(-1))``
           when ``attention_mask`` is present.
        3. Full ``logits.size(1)`` for every sample in the batch.
        """
        if "input_lengths" in batch and batch["input_lengths"] is not None:
            return batch["input_lengths"].long()

        batch_size, seq_len, _ = logits.shape
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None and hasattr(self.encoder, "get_feat_extract_output_lengths"):
            sample_lengths = attention_mask.sum(dim=-1).long()
            frame_lengths = self.encoder.get_feat_extract_output_lengths(sample_lengths)
            if isinstance(frame_lengths, torch.Tensor):
                return frame_lengths.long().clamp(min=1, max=seq_len)

        return torch.full((batch_size,), seq_len, dtype=torch.long, device=logits.device)

    @staticmethod
    def _get_target_lengths(
        labels: torch.Tensor,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        """Determine unpadded target sequence lengths.

        Uses ``batch["target_lengths"]`` when present; otherwise counts
        elements not equal to the CTC padding index ``-100``.
        """
        if "target_lengths" in batch and batch["target_lengths"] is not None:
            return batch["target_lengths"].long()
        return (labels != -100).sum(dim=-1).long()

    @classmethod
    def _extract_canonical_ids(cls, batch: dict[str, Any]) -> list[list[int]]:
        """Extract canonical phoneme id lists from the batch.

        Falls back to ``labels`` (excluding ``-100`` padding) if
        ``canonical_phoneme_ids`` is not present.
        """
        if "canonical_phoneme_ids" in batch and batch["canonical_phoneme_ids"] is not None:
            cpi = batch["canonical_phoneme_ids"]
            if isinstance(cpi, torch.Tensor):
                lengths = batch.get("target_lengths")
                result: list[list[int]] = []
                for i in range(cpi.size(0)):
                    length = int(lengths[i].item()) if lengths is not None else cpi.size(1)
                    result.append([t for t in cpi[i, :length].cpu().tolist() if t != -100])
                return result
            return cpi

        labels = batch["labels"]
        target_lengths = cls._get_target_lengths(labels, batch)
        return [
            [t for t in labels[i][: int(target_lengths[i].item())].cpu().tolist() if t != -100]
            for i in range(labels.size(0))
        ]

    def set_phoneme_mapping(self, id2phoneme: dict[int, str]) -> None:
        """Provide an integer-to-string phoneme mapping for logging."""
        self._id2phoneme = id2phoneme
