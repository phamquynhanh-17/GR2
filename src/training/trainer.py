"""
Trainer factory for Japanese Mispronunciation Detection (MDD).

Configures a :class:`pytorch_lightning.Trainer` from Hydra/OmegaConf settings,
including callbacks (ModelCheckpoint, EarlyStopping, LearningRateMonitor,
RichProgressBar/TQDMProgressBar, and custom MDD callbacks), dual logging
(Weights & Biases + TensorBoard), mixed precision, gradient clipping,
multi-GPU DDP strategy, and deterministic seeding.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger

from src.training.callbacks import MDDCallbacks

logger = logging.getLogger(__name__)


def create_trainer(
    cfg: DictConfig,
    extra_callbacks: Optional[list[pl.Callback]] = None,
) -> pl.Trainer:
    """Create and configure a PyTorch Lightning :class:`Trainer`.

    Args:
        cfg: Hydra/OmegaConf configuration object containing ``training``,
            ``model``, ``data``, and top-level keys (``seed``,
            ``experiment_name``, ``output_dir``).
        extra_callbacks: Optional additional Lightning callbacks to append.

    Returns:
        Configured :class:`pytorch_lightning.Trainer` instance.
    """
    # ------------------------------------------------------------------
    # Reproducibility & determinism
    # ------------------------------------------------------------------
    seed = cfg.get("seed", 42)
    if seed is not None:
        pl.seed_everything(int(seed), workers=True)

    deterministic = bool(
        OmegaConf.select(cfg, "training.deterministic", default=False)
    )
    benchmark = bool(
        OmegaConf.select(cfg, "training.benchmark", default=not deterministic)
    )
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = benchmark

    # ------------------------------------------------------------------
    # Accelerator, devices, strategy, precision
    # ------------------------------------------------------------------
    accelerator = str(OmegaConf.select(cfg, "training.accelerator", default="auto"))
    devices = OmegaConf.select(cfg, "training.devices", default="auto")
    strategy_cfg = OmegaConf.select(cfg, "training.strategy", default="auto")

    if (
        strategy_cfg == "auto"
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        # Use DDP with unused-parameter detection for partially frozen encoders.
        strategy: Any = "ddp_find_unused_parameters_true"
    else:
        strategy = strategy_cfg

    precision = _resolve_precision(cfg, accelerator)

    # ------------------------------------------------------------------
    # Training loop hyperparameters
    # ------------------------------------------------------------------
    max_epochs = int(OmegaConf.select(cfg, "training.max_epochs", default=50))
    raw_max_steps = OmegaConf.select(cfg, "training.max_steps", default=-1)
    max_steps = int(raw_max_steps) if raw_max_steps is not None else -1

    accumulate_grad_batches = int(
        OmegaConf.select(cfg, "training.accumulate_grad_batches", default=1)
    )
    gradient_clip_val = OmegaConf.select(
        cfg, "training.gradient_clip_val", default=1.0
    )
    gradient_clip_algorithm = str(
        OmegaConf.select(cfg, "training.gradient_clip_algorithm", default="norm")
    )
    val_check_interval = OmegaConf.select(
        cfg, "training.val_check_interval", default=1.0
    )
    log_every_n_steps = int(
        OmegaConf.select(
            cfg,
            "training.logging.wandb.log_every_n_steps",
            default=OmegaConf.select(cfg, "training.log_every_n_steps", default=50),
        )
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    output_dir = Path(str(cfg.get("output_dir", "outputs")))
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = _build_callbacks(cfg, output_dir)
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    # ------------------------------------------------------------------
    # Loggers (W&B + TensorBoard)
    # ------------------------------------------------------------------
    loggers = _build_loggers(cfg, output_dir)

    logger.info(
        "Creating Trainer(max_epochs=%d, accelerator=%s, devices=%s, "
        "strategy=%s, precision=%s, accum=%d, deterministic=%s)",
        max_epochs,
        accelerator,
        devices,
        strategy,
        precision,
        accumulate_grad_batches,
        deterministic,
    )

    return pl.Trainer(
        max_epochs=max_epochs,
        max_steps=max_steps,
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm=gradient_clip_algorithm,
        val_check_interval=val_check_interval,
        log_every_n_steps=log_every_n_steps,
        callbacks=callbacks,
        logger=loggers if loggers else True,
        deterministic=deterministic,
        default_root_dir=str(output_dir),
    )


# ----------------------------------------------------------------------
# Internal configuration helpers
# ----------------------------------------------------------------------


def _resolve_precision(cfg: DictConfig, accelerator: str) -> str | int:
    """Extract mixed-precision setting and guard against unsupported CPU fp16."""
    prec_cfg = OmegaConf.select(cfg, "training.precision", default="32")
    if isinstance(prec_cfg, (DictConfig, dict)):
        enabled = bool(prec_cfg.get("enabled", True))
        precision: str | int = prec_cfg.get("dtype", "16-mixed") if enabled else "32"
    else:
        precision = prec_cfg if prec_cfg is not None else "32"

    # 16-bit mixed precision requires CUDA; fall back cleanly on CPU-only runs.
    is_cpu = accelerator == "cpu" or (
        accelerator == "auto" and not torch.cuda.is_available()
    )
    if is_cpu and str(precision) in ("16", "16-mixed", "fp16"):
        logger.warning(
            "Requested precision=%r without CUDA; falling back to '32' on CPU.",
            precision,
        )
        return "32"

    return precision


def _build_callbacks(cfg: DictConfig, output_dir: Path) -> list[pl.Callback]:
    """Build standard and custom Lightning callbacks from config."""
    callbacks: list[pl.Callback] = []

    # 1. ModelCheckpoint
    ckpt_rel_dir = str(
        OmegaConf.select(cfg, "training.checkpoint.dirpath", default="checkpoints")
    )
    ckpt_dir = output_dir / ckpt_rel_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_monitor = str(
        OmegaConf.select(cfg, "training.checkpoint.monitor", default="val_per")
    )
    ckpt_mode = str(OmegaConf.select(cfg, "training.checkpoint.mode", default="min"))
    ckpt_top_k = int(
        OmegaConf.select(cfg, "training.checkpoint.save_top_k", default=3)
    )
    ckpt_save_last = bool(
        OmegaConf.select(cfg, "training.checkpoint.save_last", default=True)
    )
    ckpt_filename = str(
        OmegaConf.select(
            cfg,
            "training.checkpoint.filename",
            default="{epoch:02d}-{" + ckpt_monitor + ":.4f}",
        )
    )
    every_n_epochs = OmegaConf.select(
        cfg, "training.checkpoint.every_n_epochs", default=None
    )

    callbacks.append(
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename=ckpt_filename,
            monitor=ckpt_monitor,
            mode=ckpt_mode,
            save_top_k=ckpt_top_k,
            save_last=ckpt_save_last,
            every_n_epochs=int(every_n_epochs) if every_n_epochs is not None else None,
        )
    )

    # 2. EarlyStopping
    es_enabled = bool(
        OmegaConf.select(cfg, "training.early_stopping.enabled", default=True)
    )
    if es_enabled:
        es_monitor = str(
            OmegaConf.select(cfg, "training.early_stopping.monitor", default="val_per")
        )
        es_patience = int(
            OmegaConf.select(cfg, "training.early_stopping.patience", default=5)
        )
        es_min_delta = float(
            OmegaConf.select(cfg, "training.early_stopping.min_delta", default=0.001)
        )
        es_mode = str(
            OmegaConf.select(cfg, "training.early_stopping.mode", default="min")
        )
        callbacks.append(
            EarlyStopping(
                monitor=es_monitor,
                patience=es_patience,
                min_delta=es_min_delta,
                mode=es_mode,
            )
        )

    # 3. LearningRateMonitor
    callbacks.append(LearningRateMonitor(logging_interval="step"))

    # 4. RichProgressBar (with safe fallback to TQDM if `rich` is unavailable)
    try:
        callbacks.append(RichProgressBar())
    except (ImportError, ModuleNotFoundError):
        logger.debug("`rich` package not installed; using TQDMProgressBar instead.")
        callbacks.append(TQDMProgressBar())

    # 5. Custom MDD callbacks
    if bool(OmegaConf.select(cfg, "training.custom_callbacks_enabled", default=True)):
        callbacks.extend(MDDCallbacks.from_config(cfg))

    return callbacks


def _build_loggers(cfg: DictConfig, output_dir: Path) -> list[Any]:
    """Instantiate both WandbLogger and TensorBoardLogger when enabled."""
    loggers: list[Any] = []
    experiment_name = str(cfg.get("experiment_name", "japanese_mdd"))

    # Weights & Biases logger
    wandb_enabled = bool(
        OmegaConf.select(cfg, "training.logging.wandb.enabled", default=True)
    )
    if wandb_enabled:
        try:
            wandb_project = str(
                OmegaConf.select(
                    cfg, "training.logging.wandb.project", default="japanese-mdd"
                )
            )
            wandb_entity = OmegaConf.select(
                cfg, "training.logging.wandb.entity", default=None
            )
            wandb_log_model = bool(
                OmegaConf.select(cfg, "training.logging.wandb.log_model", default=False)
            )
            wandb_offline = bool(
                OmegaConf.select(cfg, "training.logging.wandb.offline", default=False)
                or os.environ.get("WANDB_MODE", "").lower() == "offline"
            )
            loggers.append(
                WandbLogger(
                    project=wandb_project,
                    name=experiment_name,
                    entity=wandb_entity,
                    save_dir=str(output_dir),
                    log_model=wandb_log_model,
                    offline=wandb_offline,
                )
            )
        except Exception as exc:
            logger.warning("Could not initialize WandbLogger: %s", exc)

    # TensorBoard logger
    tb_enabled = bool(
        OmegaConf.select(cfg, "training.logging.tensorboard.enabled", default=True)
    )
    if tb_enabled:
        try:
            tb_dir = str(
                OmegaConf.select(
                    cfg, "training.logging.tensorboard.log_dir", default="tb_logs"
                )
            )
            loggers.append(
                TensorBoardLogger(
                    save_dir=str(output_dir),
                    name=tb_dir,
                )
            )
        except Exception as exc:
            logger.warning("Could not initialize TensorBoardLogger: %s", exc)

    return loggers
