"""
Training entry point for Japanese Mispronunciation Detection (MDD).

Uses Hydra for hierarchical configuration management and PyTorch Lightning for
training, validation, mixed precision, gradient accumulation, and logging.

Usage:
    python scripts/train.py
    python scripts/train.py model=wav2vec2_mdd training.max_epochs=30
    python scripts/train.py data.manifest.train=data/processed/manifests/train.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import hydra
import pytorch_lightning as pl
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Processor

# Ensure project root is importable when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import AudioAugmentor
from src.data.collator import MDDDataCollator
from src.data.dataset import MDDDataset
from src.data.preprocessor import AudioPreprocessor
from src.models.mdd_model import MDDLightningModule
from src.training.trainer import create_trainer
from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger


def _load_audio_processor(pretrained_model_name: str, logger: Any) -> Any:
    """Load Wav2Vec2Processor, falling back to Wav2Vec2FeatureExtractor.

    Pretrained acoustic models such as ``facebook/wav2vec2-xls-r-300m`` do not
    include a tokenizer configuration in their HuggingFace repository; in that
    case :class:`Wav2Vec2FeatureExtractor` provides the exact waveform
    normalization API expected by :class:`MDDDataset` and :class:`AudioPreprocessor`.
    """
    try:
        return Wav2Vec2Processor.from_pretrained(pretrained_model_name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.info(
            "Wav2Vec2Processor unavailable for '%s' (%s); "
            "using Wav2Vec2FeatureExtractor instead.",
            pretrained_model_name,
            exc,
        )
        return Wav2Vec2FeatureExtractor.from_pretrained(pretrained_model_name)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the full MDD training pipeline."""
    output_dir = Path(to_absolute_path(str(cfg.get("output_dir", "outputs"))))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mdd.train", log_dir=output_dir / "logs")

    logger.info("Starting training experiment '%s'", cfg.get("experiment_name", "japanese_mdd"))
    logger.debug("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg))

    # 1. Reproducibility
    seed = int(cfg.get("seed", 42))
    pl.seed_everything(seed, workers=True)

    # 2. Phoneme vocabulary
    vocab_cfg_path = OmegaConf.select(cfg, "data.phoneme_vocab_path", default=None)
    if vocab_cfg_path and Path(to_absolute_path(str(vocab_cfg_path))).exists():
        phoneme_set = JapanesePhonemeSet.load_vocab(to_absolute_path(str(vocab_cfg_path)))
    else:
        phoneme_set = JapanesePhonemeSet()
    logger.info("Loaded phoneme inventory (%d phonemes)", phoneme_set.num_phonemes)

    # 3. Feature extractor / processor & preprocessor
    processor = _load_audio_processor(cfg.model.pretrained_model_name, logger)
    preprocessor = AudioPreprocessor(
        processor=processor,
        target_sr=int(OmegaConf.select(cfg, "data.sample_rate", default=16_000)),
        normalize=bool(OmegaConf.select(cfg, "data.normalize_audio", default=True)),
    )
    logger.debug("Initialized AudioPreprocessor (target_sr=%d)", preprocessor.target_sr)

    # 4. Training-time audio augmentor
    aug_cfg = OmegaConf.select(cfg, "data.augmentation", default=None)
    augmentor = (
        AudioAugmentor.from_config(aug_cfg)
        if aug_cfg is not None and OmegaConf.select(cfg, "data.augmentation.enabled", default=True)
        else None
    )

    # 5. Datasets & DataLoaders
    train_manifest = to_absolute_path(str(cfg.data.manifest.train))
    val_manifest = to_absolute_path(str(cfg.data.manifest.val))
    min_dur = float(OmegaConf.select(cfg, "data.min_duration_s", default=0.5))
    max_dur = float(OmegaConf.select(cfg, "data.max_duration_s", default=15.0))

    train_dataset = MDDDataset(
        manifest_path=train_manifest,
        processor=processor,
        phoneme_set=phoneme_set,
        max_duration_s=max_dur,
        min_duration_s=min_dur,
        augmentor=augmentor,
    )
    val_dataset = MDDDataset(
        manifest_path=val_manifest,
        processor=processor,
        phoneme_set=phoneme_set,
        max_duration_s=max_dur,
        min_duration_s=min_dur,
        augmentor=None,
    )

    collator = MDDDataCollator()
    batch_size = int(OmegaConf.select(cfg, "training.batch_size", default=8))
    num_workers = int(OmegaConf.select(cfg, "data.num_workers", default=4))
    pin_memory = bool(OmegaConf.select(cfg, "data.pin_memory", default=True))

    dl_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": collator,
    }
    if num_workers > 0:
        dl_kwargs["persistent_workers"] = True
        prefetch_factor = OmegaConf.select(cfg, "data.prefetch_factor", default=None)
        if prefetch_factor is not None:
            dl_kwargs["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(train_dataset, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **dl_kwargs)

    # 6. Model & Trainer
    model = MDDLightningModule(cfg)
    model.set_phoneme_mapping(phoneme_set.id_to_phoneme)

    trainer = create_trainer(cfg)

    # 7. Fit
    logger.info(
        "Training on %d samples (val: %d samples) for up to %d epochs",
        len(train_dataset),
        len(val_dataset),
        int(OmegaConf.select(cfg, "training.max_epochs", default=50)),
    )
    resume_ckpt = OmegaConf.select(cfg, "training.resume_from_checkpoint", default=None)
    ckpt_path = to_absolute_path(str(resume_ckpt)) if resume_ckpt else None
    if ckpt_path:
        logger.info("Resuming training from checkpoint: %s", ckpt_path)
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=ckpt_path,
            weights_only=False,
        )
    else:
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # 8. Log best checkpoint
    ckpt_callback = trainer.checkpoint_callback
    if ckpt_callback is not None:
        best_path = getattr(ckpt_callback, "best_model_path", "")
        best_score = getattr(ckpt_callback, "best_model_score", None)
        logger.info("Training complete. Best checkpoint: %s", best_path or "<none>")
        if best_score is not None:
            logger.info("Best monitored score: %.6f", float(best_score))
    else:
        logger.info("Training complete.")


if __name__ == "__main__":
    main()
