"""
Evaluation entry point for Japanese Mispronunciation Detection (MDD).

Loads a trained checkpoint, runs inference on the test manifest, computes
phoneme recognition and MDD metrics (PER, FAR, FRR, DER, ROC-AUC, Precision,
Recall, F1), prints a detailed summary table, and writes results to JSON.

Usage:
    python scripts/evaluate.py inference.checkpoint_path=outputs/checkpoints/best.ckpt
    python scripts/evaluate.py model.checkpoint_path=outputs/checkpoints/best.ckpt
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import hydra
import pytorch_lightning as pl
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Processor

# Ensure project root is importable when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.collator import MDDDataCollator
from src.data.dataset import MDDDataset
from src.inference.scorer import PronunciationScorer
from src.models.heads import GOPScoringHead
from src.models.mdd_model import MDDLightningModule
from src.training.metrics import MDDMetrics
from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger


def _load_audio_processor(pretrained_model_name: str, logger: Any) -> Any:
    """Load Wav2Vec2Processor with fallback to Wav2Vec2FeatureExtractor."""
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


def _resolve_checkpoint_path(cfg: DictConfig) -> Path:
    """Resolve checkpoint path from either inference.checkpoint_path or model.checkpoint_path."""
    ckpt = OmegaConf.select(cfg, "inference.checkpoint_path", default=None)
    if not ckpt:
        ckpt = OmegaConf.select(cfg, "model.checkpoint_path", default=None)
    if not ckpt:
        raise ValueError(
            "No checkpoint path specified. Pass either "
            "`inference.checkpoint_path=/path/to/ckpt` or "
            "`+model.checkpoint_path=/path/to/ckpt`."
        )
    ckpt_path = Path(to_absolute_path(str(ckpt)))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    return ckpt_path


def _resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' or explicit device string to a torch.device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _align_predicted_to_canonical(
    predicted: list[str],
    canonical: list[str],
    scorer: PronunciationScorer,
) -> list[str]:
    """Align predicted sequence to canonical positions for diagnostic comparison."""
    aligned_preds, _ = scorer._align_sequences(predicted, canonical)
    return [
        scorer.classify_error(pred_ph, can_ph)
        for pred_ph, can_ph in zip(aligned_preds, canonical)
    ]


def _format_results_table(
    metrics: dict[str, float],
    num_utterances: int,
    num_phonemes: int,
    checkpoint_path: Path,
) -> str:
    """Format evaluation metrics into an aligned ASCII table."""
    lines = [
        "",
        "=" * 64,
        "Japanese MDD Evaluation Results",
        "=" * 64,
        f"Checkpoint        : {checkpoint_path}",
        f"Test utterances   : {num_utterances}",
        f"Evaluated phones  : {num_phonemes}",
        "-" * 64,
        f"{'Metric':<32} | {'Value':>12}",
        "-" * 64,
    ]
    ordered_keys = [
        ("per", "Phoneme Error Rate (PER)"),
        ("far", "False Acceptance Rate (FAR)"),
        ("frr", "False Rejection Rate (FRR)"),
        ("der", "Diagnostic Error Rate (DER)"),
        ("pronunciation_auc", "Pronunciation ROC-AUC"),
        ("diagnostic_accuracy", "Diagnostic Accuracy"),
        ("mdd_accuracy", "MDD Accuracy"),
        ("mdd_precision", "MDD Precision"),
        ("mdd_recall", "MDD Recall"),
        ("mdd_f1", "MDD F1 Score"),
    ]
    seen: set[str] = set()
    for key, label in ordered_keys:
        if key in metrics:
            lines.append(f"{label:<32} | {metrics[key]:>12.4f}")
            seen.add(key)
    for key, val in sorted(metrics.items()):
        if key not in seen:
            lines.append(f"{key:<32} | {val:>12.4f}")
    lines.append("=" * 64)
    return "\n".join(lines)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> dict[str, Any]:
    """Run test-set evaluation and save JSON report."""
    output_dir = Path(to_absolute_path(str(cfg.get("output_dir", "outputs"))))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mdd.evaluate", log_dir=output_dir / "logs")

    pl.seed_everything(int(cfg.get("seed", 42)), workers=True)

    ckpt_path = _resolve_checkpoint_path(cfg)
    device = _resolve_device(str(OmegaConf.select(cfg, "inference.device", default="auto")))
    logger.info("Evaluating checkpoint %s on %s", ckpt_path, device)

    # 1. Phoneme vocabulary & processor
    vocab_cfg_path = OmegaConf.select(cfg, "data.phoneme_vocab_path", default=None)
    if vocab_cfg_path and Path(to_absolute_path(str(vocab_cfg_path))).exists():
        phoneme_set = JapanesePhonemeSet.load_vocab(to_absolute_path(str(vocab_cfg_path)))
    else:
        phoneme_set = JapanesePhonemeSet()

    processor = _load_audio_processor(cfg.model.pretrained_model_name, logger)

    # 2. Test Dataset & DataLoader
    test_manifest = to_absolute_path(str(cfg.data.manifest.test))
    test_dataset = MDDDataset(
        manifest_path=test_manifest,
        processor=processor,
        phoneme_set=phoneme_set,
        max_duration_s=float(OmegaConf.select(cfg, "data.max_duration_s", default=15.0)),
        min_duration_s=float(OmegaConf.select(cfg, "data.min_duration_s", default=0.5)),
        augmentor=None,
    )

    eval_batch_size = int(
        OmegaConf.select(
            cfg,
            "inference.batch_size",
            default=OmegaConf.select(cfg, "training.batch_size", default=8),
        )
    )
    num_workers = int(OmegaConf.select(cfg, "data.num_workers", default=0))
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=bool(OmegaConf.select(cfg, "data.pin_memory", default=True)),
        collate_fn=MDDDataCollator(),
    )

    # 3. Load trained model
    raw_ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = MDDLightningModule(cfg)
    model.load_state_dict(raw_ckpt["state_dict"], strict=True)
    del raw_ckpt
    model.to(device)
    model.eval()
    model.freeze()

    gop_head: GOPScoringHead = (
        model.gop_head
        if model.gop_head is not None
        else GOPScoringHead(num_phonemes=model.num_phonemes, blank_id=model.blank_id)
    )
    gop_threshold = float(
        OmegaConf.select(cfg, "inference.gop_threshold", default=model.gop_threshold)
    )
    beam_size = int(OmegaConf.select(cfg, "inference.beam_size", default=1))
    scorer = PronunciationScorer(
        good_threshold=max(-2.0, gop_threshold),
        acceptable_threshold=gop_threshold,
        poor_threshold=min(-8.0, gop_threshold),
    )

    # 4. Run evaluation loop
    all_pred_phonemes: list[list[str]] = []
    all_ref_phonemes: list[list[str]] = []
    all_pred_mdd: list[int] = []
    all_true_mdd: list[int] = []
    all_gop_scores: list[float] = []
    all_pred_diag: list[str] = []
    all_true_diag: list[Optional[str]] = []
    prediction_records: list[dict[str, Any]] = []
    sample_idx = 0

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with torch.inference_mode():
        for batch in test_loader:
            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            mdd_labels_batch = batch.get("mdd_labels")

            with amp_ctx:
                logits = model(input_values, attention_mask=attention_mask)
            logits = logits.float()
            input_lengths = model._get_input_lengths(logits, batch)

            decoded_ids_batch = (
                model.beam_decode(logits, beam_size=beam_size)
                if beam_size > 1
                else model.greedy_decode(logits)
            )

            # Extract canonical phoneme IDs (excluding -100 padding).
            canonical_ids_batch: list[list[int]] = []
            for i in range(labels.size(0)):
                valid_mask = labels[i] != -100
                canonical_ids_batch.append(labels[i][valid_mask].cpu().tolist())

            gop_tensors = gop_head(logits, canonical_ids_batch, input_lengths.to(device))

            for i, (pred_ids, ref_ids, gop_tensor) in enumerate(
                zip(decoded_ids_batch, canonical_ids_batch, gop_tensors)
            ):
                pred_ph = phoneme_set.decode(pred_ids)
                ref_ph = phoneme_set.decode(ref_ids)
                all_pred_phonemes.append(pred_ph)
                all_ref_phonemes.append(ref_ph)

                gop_list = [float(x) for x in gop_tensor.cpu().tolist()]
                pred_mdd = [1 if s >= gop_threshold else 0 for s in gop_list]
                all_gop_scores.extend(gop_list)
                all_pred_mdd.extend(pred_mdd)

                # Align predicted sequence to canonical phonemes for error diagnosis.
                aligned_diag = _align_predicted_to_canonical(pred_ph, ref_ph, scorer)
                pred_diag_utt = [
                    "correct" if m == 1 else (d if d != "correct" else "substitution")
                    for m, d in zip(pred_mdd, aligned_diag)
                ]
                all_pred_diag.extend(pred_diag_utt)

                meta = (
                    test_dataset.samples[sample_idx]
                    if sample_idx < len(test_dataset.samples)
                    else {}
                )
                sample_idx += 1

                if mdd_labels_batch is not None:
                    true_mdd_seq = mdd_labels_batch[i][: len(ref_ids)].cpu().tolist()
                else:
                    true_mdd_seq = [-1] * len(ref_ids)

                # Pad missing binary labels as unknown; never infer gold labels from model output.
                if len(true_mdd_seq) < len(ref_ids):
                    true_mdd_seq.extend([-1] * (len(ref_ids) - len(true_mdd_seq)))

                raw_error_types = meta.get("error_types")
                if isinstance(raw_error_types, str):
                    true_error_types = raw_error_types.split()
                elif isinstance(raw_error_types, (list, tuple)):
                    true_error_types = [str(value) for value in raw_error_types]
                else:
                    true_error_types = []
                true_error_types = [value.strip().lower() for value in true_error_types]

                if true_error_types and len(true_error_types) != len(ref_ids):
                    raise ValueError(
                        f"Manifest error_types length mismatch for {meta.get('audio_path', '')}: "
                        f"{len(true_error_types)} labels vs {len(ref_ids)} phonemes."
                    )

                for position, t_lbl in enumerate(true_mdd_seq):
                    t_lbl = int(t_lbl)
                    all_true_mdd.append(t_lbl)
                    true_type = true_error_types[position] if true_error_types else None
                    if true_type in ("", "uncertain", "unknown", "ignore", "-1"):
                        true_type = None
                    if t_lbl in (0, 1) and true_type in (
                        "correct",
                        "substitution",
                        "deletion",
                        "insertion",
                    ):
                        expected_label = 1 if true_type == "correct" else 0
                        if t_lbl != expected_label:
                            raise ValueError(
                                f"Manifest label mismatch for {meta.get('audio_path', '')} "
                                f"at phoneme {position}: mdd_labels={t_lbl}, "
                                f"error_types={true_type}."
                            )
                    all_true_diag.append(true_type or None)
                num_nan_gop = sum(1 for x in gop_list if math.isnan(x))
                valid_gops = [x for x in gop_list if math.isfinite(x)]
                rec_item: dict[str, Any] = {
                    "audio_path": meta.get("audio_path", ""),
                    "speaker_id": meta.get("speaker_id", ""),
                    "duration_s": float(meta.get("duration_s", 0.0)),
                    "start_s": meta.get("start_s"),
                    "end_s": meta.get("end_s"),
                    "text": meta.get("text", ""),
                    "ref_phonemes": ref_ph,
                    "pred_phonemes": pred_ph,
                    "gop_scores": [round(x, 4) for x in gop_list],
                    "num_nan_gop": num_nan_gop,
                    "mean_gop": round(sum(valid_gops) / len(valid_gops), 4)
                    if valid_gops
                    else None,
                }
                if any(lbl != -1 for lbl in true_mdd_seq):
                    rec_item["true_mdd"] = [int(x) for x in true_mdd_seq]
                if true_error_types:
                    rec_item["error_types"] = true_error_types
                prediction_records.append(rec_item)

    # 5. Compute metrics only where independent gold labels are available.
    valid_gold_labels = [label for label in all_true_mdd if label in (0, 1)]
    has_both_binary_classes = set(valid_gold_labels) == {0, 1}
    has_gold_diagnosis = any(label not in (None, -1) for label in all_true_diag)

    if not valid_gold_labels:
        logger.warning("No binary MDD gold labels found; FAR/FRR/F1/AUC are omitted.")
    elif not has_both_binary_classes:
        logger.warning(
            "MDD gold labels contain only one class; FAR/FRR/F1/AUC are omitted."
        )
    if not has_gold_diagnosis:
        logger.warning("No independent error_types found; DER is omitted.")

    metrics = MDDMetrics.compute_all_metrics(
        predictions=all_pred_phonemes,
        references=all_ref_phonemes,
        pred_labels=all_pred_mdd if has_both_binary_classes else None,
        true_labels=all_true_mdd if has_both_binary_classes else None,
        pred_diagnosis=all_pred_diag if has_gold_diagnosis else None,
        true_diagnosis=all_true_diag if has_gold_diagnosis else None,
        gop_scores=all_gop_scores if has_both_binary_classes else None,
    )

    total_ref_phonemes = sum(len(seq) for seq in all_ref_phonemes)
    table = _format_results_table(
        metrics=metrics,
        num_utterances=len(all_ref_phonemes),
        num_phonemes=total_ref_phonemes,
        checkpoint_path=ckpt_path,
    )
    print(table)
    logger.info("\n%s", table)

    # 6. Persist JSON report
    out_cfg_path = OmegaConf.select(cfg, "inference.output_path", default=None)
    if out_cfg_path:
        result_path = Path(to_absolute_path(str(out_cfg_path)))
    else:
        result_path = output_dir / "evaluation_results.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "test_manifest": str(test_manifest),
        "num_utterances": len(all_ref_phonemes),
        "num_phonemes": total_ref_phonemes,
        "gop_threshold": gop_threshold,
        "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", result_path)

    preds_cfg_path = OmegaConf.select(cfg, "inference.predictions_path", default=None)
    preds_path = (
        Path(to_absolute_path(str(preds_cfg_path)))
        if preds_cfg_path
        else (output_dir / "test_predictions.jsonl")
    )
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    with open(preds_path, "w", encoding="utf-8") as fh:
        for rec in prediction_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Saved %d per-utterance test predictions to %s", len(prediction_records), preds_path)
    return payload


if __name__ == "__main__":
    main()

