"""
Inference entry point for Japanese Mispronunciation Detection (MDD).

Supports single WAV files or directories of WAV files, runs end-to-end
phoneme prediction and GOP scoring via :class:`MDDPredictor`, assesses
pronunciation quality via :class:`PronunciationScorer`, prints a readable
report, and saves JSON results.

Usage:
    python scripts/inference.py inference.checkpoint_path=outputs/checkpoints/best.ckpt \\
        +inference.audio_path=sample.wav \\
        +inference.canonical_phonemes="k o N n i tɕ i w a"

    python scripts/inference.py inference.checkpoint_path=outputs/checkpoints/best.ckpt \\
        +inference.audio_path=data/test_audio/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

# Ensure project root is importable when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predictor import MDDPredictor, MDDResult
from src.inference.scorer import PronunciationScorer
from src.utils.logger import setup_logger


def _resolve_checkpoint_path(cfg: DictConfig) -> Path:
    """Resolve checkpoint path from inference.checkpoint_path or model.checkpoint_path."""
    ckpt = OmegaConf.select(cfg, "inference.checkpoint_path", default=None)
    if not ckpt:
        ckpt = OmegaConf.select(cfg, "model.checkpoint_path", default=None)
    if not ckpt:
        raise ValueError(
            "Checkpoint path is required. Pass `inference.checkpoint_path=/path/to/model.ckpt`."
        )
    ckpt_path = Path(to_absolute_path(str(ckpt)))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return ckpt_path


def _resolve_input_paths(cfg: DictConfig) -> list[Path]:
    """Collect audio file(s) from a single file path or directory."""
    raw_input = (
        OmegaConf.select(cfg, "inference.audio_path", default=None)
        or OmegaConf.select(cfg, "inference.input_path", default=None)
        or OmegaConf.select(cfg, "input_path", default=None)
    )
    if not raw_input:
        raise ValueError(
            "Input audio path is required. Pass `+inference.audio_path=/path/to/audio.wav` "
            "or `+inference.audio_path=/path/to/audio_dir/`."
        )

    input_path = Path(to_absolute_path(str(raw_input)))
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        return [input_path]

    wav_files = sorted(
        p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under directory: {input_path}")
    return wav_files


def _find_sidecar_canonical(audio_path: Path) -> tuple[Optional[str], str]:
    """Look for optional sidecar phoneme (.phn/.lab) and text (.txt) files."""
    canonical_phonemes: Optional[str] = None
    canonical_text = ""

    for ext in (".phn", ".lab"):
        sidecar = audio_path.with_suffix(ext)
        if sidecar.exists():
            canonical_phonemes = sidecar.read_text(encoding="utf-8").strip()
            break

    txt_sidecar = audio_path.with_suffix(".txt")
    if txt_sidecar.exists():
        canonical_text = txt_sidecar.read_text(encoding="utf-8").strip()

    return canonical_phonemes, canonical_text


def _print_result(
    audio_path: Path,
    result: MDDResult,
    canonical_phonemes: Optional[str],
    report: Optional[dict[str, Any]],
) -> None:
    """Print human-readable inference & pronunciation assessment output."""
    print("\n" + "-" * 72)
    print(f"Audio              : {audio_path}")
    print(f"Predicted phonemes : {result.predicted_phonemes or '<empty>'}")
    if canonical_phonemes:
        print(f"Canonical phonemes : {canonical_phonemes}")
    if report is not None:
        print(
            f"Overall score      : {report['overall_score']:.2f} / 100 "
            f"({report['assessment']})"
        )
        print(f"Fluency score      : {report['fluency_score']:.2f} / 100")
        print(
            f"Phoneme accuracy   : {report['num_correct']}/{report['num_phonemes']} "
            f"({report['accuracy'] * 100:.1f}%)"
        )
        if report["phoneme_scores"]:
            print("\nPer-phoneme breakdown:")
            print(f"  {'#':<3} {'Phoneme':<8} {'GOP':>8} {'Score':>7} {'Status':<11} {'Error'}")
            for idx, ps in enumerate(report["phoneme_scores"], start=1):
                status = "OK" if ps["is_correct"] else "ERROR"
                err = ps["error_type"] or "-"
                print(
                    f"  {idx:<3} {ps['phoneme']:<8} {ps['raw_gop']:>8.3f} "
                    f"{ps['score']:>7.1f} {status:<11} {err}"
                )
    print("-" * 72)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> list[dict[str, Any]]:
    """Run MDD inference and pronunciation scoring."""
    output_dir = Path(to_absolute_path(str(cfg.get("output_dir", "outputs"))))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mdd.inference", log_dir=output_dir / "logs")

    ckpt_path = _resolve_checkpoint_path(cfg)
    audio_paths = _resolve_input_paths(cfg)
    device = str(OmegaConf.select(cfg, "inference.device", default="auto"))

    cli_canonical = OmegaConf.select(cfg, "inference.canonical_phonemes", default=None)
    cli_text = str(OmegaConf.select(cfg, "inference.canonical_text", default="") or "")
    gop_threshold = float(OmegaConf.select(cfg, "inference.gop_threshold", default=-5.0))
    include_detail = bool(
        OmegaConf.select(cfg, "inference.include_phoneme_detail", default=True)
    )

    predictor = MDDPredictor(checkpoint_path=ckpt_path, device=device, cfg=cfg)
    scorer = PronunciationScorer(
        good_threshold=max(-2.0, gop_threshold),
        acceptable_threshold=gop_threshold,
        poor_threshold=min(-8.0, gop_threshold),
    )

    canonical_list: list[Optional[str]] = []
    text_list: list[str] = []
    for path in audio_paths:
        if cli_canonical is not None and len(audio_paths) == 1:
            canonical_list.append(str(cli_canonical))
            text_list.append(cli_text)
        else:
            sidecar_phn, sidecar_txt = _find_sidecar_canonical(path)
            canonical_list.append(sidecar_phn or (str(cli_canonical) if cli_canonical else None))
            text_list.append(sidecar_txt or cli_text)

    logger.info("Running inference on %d audio file(s)...", len(audio_paths))
    results = predictor.predict_batch(audio_paths, canonical_list)

    serialized_records: list[dict[str, Any]] = []
    for path, canonical, text, result in zip(audio_paths, canonical_list, text_list, results):
        report: Optional[dict[str, Any]] = None
        can_tokens = canonical.strip().split() if canonical else []
        if can_tokens and len(result.gop_scores) == len(can_tokens):
            can_ids = predictor.phoneme_set.encode(can_tokens)
            pred_tokens = result.predicted_phonemes.split() if result.predicted_phonemes else []
            pred_ids = predictor.phoneme_set.encode(pred_tokens) if pred_tokens else []

            utt_score = scorer.score_utterance(
                gop_scores=result.gop_scores,
                phoneme_ids=can_ids,
                phoneme_set=predictor.phoneme_set,
                predicted_ids=pred_ids,
            )
            report = scorer.generate_report(utt_score, canonical_text=text)
        elif can_tokens:
            logger.warning(
                "Skipping PronunciationScorer for %s: expected %d GOP scores, got %d.",
                path,
                len(can_tokens),
                len(result.gop_scores),
            )

        _print_result(path, result, canonical, report)

        record: dict[str, Any] = {
            "audio_path": str(path),
            "predicted_phonemes": result.predicted_phonemes,
            "canonical_phonemes": canonical,
            "utterance_score": result.utterance_score,
        }
        if report is not None:
            record["assessment"] = report
            if not include_detail:
                record["assessment"].pop("phoneme_scores", None)
        elif include_detail:
            record["gop_scores"] = result.gop_scores
            record["mdd_labels"] = result.mdd_labels

        serialized_records.append(record)

    # Save JSON output
    out_cfg_path = OmegaConf.select(cfg, "inference.output_path", default=None)
    if out_cfg_path:
        output_file = Path(to_absolute_path(str(out_cfg_path)))
    else:
        output_file = output_dir / "predictions" / "inference_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(serialized_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved inference results to %s", output_file)
    return serialized_records


if __name__ == "__main__":
    main()
