"""
Data preparation script for Japanese Mispronunciation Detection (MDD).

Scans an audio directory for WAV files, validates each file (sample rate,
channel count, readability/corruption, duration), attaches optional metadata
or sidecar transcriptions, splits into train/val/test sets (default 80/10/10),
writes JSON-Lines manifests, exports the phoneme vocabulary, and prints
comprehensive dataset statistics.

Usage:
    python scripts/prepare_data.py --data_dir data/raw --output_dir data/processed
    python scripts/prepare_data.py --data_dir data/raw --output_dir data/japanese_mdd --speaker_independent
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Ensure project root is importable when running `python scripts/prepare_data.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger

logger = setup_logger("mdd.prepare_data")


@dataclass
class AudioValidationResult:
    """Metadata and validation status for a single audio file."""

    path: Path
    is_valid: bool
    sample_rate: int = 0
    num_channels: int = 0
    num_frames: int = 0
    duration_s: float = 0.0
    error: Optional[str] = None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for data preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare and validate audio manifests for Japanese MDD.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory containing raw WAV files (and optional metadata).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory where manifests/ and stats will be saved.",
    )
    parser.add_argument(
        "--metadata_file",
        type=Path,
        default=None,
        help="Optional CSV, TSV, or JSONL file with text/phonemes/speaker_id/mdd_labels.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Fraction of data assigned to validation split (default: 0.1).",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="Fraction of data assigned to test split (default: 0.1).",
    )
    parser.add_argument(
        "--target_sr",
        type=int,
        default=16_000,
        help="Expected target sample rate in Hz for warnings (default: 16000).",
    )
    parser.add_argument(
        "--min_duration_s",
        type=float,
        default=0.0,
        help="Minimum valid clip duration in seconds (default: 0.0).",
    )
    parser.add_argument(
        "--max_duration_s",
        type=float,
        default=float("inf"),
        help="Maximum valid clip duration in seconds (default: inf).",
    )
    parser.add_argument(
        "--speaker_independent",
        action="store_true",
        help="Split by speaker_id when >= 3 distinct speakers are present.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    return parser.parse_args(argv)


def validate_wav_file(path: Path) -> AudioValidationResult:
    """Validate a WAV file using torchaudio, soundfile, or stdlib wave."""
    if not path.exists() or not path.is_file():
        return AudioValidationResult(path=path, is_valid=False, error="file_missing")
    if path.stat().st_size == 0:
        return AudioValidationResult(path=path, is_valid=False, error="empty_file")

    # Try stdlib wave first for zero-dependency PCM WAV validation, then torchaudio.
    try:
        with wave.open(str(path), "rb") as wf:
            sample_rate = wf.getframerate()
            num_channels = wf.getnchannels()
            num_frames = wf.getnframes()
            # Read first frame to verify payload integrity beyond RIFF header.
            if num_frames > 0:
                wf.readframes(1)
        if sample_rate <= 0 or num_channels <= 0 or num_frames <= 0:
            return AudioValidationResult(
                path=path, is_valid=False, error="invalid_audio_params"
            )
        duration_s = round(num_frames / float(sample_rate), 4)
        return AudioValidationResult(
            path=path,
            is_valid=True,
            sample_rate=sample_rate,
            num_channels=num_channels,
            num_frames=num_frames,
            duration_s=duration_s,
        )
    except wave.Error:
        # Non-PCM WAV (e.g., IEEE float) – fall back to torchaudio or soundfile.
        pass
    except Exception as exc:
        return AudioValidationResult(path=path, is_valid=False, error=str(exc))

    try:
        import soundfile as sf  # type: ignore[import-untyped]

        info = sf.info(str(path))
        if info.samplerate <= 0 or info.channels <= 0 or info.frames <= 0:
            return AudioValidationResult(
                path=path, is_valid=False, error="invalid_audio_params"
            )
        return AudioValidationResult(
            path=path,
            is_valid=True,
            sample_rate=int(info.samplerate),
            num_channels=int(info.channels),
            num_frames=int(info.frames),
            duration_s=round(float(info.duration), 4),
        )
    except ImportError:
        pass
    except Exception as exc:
        return AudioValidationResult(path=path, is_valid=False, error=str(exc))

    try:
        import torchaudio  # type: ignore[import-untyped]

        info = torchaudio.info(str(path))
        if info.sample_rate <= 0 or info.num_channels <= 0 or info.num_frames <= 0:
            return AudioValidationResult(
                path=path, is_valid=False, error="invalid_audio_params"
            )
        return AudioValidationResult(
            path=path,
            is_valid=True,
            sample_rate=int(info.sample_rate),
            num_channels=int(info.num_channels),
            num_frames=int(info.num_frames),
            duration_s=round(info.num_frames / float(info.sample_rate), 4),
        )
    except Exception as exc:
        return AudioValidationResult(path=path, is_valid=False, error=str(exc))


def load_metadata(metadata_file: Optional[Path]) -> dict[str, dict[str, Any]]:
    """Load optional metadata indexed by path, filename, or stem."""
    if metadata_file is None:
        return {}
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

    records: list[dict[str, Any]] = []
    suffix = metadata_file.suffix.lower()

    if suffix in {".jsonl", ".json"}:
        with open(metadata_file, "r", encoding="utf-8") as fh:
            content = fh.read().strip()
            if content.startswith("["):
                loaded = json.loads(content)
                if isinstance(loaded, list):
                    records = [r for r in loaded if isinstance(r, dict)]
            else:
                for line in content.splitlines():
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with open(metadata_file, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            records = [dict(row) for row in reader]
    else:
        raise ValueError(f"Unsupported metadata format: {metadata_file.suffix}")

    index: dict[str, dict[str, Any]] = {}
    for rec in records:
        for key_field in ("audio_path", "filename", "file", "utt_id", "id"):
            val = rec.get(key_field)
            if val:
                p = Path(str(val))
                index[str(val)] = rec
                index[p.name] = rec
                index[p.stem] = rec
    return index


def infer_entry_fields(
    wav_path: Path,
    data_dir: Path,
    duration_s: float,
    metadata_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a manifest record for a validated WAV file."""
    rel_path = str(wav_path.relative_to(data_dir)).replace("\\", "/")
    meta = (
        metadata_index.get(str(wav_path))
        or metadata_index.get(rel_path)
        or metadata_index.get(wav_path.name)
        or metadata_index.get(wav_path.stem)
        or {}
    )

    text = str(meta.get("text", "")).strip()
    phonemes = str(meta.get("phonemes", "")).strip()

    # Check sidecar text (.txt) or phoneme (.phn/.lab) files if absent in metadata.
    if not text:
        txt_sidecar = wav_path.with_suffix(".txt")
        if txt_sidecar.exists():
            text = txt_sidecar.read_text(encoding="utf-8").strip()
    if not phonemes:
        for ext in (".phn", ".lab"):
            phn_sidecar = wav_path.with_suffix(ext)
            if phn_sidecar.exists():
                phonemes = phn_sidecar.read_text(encoding="utf-8").strip()
                break

    # Infer speaker ID from metadata, parent folder, or filename prefix.
    speaker_id = str(meta.get("speaker_id", "")).strip()
    if not speaker_id:
        rel_parts = wav_path.relative_to(data_dir).parts
        if len(rel_parts) > 1:
            speaker_id = rel_parts[0]
        elif "_" in wav_path.stem:
            speaker_id = wav_path.stem.split("_")[0]
        else:
            speaker_id = "spk_unknown"

    entry: dict[str, Any] = {
        "audio_path": str(wav_path.resolve()).replace("\\", "/"),
        "text": text,
        "phonemes": phonemes,
        "duration_s": duration_s,
        "speaker_id": speaker_id,
    }
    if meta.get("mdd_labels"):
        entry["mdd_labels"] = str(meta["mdd_labels"]).strip()

    return entry


def split_dataset(
    entries: list[dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    speaker_independent: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split entries into train, val, and test partitions."""
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}. "
            "Must satisfy val_ratio >= 0, test_ratio >= 0, and val_ratio + test_ratio < 1.0."
        )

    rng = random.Random(seed)
    n_total = len(entries)
    if n_total == 0:
        return [], [], []

    # Speaker-independent split when requested and at least 3 speakers exist.
    speakers = sorted({e["speaker_id"] for e in entries})
    if speaker_independent and len(speakers) >= 3:
        by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in entries:
            by_speaker[e["speaker_id"]].append(e)

        rng.shuffle(speakers)
        n_spk = len(speakers)
        n_test_spk = max(1, round(n_spk * test_ratio)) if test_ratio > 0 else 0
        n_val_spk = max(1, round(n_spk * val_ratio)) if val_ratio > 0 else 0
        while n_test_spk + n_val_spk >= n_spk:
            if n_test_spk >= n_val_spk and n_test_spk > 0:
                n_test_spk -= 1
            elif n_val_spk > 0:
                n_val_spk -= 1

        test_spks = set(speakers[:n_test_spk])
        val_spks = set(speakers[n_test_spk : n_test_spk + n_val_spk])

        train_set = [e for e in entries if e["speaker_id"] not in test_spks | val_spks]
        val_set = [e for e in entries if e["speaker_id"] in val_spks]
        test_set = [e for e in entries if e["speaker_id"] in test_spks]
        return train_set, val_set, test_set

    # Random utterance-level split (80/10/10 by default).
    shuffled = list(entries)
    rng.shuffle(shuffled)

    n_test = round(n_total * test_ratio)
    n_val = round(n_total * val_ratio)
    if test_ratio > 0 and n_total >= 3 and n_test == 0:
        n_test = 1
    if val_ratio > 0 and n_total >= 3 and n_val == 0:
        n_val = 1
    if n_test + n_val >= n_total:
        n_test = min(n_test, max(0, n_total - 1))
        n_val = min(n_val, max(0, n_total - 1 - n_test))

    test_set = shuffled[:n_test]
    val_set = shuffled[n_test : n_test + n_val]
    train_set = shuffled[n_test + n_val :]
    return train_set, val_set, test_set


def compute_statistics(
    valid_results: list[AudioValidationResult],
    invalid_results: list[AudioValidationResult],
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute summary statistics and duration distribution across splits."""
    durations = [r.duration_s for r in valid_results]
    total_duration_s = round(sum(durations), 3)

    if durations:
        mean_dur = round(statistics.mean(durations), 3)
        median_dur = round(statistics.median(durations), 3)
        min_dur = round(min(durations), 3)
        max_dur = round(max(durations), 3)
        std_dur = round(statistics.pstdev(durations), 3) if len(durations) > 1 else 0.0
    else:
        mean_dur = median_dur = min_dur = max_dur = std_dur = 0.0

    # Duration histogram buckets.
    buckets = {
        "<1s": sum(1 for d in durations if d < 1.0),
        "1-3s": sum(1 for d in durations if 1.0 <= d < 3.0),
        "3-5s": sum(1 for d in durations if 3.0 <= d < 5.0),
        "5-10s": sum(1 for d in durations if 5.0 <= d < 10.0),
        "10-15s": sum(1 for d in durations if 10.0 <= d <= 15.0),
        ">15s": sum(1 for d in durations if d > 15.0),
    }

    sr_counts = dict(Counter(r.sample_rate for r in valid_results))
    ch_counts = dict(Counter(r.num_channels for r in valid_results))
    error_counts = dict(Counter(r.error or "unknown" for r in invalid_results))

    all_entries = [e for split_items in splits.values() for e in split_items]
    num_speakers = len({e["speaker_id"] for e in all_entries})

    split_stats = {
        name: {
            "num_samples": len(items),
            "total_duration_s": round(sum(item["duration_s"] for item in items), 3),
        }
        for name, items in splits.items()
    }

    return {
        "total_scanned": len(valid_results) + len(invalid_results),
        "valid_samples": len(valid_results),
        "invalid_samples": len(invalid_results),
        "invalid_reasons": error_counts,
        "total_duration_s": total_duration_s,
        "total_duration_hours": round(total_duration_s / 3600.0, 4),
        "num_speakers": num_speakers,
        "duration_stats": {
            "min_s": min_dur,
            "max_s": max_dur,
            "mean_s": mean_dur,
            "median_s": median_dur,
            "std_s": std_dur,
        },
        "duration_distribution": buckets,
        "sample_rates": {str(k): v for k, v in sr_counts.items()},
        "channels": {str(k): v for k, v in ch_counts.items()},
        "splits": split_stats,
    }


def write_manifest(path: Path, entries: list[dict[str, Any]]) -> None:
    """Write a list of manifest dictionaries as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def print_summary(stats: dict[str, Any], output_dir: Path) -> None:
    """Print a formatted dataset summary to stdout."""
    dur = stats["duration_stats"]
    print("\n" + "=" * 68)
    print("Japanese MDD Dataset Preparation Summary")
    print("=" * 68)
    print(f"Output directory     : {output_dir}")
    print(f"Total WAV scanned    : {stats['total_scanned']}")
    print(f"Valid samples        : {stats['valid_samples']}")
    print(f"Invalid / skipped    : {stats['invalid_samples']}")
    print(f"Unique speakers      : {stats['num_speakers']}")
    print(
        f"Total duration       : {stats['total_duration_s']:.2f} s "
        f"({stats['total_duration_hours']:.3f} h)"
    )
    print(
        f"Duration (min/med/mean/max): "
        f"{dur['min_s']:.2f}s / {dur['median_s']:.2f}s / "
        f"{dur['mean_s']:.2f}s / {dur['max_s']:.2f}s"
    )
    print("\nDuration distribution:")
    for bucket, count in stats["duration_distribution"].items():
        print(f"  {bucket:<8}: {count}")
    print("\nSplits:")
    for split_name, info in stats["splits"].items():
        print(
            f"  {split_name:<6}: {info['num_samples']:>6} samples | "
            f"{info['total_duration_s']:>8.2f} s"
        )
    print("=" * 68 + "\n")


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    """Run dataset validation, splitting, manifest creation, and reporting."""
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    wav_files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    logger.info("Found %d WAV files under %s", len(wav_files), data_dir)

    metadata_index = load_metadata(args.metadata_file)

    valid_results: list[AudioValidationResult] = []
    invalid_results: list[AudioValidationResult] = []
    entries: list[dict[str, Any]] = []

    for wav_path in wav_files:
        res = validate_wav_file(wav_path)
        if not res.is_valid:
            logger.warning("Skipping invalid WAV %s (%s)", wav_path, res.error)
            invalid_results.append(res)
            continue

        if res.duration_s < args.min_duration_s or res.duration_s > args.max_duration_s:
            logger.debug(
                "Skipping %s due to duration %.2fs outside [%.2f, %.2f]",
                wav_path,
                res.duration_s,
                args.min_duration_s,
                args.max_duration_s,
            )
            invalid_results.append(
                AudioValidationResult(
                    path=wav_path, is_valid=False, error="duration_out_of_range"
                )
            )
            continue

        if res.sample_rate != args.target_sr:
            logger.warning(
                "%s has sample rate %d Hz (expected %d Hz; will be resampled at load)",
                wav_path.name,
                res.sample_rate,
                args.target_sr,
            )
        if res.num_channels > 1:
            logger.warning(
                "%s has %d channels (expected mono; will be downmixed at load)",
                wav_path.name,
                res.num_channels,
            )

        valid_results.append(res)
        entries.append(
            infer_entry_fields(wav_path, data_dir, res.duration_s, metadata_index)
        )

    train_set, val_set, test_set = split_dataset(
        entries=entries,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        speaker_independent=args.speaker_independent,
    )

    manifests_dir = output_dir / "manifests"
    write_manifest(manifests_dir / "train.json", train_set)
    write_manifest(manifests_dir / "val.json", val_set)
    write_manifest(manifests_dir / "test.json", test_set)

    # Persist canonical phoneme vocabulary alongside manifests.
    JapanesePhonemeSet().save_vocab(output_dir / "phoneme_vocab.json")

    splits = {"train": train_set, "val": val_set, "test": test_set}
    stats = compute_statistics(valid_results, invalid_results, splits)
    stats_path = output_dir / "dataset_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print_summary(stats, output_dir)
    logger.info("Saved manifests to %s and stats to %s", manifests_dir, stats_path)
    return stats


if __name__ == "__main__":
    main()
