"""
Convert the JVS (Japanese Versatile Speech) corpus to Japanese MDD manifests.

Reads ``parallel100`` and ``nonpara30`` subsets from ``data/raw/jvs_ver1``,
maps OpenJTalk/HTS monophone labels in ``lab/mon/*.lab`` to the 47-token
``JapanesePhonemeSet`` IPA inventory, writes ``data/processed/jvs_metadata.jsonl``,
validates WAV files, and generates speaker-independent train/val/test manifests.

Usage:
    python scripts/prepare_jvs.py
    python scripts/prepare_jvs.py --jvs_dir data/raw/jvs_ver1 --output_dir data/japanese_mdd
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import (
    AudioValidationResult,
    compute_statistics,
    print_summary,
    split_dataset,
    validate_wav_file,
    write_manifest,
)
from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger

logger = setup_logger("mdd.prepare_jvs")

# Mapping from JVS OpenJTalk/HTS monophone labels to JapanesePhonemeSet IPA tokens.
# "sil" denotes utterance-boundary silence and is stripped; internal "pau" is kept.
HTS_TO_IPA: dict[str, Optional[str]] = {
    "sil": None,
    "pau": "pau",
    # Vowels (including devoiced I/U)
    "a": "a",
    "i": "i",
    "I": "i",
    "u": "ɯ",
    "U": "ɯ",
    "e": "e",
    "o": "o",
    # Stops
    "k": "k",
    "ky": "kʲ",
    "g": "g",
    "gy": "gʲ",
    "t": "t",
    "d": "d",
    "p": "p",
    "py": "pʲ",
    "b": "b",
    "by": "bʲ",
    # Affricates
    "ch": "tɕ",
    "ts": "ts",
    "j": "dʑ",
    "dy": "dʑ",
    # Fricatives
    "s": "s",
    "sh": "ɕ",
    "z": "z",
    "f": "ɸ",
    "h": "h",
    "hy": "hʲ",
    "v": "b",  # Loanword /v/ mapped to nearest native Japanese phoneme
    # Nasals
    "m": "m",
    "my": "mʲ",
    "n": "n",
    "ny": "nʲ",
    "N": "N",
    # Liquids & Glides
    "r": "ɾ",
    "ry": "ɾʲ",
    "y": "j",
    "w": "w",
    # Geminate obstruent
    "cl": "Q",
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for JVS dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare JVS corpus metadata and speaker-independent MDD manifests.",
    )
    parser.add_argument(
        "--jvs_dir",
        type=Path,
        default=Path("data/raw/jvs_ver1"),
        help="Root directory of jvs_ver1.",
    )
    parser.add_argument(
        "--metadata_out",
        type=Path,
        default=Path("data/processed/jvs_metadata.jsonl"),
        help="Path to write intermediate JVS metadata JSONL.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/japanese_mdd"),
        help="Output directory for manifests/, phoneme_vocab.json, and stats.json.",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["parallel100", "nonpara30"],
        help="JVS subsets to include (default: parallel100 nonpara30).",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Validation split ratio (default: 0.1).",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="Test split ratio (default: 0.1).",
    )
    parser.add_argument(
        "--min_duration_s",
        type=float,
        default=0.5,
        help="Minimum clip duration in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--max_duration_s",
        type=float,
        default=15.0,
        help="Maximum clip duration in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for speaker-independent splitting (default: 42).",
    )
    return parser.parse_args(argv)


def load_transcripts(transcript_path: Path) -> dict[str, str]:
    """Parse JVS ``transcripts_utf8.txt`` into ``{utt_id: text}``."""
    transcripts: dict[str, str] = {}
    if not transcript_path.exists():
        return transcripts
    for line in transcript_path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            utt_id, text = line.split(":", 1)
            transcripts[utt_id.strip()] = text.strip()
    return transcripts


def parse_lab_phonemes(lab_path: Path, valid_vocab: dict[str, int]) -> list[str]:
    """Read an HTS ``.lab`` file and convert labels to validated IPA tokens."""
    tokens: list[str] = []
    for line in lab_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        raw_label = parts[2]
        if raw_label not in HTS_TO_IPA:
            raise ValueError(f"Unmapped HTS label '{raw_label}' in {lab_path}")
        ipa = HTS_TO_IPA[raw_label]
        if ipa is None:
            continue
        if ipa not in valid_vocab:
            raise ValueError(f"Mapped IPA '{ipa}' not in JapanesePhonemeSet")
        tokens.append(ipa)

    # Strip leading/trailing pauses if present
    while tokens and tokens[0] == "pau":
        tokens.pop(0)
    while tokens and tokens[-1] == "pau":
        tokens.pop()
    return tokens


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    jvs_dir = Path(args.jvs_dir)
    if not jvs_dir.exists():
        raise FileNotFoundError(f"JVS directory not found: {jvs_dir}")

    phoneme_set = JapanesePhonemeSet()
    valid_vocab = phoneme_set.phoneme_to_id
    speaker_dirs = sorted(p for p in jvs_dir.iterdir() if p.is_dir() and p.name.startswith("jvs"))
    logger.info("Found %d speaker directories under %s", len(speaker_dirs), jvs_dir)

    valid_results: list[AudioValidationResult] = []
    invalid_results: list[AudioValidationResult] = []
    entries: list[dict[str, Any]] = []
    missing_lab = 0

    for spk_dir in speaker_dirs:
        speaker_id = spk_dir.name
        for subset in args.subsets:
            subset_dir = spk_dir / subset
            wav_dir = subset_dir / "wav24kHz16bit"
            lab_dir = subset_dir / "lab" / "mon"
            if not wav_dir.exists() or not lab_dir.exists():
                continue

            transcripts = load_transcripts(subset_dir / "transcripts_utf8.txt")
            for wav_path in sorted(wav_dir.glob("*.wav")):
                utt_id = wav_path.stem
                lab_path = lab_dir / f"{utt_id}.lab"
                if not lab_path.exists():
                    missing_lab += 1
                    invalid_results.append(
                        AudioValidationResult(path=wav_path, is_valid=False, error="missing_lab")
                    )
                    continue

                res = validate_wav_file(wav_path)
                if not res.is_valid:
                    invalid_results.append(res)
                    continue

                if res.duration_s < args.min_duration_s or res.duration_s > args.max_duration_s:
                    invalid_results.append(
                        AudioValidationResult(
                            path=wav_path, is_valid=False, error="duration_out_of_range"
                        )
                    )
                    continue

                phonemes = parse_lab_phonemes(lab_path, valid_vocab)
                if not phonemes:
                    invalid_results.append(
                        AudioValidationResult(path=wav_path, is_valid=False, error="empty_phonemes")
                    )
                    continue

                valid_results.append(res)
                entries.append(
                    {
                        "audio_path": str(wav_path.resolve()).replace("\\", "/"),
                        "text": transcripts.get(utt_id, ""),
                        "phonemes": " ".join(phonemes),
                        "duration_s": res.duration_s,
                        "speaker_id": speaker_id,
                    }
                )

    if missing_lab:
        logger.warning("Skipped %d WAV files without matching .lab files", missing_lab)

    # Write intermediate metadata JSONL
    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args.metadata_out, entries)
    logger.info("Wrote %d records to %s", len(entries), args.metadata_out)

    # Split speaker-independently and save manifests + vocab + stats
    train_set, val_set, test_set = split_dataset(
        entries=entries,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        speaker_independent=True,
    )

    manifests_dir = args.output_dir / "manifests"
    write_manifest(manifests_dir / "train.json", train_set)
    write_manifest(manifests_dir / "val.json", val_set)
    write_manifest(manifests_dir / "test.json", test_set)

    vocab_path = args.output_dir / "phoneme_vocab.json"
    phoneme_set.save_vocab(vocab_path)

    stats = compute_statistics(
        valid_results=valid_results,
        invalid_results=invalid_results,
        splits={"train": train_set, "val": val_set, "test": test_set},
    )
    stats_path = args.output_dir / "stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(stats, args.output_dir)


if __name__ == "__main__":
    main()
