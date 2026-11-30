"""
Generate Synthetic L2 Japanese Mispronunciation Benchmarks from JVS manifests.

Reads native ``val.json`` and ``test.json`` manifests and injects realistic
L2 Japanese learner errors (~12% phoneme substitutions + ~3% phoneme deletions)
into the canonical target phoneme sequence with ground-truth ``mdd_labels``
(``1`` = pronounced correctly, ``0`` = mispronounced) and ``error_types``.

- ``val_mdd_synth.json`` is reserved exclusively for GOP threshold calibration.
- ``test_mdd_synth.json`` is held out strictly for final MDD evaluation.

Usage:
    python scripts/build_synthetic_mdd.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger

logger = setup_logger("mdd.build_synthetic_mdd")

# Realistic L2 Japanese phoneme confusion pairs (canonical <-> confused phoneme).
CONFUSION_MAP: dict[str, list[str]] = {
    # Voicing pairs
    "k": ["g"],
    "g": ["k", "ŋ"],
    "t": ["d", "ts"],
    "d": ["t", "ɾ"],
    "s": ["z", "ɕ", "ts"],
    "z": ["s", "dʑ"],
    "p": ["b"],
    "b": ["p"],
    "tɕ": ["dʑ", "ɕ", "ts"],
    "dʑ": ["tɕ", "ʑ", "z"],
    # Palatalization pairs
    "ɕ": ["s", "tɕ"],
    "nʲ": ["n"],
    "kʲ": ["k"],
    "mʲ": ["m"],
    "gʲ": ["g"],
    "ɾʲ": ["ɾ"],
    "pʲ": ["p"],
    "bʲ": ["b"],
    "hʲ": ["h", "ç"],
    # Vowel confusions
    "ɯ": ["o", "i", "ɯː"],
    "o": ["ɯ", "a", "oː"],
    "i": ["e", "ɯ", "iː"],
    "e": ["i", "a", "eː"],
    "a": ["o", "e", "aː"],
    "aː": ["a"],
    "iː": ["i"],
    "ɯː": ["ɯ"],
    "eː": ["e"],
    "oː": ["o"],
    # Liquid, fricatives & moraic units
    "ɾ": ["d", "n"],
    "ɸ": ["h"],
    "h": ["ɸ", "ç"],
    "ts": ["s", "t"],
    "N": ["n", "m"],
    "n": ["N", "ɾ"],
    "m": ["N", "b"],
    "Q": ["t", "k"],
}


def corrupt_sequence(
    phonemes: list[str],
    rng: random.Random,
    valid_vocab: dict[str, int],
    sub_prob: float = 0.12,
    del_prob: float = 0.03,
) -> tuple[list[str], list[int], list[str]]:
    """Inject realistic substitutions and deletions into canonical phonemes.

    Returns:
        Tuple of ``(new_canonical_phonemes, mdd_labels, error_types)`` where
        ``1`` = correct (``"correct"``) and ``0`` = mispronounced
        (``"substitution"`` or ``"deletion"``).
    """
    out_phonemes: list[str] = []
    mdd_labels: list[int] = []
    error_types: list[str] = []

    for tok in phonemes:
        if tok == "pau":
            out_phonemes.append(tok)
            mdd_labels.append(1)
            error_types.append("correct")
            continue

        # Deletion simulation: learner omitted a canonical Q / N / vowel before this token.
        if rng.random() < del_prob:
            deleted_tok = rng.choice(["Q", "N", tok if tok in ("a", "i", "ɯ", "e", "o") else "Q"])
            if deleted_tok != tok and deleted_tok in valid_vocab:
                out_phonemes.append(deleted_tok)
                mdd_labels.append(0)
                error_types.append("deletion")

        # Substitution simulation: learner mispronounced `tok` as a confused phoneme.
        candidates = [c for c in CONFUSION_MAP.get(tok, []) if c != tok and c in valid_vocab]
        if candidates and rng.random() < sub_prob:
            confused_canon = rng.choice(candidates)
            out_phonemes.append(confused_canon)
            mdd_labels.append(0)
            error_types.append("substitution")
        else:
            out_phonemes.append(tok)
            mdd_labels.append(1)
            error_types.append("correct")

    return out_phonemes, mdd_labels, error_types


def process_manifest(
    src_path: Path,
    dst_path: Path,
    seed: int,
    sub_prob: float,
    del_prob: float,
    valid_vocab: dict[str, int],
) -> None:
    """Create synthetic L2 MDD manifest from a native JSONL manifest."""
    rng = random.Random(seed)
    entries = [
        json.loads(line)
        for line in src_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    err_counter: Counter[str] = Counter()
    total_phonemes = 0
    out_lines: list[str] = []

    for entry in entries:
        canon_tokens = entry["phonemes"].split()
        new_tokens, mdd_labels, error_types = corrupt_sequence(
            canon_tokens,
            rng=rng,
            valid_vocab=valid_vocab,
            sub_prob=sub_prob,
            del_prob=del_prob,
        )
        new_entry = dict(entry)
        new_entry["phonemes"] = " ".join(new_tokens)
        new_entry["mdd_labels"] = " ".join(str(x) for x in mdd_labels)
        new_entry["error_types"] = " ".join(error_types)
        out_lines.append(json.dumps(new_entry, ensure_ascii=False))

        total_phonemes += len(mdd_labels)
        err_counter.update(error_types)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    n_err = err_counter["substitution"] + err_counter["deletion"]
    logger.info(
        "Wrote %d utts (%d phonemes | correct=%d, sub=%d, del=%d, err_rate=%.2f%%) -> %s",
        len(entries),
        total_phonemes,
        err_counter["correct"],
        err_counter["substitution"],
        err_counter["deletion"],
        (n_err / max(total_phonemes, 1)) * 100.0,
        dst_path,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build synthetic L2 MDD benchmarks.")
    parser.add_argument("--manifests_dir", type=Path, default=Path("data/japanese_mdd/manifests"))
    parser.add_argument("--sub_prob", type=float, default=0.12)
    parser.add_argument("--del_prob", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    vocab_path = args.manifests_dir.parent / "phoneme_vocab.json"
    ps = JapanesePhonemeSet.load_vocab(vocab_path) if vocab_path.exists() else JapanesePhonemeSet()
    valid_vocab = ps.phoneme_to_id

    process_manifest(
        src_path=args.manifests_dir / "val.json",
        dst_path=args.manifests_dir / "val_mdd_synth.json",
        seed=args.seed,
        sub_prob=args.sub_prob,
        del_prob=args.del_prob,
        valid_vocab=valid_vocab,
    )
    process_manifest(
        src_path=args.manifests_dir / "test.json",
        dst_path=args.manifests_dir / "test_mdd_synth.json",
        seed=args.seed + 1,
        sub_prob=args.sub_prob,
        del_prob=args.del_prob,
        valid_vocab=valid_vocab,
    )


if __name__ == "__main__":
    main()
