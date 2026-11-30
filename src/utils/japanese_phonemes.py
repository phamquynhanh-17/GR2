"""
JapanesePhonemeSet – complete Japanese IPA phoneme inventory.

Provides a canonical phoneme-to-ID mapping suitable for CTC-based
speech recognition and Mispronunciation Detection (MDD) models.

The inventory covers standard Japanese phonemes in IPA notation,
including vowel length distinctions, palatalised consonants,
moraic nasal (N), geminate marker (Q), and CTC-specific tokens.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class JapanesePhonemeSet:
    """Japanese phoneme inventory with encode / decode helpers.

    The default inventory is built at construction time and can be
    persisted to (or loaded from) a JSON vocabulary file.

    Attributes
    ----------
    PHONEME_INVENTORY : list[str]
        Ordered list of phonemes that defines the canonical ID mapping.
    """

    # ==================================================================
    # Phoneme inventory – order determines integer IDs.
    # ==================================================================

    PHONEME_INVENTORY: list[str] = [
        # --- Special / CTC tokens ---
        "<pad>",     # 0  – padding token
        "<blank>",   # 1  – CTC blank
        "<unk>",     # 2  – unknown phoneme

        # --- Vowels (short) ---
        "a",         # 3
        "i",         # 4
        "ɯ",         # 5
        "e",         # 6
        "o",         # 7

        # --- Vowels (long) ---
        "aː",        # 8
        "iː",        # 9
        "ɯː",        # 10
        "eː",        # 11
        "oː",        # 12

        # --- Stops (voiceless) ---
        "k",         # 13
        "kʲ",        # 14
        "t",         # 15
        "p",         # 16
        "pʲ",        # 17

        # --- Stops (voiced) ---
        "g",         # 18
        "gʲ",        # 19
        "d",         # 20
        "b",         # 21
        "bʲ",        # 22

        # --- Affricates ---
        "tɕ",        # 23
        "dʑ",        # 24
        "ts",        # 25

        # --- Fricatives ---
        "s",         # 26
        "ɕ",         # 27
        "z",         # 28
        "ʑ",         # 29
        "ɸ",         # 30
        "h",         # 31
        "hʲ",        # 32
        "ç",         # 33

        # --- Nasals ---
        "m",         # 34
        "mʲ",        # 35
        "n",         # 36
        "nʲ",        # 37
        "ɲ",         # 38
        "ŋ",         # 39
        "N",         # 40  – moraic nasal (ん)

        # --- Liquids ---
        "ɾ",         # 41
        "ɾʲ",        # 42

        # --- Glides ---
        "j",         # 43
        "w",         # 44

        # --- Special phonological markers ---
        "Q",         # 45  – geminate / moraic obstruent (っ)
        "pau",       # 46  – pause / silence
    ]

    # Pre-computed category sets for fast look-up.
    _VOWELS: frozenset[str] = frozenset(
        ["a", "i", "ɯ", "e", "o", "aː", "iː", "ɯː", "eː", "oː"]
    )

    _CONSONANTS: frozenset[str] = frozenset(
        [
            "k", "kʲ", "g", "gʲ", "t", "tɕ", "d", "dʑ", "ts",
            "p", "pʲ", "b", "bʲ",
            "s", "ɕ", "z", "ʑ", "ɸ", "h", "hʲ", "ç",
            "m", "mʲ", "n", "nʲ", "ɲ", "ŋ",
            "ɾ", "ɾʲ", "j", "w",
        ]
    )

    _SPECIALS: frozenset[str] = frozenset(
        ["<pad>", "<blank>", "<unk>", "N", "Q", "pau"]
    )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, inventory: list[str] | None = None) -> None:
        """Initialise with the default or a custom phoneme inventory.

        Parameters
        ----------
        inventory : list[str] | None
            Custom ordered phoneme list.  *None* uses the built-in
            ``PHONEME_INVENTORY``.
        """
        inv = inventory if inventory is not None else self.PHONEME_INVENTORY
        self._phoneme_to_id: dict[str, int] = {p: i for i, p in enumerate(inv)}
        self._id_to_phoneme: dict[int, str] = {i: p for i, p in enumerate(inv)}
        self._inventory: list[str] = list(inv)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def phoneme_to_id(self) -> dict[str, int]:
        """Mapping from phoneme string to integer ID."""
        return dict(self._phoneme_to_id)

    @property
    def id_to_phoneme(self) -> dict[int, str]:
        """Mapping from integer ID to phoneme string."""
        return dict(self._id_to_phoneme)

    @property
    def num_phonemes(self) -> int:
        """Total number of phonemes (including special tokens)."""
        return len(self._inventory)

    @property
    def pad_id(self) -> int:
        """Integer ID of the padding token ``<pad>``."""
        return self._phoneme_to_id["<pad>"]

    @property
    def blank_id(self) -> int:
        """Integer ID of the CTC blank token ``<blank>``."""
        return self._phoneme_to_id["<blank>"]

    @property
    def unk_id(self) -> int:
        """Integer ID of the unknown token ``<unk>``."""
        return self._phoneme_to_id["<unk>"]

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, phoneme_list: list[str]) -> list[int]:
        """Convert a list of phoneme strings to integer IDs.

        Unknown phonemes are mapped to ``<unk>``.

        Parameters
        ----------
        phoneme_list : list[str]
            Sequence of phoneme strings.

        Returns
        -------
        list[int]
            Corresponding integer IDs.
        """
        unk_id = self._phoneme_to_id["<unk>"]
        ids: list[int] = []
        for p in phoneme_list:
            pid = self._phoneme_to_id.get(p)
            if pid is None:
                logger.warning("Unknown phoneme '%s' → mapped to <unk>", p)
                pid = unk_id
            ids.append(pid)
        return ids

    def decode(self, id_list: list[int]) -> list[str]:
        """Convert integer IDs back to phoneme strings.

        Parameters
        ----------
        id_list : list[int]
            Sequence of integer IDs.

        Returns
        -------
        list[str]
            Corresponding phoneme strings.  Unknown IDs are rendered
            as ``<unk>``.
        """
        return [
            self._id_to_phoneme.get(i, "<unk>") for i in id_list
        ]

    # ------------------------------------------------------------------
    # Text-to-phoneme placeholder
    # ------------------------------------------------------------------

    @staticmethod
    def text_to_phonemes(text: str) -> list[str]:
        """Convert Japanese text to a phoneme sequence.

        .. note::

            This is a **placeholder**.  A production implementation
            should use an external grapheme-to-phoneme (G2P) engine such
            as `pyopenjtalk <https://github.com/r9y9/pyopenjtalk>`_,
            `MeCab <https://taku910.github.io/mecab/>`_ + UniDic, or
            `espeak-ng <https://github.com/espeak-ng/espeak-ng>`_.

        Raises
        ------
        NotImplementedError
            Always – to remind callers to integrate a real G2P backend.
        """
        raise NotImplementedError(
            "text_to_phonemes() is not implemented.  "
            "Integrate a Japanese G2P engine such as pyopenjtalk "
            "(https://github.com/r9y9/pyopenjtalk) or espeak-ng."
        )

    # ------------------------------------------------------------------
    # Category queries
    # ------------------------------------------------------------------

    def is_vowel(self, phoneme: str) -> bool:
        """Return *True* if *phoneme* is a vowel (short or long)."""
        return phoneme in self._VOWELS

    def is_consonant(self, phoneme: str) -> bool:
        """Return *True* if *phoneme* is a consonant (including glides)."""
        return phoneme in self._CONSONANTS

    def is_special(self, phoneme: str) -> bool:
        """Return *True* if *phoneme* is a special / control token."""
        return phoneme in self._SPECIALS

    # ------------------------------------------------------------------
    # Vocabulary persistence
    # ------------------------------------------------------------------

    def save_vocab(self, path: str | Path) -> None:
        """Save the phoneme inventory to a JSON file.

        Parameters
        ----------
        path : str | Path
            Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {"phonemes": self._inventory},
                fh,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Saved phoneme vocabulary (%d) to %s", len(self._inventory), path)

    @classmethod
    def load_vocab(cls, path: str | Path) -> JapanesePhonemeSet:
        """Load a phoneme inventory from a JSON file.

        Parameters
        ----------
        path : str | Path
            JSON file previously created by :meth:`save_vocab`.

        Returns
        -------
        JapanesePhonemeSet
            New instance with the loaded inventory.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Vocab file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        inventory = data["phonemes"]
        logger.info(
            "Loaded phoneme vocabulary (%d) from %s", len(inventory), path
        )
        return cls(inventory=inventory)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"JapanesePhonemeSet(num_phonemes={self.num_phonemes})"
        )

    def __len__(self) -> int:
        return self.num_phonemes

    def __contains__(self, phoneme: str) -> bool:
        return phoneme in self._phoneme_to_id
