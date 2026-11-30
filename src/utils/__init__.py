"""
Utility modules for Japanese Mispronunciation Detection (MDD).

Provides audio I/O helpers, the Japanese phoneme inventory with
encode/decode functionality, and structured logging setup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.utils.japanese_phonemes import JapanesePhonemeSet
from src.utils.logger import setup_logger

if TYPE_CHECKING:
    from src.utils.audio import AudioUtils

__all__ = [
    "AudioUtils",
    "JapanesePhonemeSet",
    "setup_logger",
]


def __getattr__(name: str) -> Any:
    """Lazily import torch-dependent audio utilities on first access."""
    if name == "AudioUtils":
        from src.utils.audio import AudioUtils

        return AudioUtils
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
