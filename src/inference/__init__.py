"""
Inference package for Japanese Mispronunciation Detection (MDD).

Provides end-to-end inference and pronunciation scoring:
- MDDPredictor: loads a trained checkpoint and runs phoneme-level inference
- PronunciationScorer: converts raw GOP scores into human-readable assessments
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.inference.scorer import PronunciationScorer

if TYPE_CHECKING:
    from src.inference.predictor import MDDPredictor

__all__ = [
    "MDDPredictor",
    "PronunciationScorer",
]


def __getattr__(name: str) -> Any:
    """Lazily import PyTorch-dependent predictor on first access."""
    if name == "MDDPredictor":
        from src.inference.predictor import MDDPredictor

        return MDDPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
