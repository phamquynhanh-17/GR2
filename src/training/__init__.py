"""
Training package for Japanese Mispronunciation Detection (MDD).

Exports:
- ``create_trainer``: PyTorch Lightning Trainer factory configured via Hydra.
- ``MDDMetrics``: Evaluation metric suite (PER, FAR, FRR, DER, AUC-ROC).
- ``GradualUnfreezingCallback`` / ``MetricLoggerCallback`` /
  ``ExamplePredictionCallback`` / ``MDDCallbacks``: Custom Lightning callbacks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.training.metrics import MDDMetrics

if TYPE_CHECKING:
    from src.training.callbacks import (
        ExamplePredictionCallback,
        GradualUnfreezingCallback,
        MDDCallbacks,
        MetricLoggerCallback,
    )
    from src.training.trainer import create_trainer

__all__ = [
    "create_trainer",
    "MDDMetrics",
    "MDDCallbacks",
    "GradualUnfreezingCallback",
    "MetricLoggerCallback",
    "ExamplePredictionCallback",
]


def __getattr__(name: str) -> Any:
    """Lazily import PyTorch-dependent trainer and callback symbols."""
    if name == "create_trainer":
        from src.training.trainer import create_trainer

        return create_trainer
    if name in {
        "MDDCallbacks",
        "GradualUnfreezingCallback",
        "MetricLoggerCallback",
        "ExamplePredictionCallback",
    }:
        from src.training import callbacks

        return getattr(callbacks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
