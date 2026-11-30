"""
Models package for Japanese Mispronunciation Detection (MDD).

Exports the core model components:
- MDDLightningModule: PyTorch Lightning module orchestrating training/eval
- SpeechEncoder: Wav2Vec2-based speech feature extractor
- CTCPhonemeHead: CTC-based phoneme classification head
- GOPScoringHead: Goodness of Pronunciation scoring head
"""

from src.models.encoder import SpeechEncoder
from src.models.heads import CTCPhonemeHead, GOPScoringHead
from src.models.mdd_model import MDDLightningModule

__all__ = [
    "MDDLightningModule",
    "SpeechEncoder",
    "CTCPhonemeHead",
    "GOPScoringHead",
]
