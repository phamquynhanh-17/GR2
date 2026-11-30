"""
Japanese Mispronunciation Detection and Diagnosis (MDD)
=======================================================

A deep learning system for detecting and diagnosing mispronunciations in
Japanese speech using Wav2Vec2-based models with CTC alignment and
Goodness of Pronunciation (GOP) scoring.

Modules:
    models      - Neural network architectures (Wav2Vec2-CTC, MDD head)
    data        - Dataset loading, preprocessing, and augmentation
    training    - Training loops, callbacks, and optimization
    inference   - Inference pipeline, GOP computation, and evaluation
    utils       - Shared utilities, phoneme handling, and metrics
"""

__version__ = "0.1.0"
__author__ = "Japanese MDD Team"
