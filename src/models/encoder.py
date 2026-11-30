"""
SpeechEncoder: wraps a HuggingFace Wav2Vec2Model for frame-level feature extraction.

This module loads a pretrained Wav2Vec2 model (e.g. facebook/wav2vec2-xls-r-300m),
optionally freezes the CNN feature extractor and/or the transformer layers, and
returns per-frame hidden states suitable for downstream CTC phoneme classification.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

logger = logging.getLogger(__name__)


class SpeechEncoder(nn.Module):
    """Wav2Vec2-based speech encoder.

    Wraps ``transformers.Wav2Vec2Model`` to produce frame-level hidden
    representations from raw 16 kHz waveforms.

    Args:
        model_name: HuggingFace model identifier or local path.
            Defaults to ``"facebook/wav2vec2-xls-r-300m"``.
        freeze_feature_encoder: If ``True``, freeze the CNN feature extractor
            so its weights are not updated during training.
        freeze_base_model: If ``True``, freeze **all** parameters of the
            pretrained model (both CNN and transformer).  Call
            :meth:`unfreeze_base_model` later to enable fine-tuning.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-xls-r-300m",
        freeze_feature_encoder: bool = True,
        freeze_base_model: bool = False,
    ) -> None:
        super().__init__()
        logger.info("Loading pretrained Wav2Vec2 encoder: %s", model_name)
        self.wav2vec2: Wav2Vec2Model = Wav2Vec2Model.from_pretrained(model_name)

        # Cache the hidden size so callers can query it without inspecting the
        # underlying model.
        self._output_dim: int = self.wav2vec2.config.hidden_size

        if freeze_feature_encoder:
            self.freeze_feature_encoder()

        if freeze_base_model:
            self._freeze_all()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract frame-level hidden states from raw waveforms.

        Args:
            input_values: Raw waveform tensor of shape ``(B, T_samples)``,
                sampled at 16 kHz.
            attention_mask: Optional mask of shape ``(B, T_samples)`` with
                ``1`` for real samples and ``0`` for padding.

        Returns:
            Hidden states of shape ``(B, T_frames, D)`` where ``D`` equals
            :meth:`get_output_dim`.
        """
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        # ``last_hidden_state`` has shape (B, T_frames, D).
        return outputs.last_hidden_state

    # ------------------------------------------------------------------
    # Freezing / unfreezing helpers
    # ------------------------------------------------------------------

    def freeze_feature_encoder(self) -> None:
        """Freeze the CNN feature extractor (leaves transformer trainable)."""
        logger.info("Freezing Wav2Vec2 CNN feature encoder.")
        self.wav2vec2.feature_extractor._freeze_parameters()

    def _freeze_all(self) -> None:
        """Freeze every parameter in the pretrained model."""
        logger.info("Freezing entire Wav2Vec2 base model.")
        for param in self.wav2vec2.parameters():
            param.requires_grad = False

    def unfreeze_base_model(self) -> None:
        """Unfreeze all transformer layers (CNN stays frozen if it was)."""
        logger.info("Unfreezing Wav2Vec2 transformer layers.")
        for name, param in self.wav2vec2.named_parameters():
            # Keep the CNN frozen – only unfreeze encoder (transformer) layers
            # and any remaining projection / positional embedding parameters.
            if not name.startswith("feature_extractor."):
                param.requires_grad = True

    # ------------------------------------------------------------------
    # Gradient checkpointing
    # ------------------------------------------------------------------

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing to trade compute for memory."""
        logger.info("Enabling gradient checkpointing for Wav2Vec2 encoder.")
        self.wav2vec2.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing."""
        self.wav2vec2.gradient_checkpointing_disable()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_output_dim(self) -> int:
        """Return the dimensionality of the hidden states (``D``).

        For ``wav2vec2-xls-r-300m`` this is 1024.
        """
        return self._output_dim

    def get_feat_extract_output_lengths(
        self,
        input_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute output frame lengths after the CNN feature extractor.

        Delegates to ``Wav2Vec2Model._get_feat_extract_output_lengths`` so
        variable-length padded batches receive accurate ``input_lengths`` for
        CTC loss and GOP alignment.

        Args:
            input_lengths: 1-D tensor of valid audio sample counts ``(B,)``.

        Returns:
            1-D tensor of valid output frame counts ``(B,)``.
        """
        return self.wav2vec2._get_feat_extract_output_lengths(input_lengths)

    def num_trainable_parameters(self) -> int:
        """Return the count of currently trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:  # pragma: no cover
        trainable = self.num_trainable_parameters()
        total = sum(p.numel() for p in self.parameters())
        return (
            f"{self.__class__.__name__}("
            f"output_dim={self._output_dim}, "
            f"trainable={trainable:,}/{total:,} params)"
        )
