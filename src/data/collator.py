"""
MDDDataCollator – dynamic-padding collator for MDD batches.

Pads variable-length tensors so that every sample in a batch has the same
sequence length.  Padding values follow CTC / MDD conventions:

* ``input_values``  → padded with **0.0**
* ``attention_mask`` → padded with **0** (ignored positions)
* ``labels``         → padded with **-100** (PyTorch CTC ignore index)
* ``mdd_labels``     → padded with **-1**  (custom ignore index)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

# Padding constants.
_PAD_INPUT: float = 0.0
_PAD_ATTENTION: int = 0
_PAD_LABEL: int = -100   # CTC loss ignore index
_PAD_MDD: int = -1       # MDD label ignore index


@dataclass
class MDDDataCollator:
    """Collate a list of sample dicts into a padded batch.

    This collator is designed to be passed directly to a
    ``torch.utils.data.DataLoader`` via the ``collate_fn`` argument.

    Parameters
    ----------
    pad_to_multiple_of : int | None
        If set, pad all sequences so that the padded length is a multiple
        of this value.  Useful for hardware-friendly tensor shapes (e.g. 8
        for Tensor Cores).
    """

    pad_to_multiple_of: int | None = None

    def __call__(
        self, features: list[dict[str, Any]]
    ) -> dict[str, torch.Tensor | list[list[str]]]:
        """Collate a list of sample dicts.

        Parameters
        ----------
        features : list[dict]
            Each dict must contain ``input_values`` and ``attention_mask``
            (1-D float / long tensors).  ``labels`` and ``mdd_labels``
            are optional 1-D long tensors.  ``canonical_phonemes`` is an
            optional list of phoneme strings.

        Returns
        -------
        dict
            Batch dict with padded tensors and, when present, a list of
            phoneme-string lists keyed as ``canonical_phonemes``.
        """
        batch_size = len(features)
        if batch_size == 0:
            raise ValueError("Cannot collate an empty batch.")

        # --- Determine maximum lengths ---
        max_input_len = max(f["input_values"].shape[0] for f in features)
        max_input_len = self._ceil(max_input_len)

        has_labels = any(
            f.get("labels") is not None for f in features
        )
        has_mdd = any(
            f.get("mdd_labels") is not None for f in features
        )

        max_label_len: int = 0
        if has_labels:
            max_label_len = max(
                f["labels"].shape[0] for f in features if f.get("labels") is not None
            )
            max_label_len = self._ceil(max_label_len)

        max_mdd_len: int = 0
        if has_mdd:
            max_mdd_len = max(
                f["mdd_labels"].shape[0]
                for f in features
                if f.get("mdd_labels") is not None
            )
            max_mdd_len = self._ceil(max_mdd_len)

        # --- Allocate padded tensors ---
        input_values = torch.full(
            (batch_size, max_input_len),
            _PAD_INPUT,
            dtype=features[0]["input_values"].dtype,
        )
        attention_mask = torch.full(
            (batch_size, max_input_len), _PAD_ATTENTION, dtype=torch.long
        )
        input_sample_lengths = torch.zeros(batch_size, dtype=torch.long)

        labels: torch.Tensor | None = None
        target_lengths: torch.Tensor | None = None
        if has_labels:
            labels = torch.full(
                (batch_size, max_label_len), _PAD_LABEL, dtype=torch.long
            )
            target_lengths = torch.zeros(batch_size, dtype=torch.long)

        mdd_labels: torch.Tensor | None = None
        if has_mdd:
            mdd_labels = torch.full(
                (batch_size, max_mdd_len), _PAD_MDD, dtype=torch.long
            )

        canonical_phonemes: list[list[str]] = []

        # --- Fill in real values ---
        for i, feat in enumerate(features):
            iv = feat["input_values"]
            am = feat.get("attention_mask")
            if am is None:
                am = torch.ones(iv.shape[0], dtype=torch.long)

            input_values[i, : iv.shape[0]] = iv
            attention_mask[i, : am.shape[0]] = am
            input_sample_lengths[i] = int(am.sum().item())

            if has_labels and labels is not None and target_lengths is not None:
                lab = feat.get("labels")
                if lab is not None:
                    labels[i, : lab.shape[0]] = lab
                    target_lengths[i] = int(lab.shape[0])

            if has_mdd and mdd_labels is not None:
                ml = feat.get("mdd_labels")
                if ml is not None:
                    mdd_labels[i, : ml.shape[0]] = ml

            canonical_phonemes.append(
                feat.get("canonical_phonemes", [])
            )

        # --- Assemble output ---
        batch: dict[str, Any] = {
            "input_values": input_values,
            "attention_mask": attention_mask,
            "input_sample_lengths": input_sample_lengths,
        }
        if labels is not None and target_lengths is not None:
            batch["labels"] = labels
            batch["target_lengths"] = target_lengths
        if mdd_labels is not None:
            batch["mdd_labels"] = mdd_labels
        batch["canonical_phonemes"] = canonical_phonemes

        return batch

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ceil(self, length: int) -> int:
        """Round *length* up to the nearest multiple of ``pad_to_multiple_of``."""
        if self.pad_to_multiple_of is None or self.pad_to_multiple_of <= 1:
            return length
        remainder = length % self.pad_to_multiple_of
        if remainder == 0:
            return length
        return length + (self.pad_to_multiple_of - remainder)
