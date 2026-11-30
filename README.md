# Japanese Mispronunciation Detection (MDD) System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: ruff](https://img.shields.io/badge/linting-ruff-261230.svg)](https://github.com/astral-sh/ruff)

An end-to-end deep learning system for **Japanese Mispronunciation Detection and Diagnosis (MDD)** built on PyTorch Lightning, HuggingFace Transformers (`facebook/wav2vec2-xls-r-300m`), and Hydra. The model combines Connectionist Temporal Classification (CTC) phoneme recognition over a 47-token Japanese IPA inventory with **Goodness of Pronunciation (GOP)** scoring to pinpoint mispronounced phonemes and classify error types (`substitution`, `deletion`, `insertion`).

The system accepts raw 16 kHz mono WAV speech alongside an optional canonical phoneme sequence, computes frame-level acoustic posteriors, derives duration-normalized margin GOP scores (`GOP(p) = log P(p|o) - max_{q != p} log P(q|o)`), and outputs calibrated 0–100 phoneme and utterance-level assessment reports in JSON.

---

## Architecture

```mermaid
flowchart LR
    A["16 kHz Mono Audio (.wav)"] --> B["AudioPreprocessor & AudioAugmentor"]
    B --> C["SpeechEncoder (Wav2Vec2 XLS-R 300M)"]
    C --> D["CTCPhonemeHead (Linear -> 47 IPA logits)"]
    D --> E["CTC Greedy / Beam Decoder"]
    D --> F["GOPScoringHead (Margin Log-Posterior)"]
    G["Canonical Phoneme Sequence"] --> F
    E --> H["PronunciationScorer"]
    F --> H
    H --> I["JSON Assessment Report (0-100 Scores & Errors)"]
```

```text
Raw Waveform (B, T_samples)
   │
   ▼
SpeechEncoder (CNN Feature Extractor + 24-layer Transformer, hidden_dim=1024)
   │
   ▼
CTCPhonemeHead (Dropout + Linear -> (B, T_frames, 47))
   ├──► CTC Loss / Greedy & Beam Decoding ──► Predicted IPA Sequence
   └──► GOPScoringHead + Canonical IDs     ──► Per-Phoneme GOP & MDD Labels
```

---

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
```

Or install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Scan raw WAV files, validate audio headers/durations, generate 80/10/10 train/val/test JSONL manifests, and save `phoneme_vocab.json`:

```bash
python scripts/prepare_data.py --data_dir data/raw --output_dir data/processed
```

Optional flags: `--metadata_file metadata.csv`, `--speaker_independent`, `--val_ratio 0.1`, `--test_ratio 0.1`, `--seed 42`.

### 3. Train

```bash
python scripts/train.py
```

Override any Hydra parameter on the command line:

```bash
python scripts/train.py model=wav2vec2_mdd training.max_epochs=30 data.data_dir=data/processed
```

### 4. Evaluate

```bash
python scripts/evaluate.py inference.checkpoint_path=outputs/checkpoints/best.ckpt
```

(Also supports `+model.checkpoint_path=outputs/checkpoints/best.ckpt`.)

### 5. Inference

Single file with canonical phoneme reference:

```bash
python scripts/inference.py \
  inference.checkpoint_path=outputs/checkpoints/best.ckpt \
  +inference.audio_path=sample.wav \
  +inference.canonical_phonemes="k o N n i tɕ i w a" \
  +inference.canonical_text="こんにちは"
```

Directory batch inference (automatically reads matching `.phn`/`.lab`/`.txt` sidecars when present):

```bash
python scripts/inference.py \
  inference.checkpoint_path=outputs/checkpoints/best.ckpt \
  +inference.audio_path=data/test_audio/
```

---

## Project Structure

```text
.
├── configs/
│   ├── config.yaml                 # Top-level Hydra config composition
│   ├── data/
│   │   └── japanese_mdd.yaml       # Manifest paths, 16 kHz preprocessing, augmentations
│   ├── inference/
│   │   └── default.yaml            # Device, decoding beam size, GOP threshold, output format
│   ├── model/
│   │   ├── wav2vec2_ctc.yaml       # Base XLS-R 300M CTC config (47 phonemes, blank_id=1)
│   │   └── wav2vec2_mdd.yaml       # MDD config inheriting wav2vec2_ctc + GOP settings
│   └── training/
│       └── default.yaml            # Optimizer, warmup scheduler, AMP, checkpointing, logging
├── scripts/
│   ├── prepare_data.py             # WAV validation, 80/10/10 split, manifest & stats export
│   ├── train.py                    # Hydra + PyTorch Lightning training entry point
│   ├── evaluate.py                 # Test-set evaluation (PER, FAR, FRR, DER, ROC-AUC)
│   └── inference.py                # Single-file or directory inference + JSON scoring report
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentation.py         # SpecAugment, speed perturb, noise, volume, time shift
│   │   ├── collator.py             # Dynamic padding (labels=-100, mdd_labels=-1, lengths)
│   │   ├── dataset.py              # JSONL manifest Dataset with duration filtering
│   │   └── preprocessor.py         # Resampling, normalization, HuggingFace feature extraction
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── predictor.py            # MDDPredictor end-to-end inference pipeline
│   │   └── scorer.py               # PronunciationScorer (0-100 scoring, error types, JSON)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py              # SpeechEncoder wrapping Wav2Vec2Model
│   │   ├── heads.py                # CTCPhonemeHead and GOPScoringHead
│   │   └── mdd_model.py            # MDDLightningModule (train/val/test, decode, optimizers)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── callbacks.py            # GradualUnfreezing, MetricLogger, ExamplePrediction
│   │   ├── metrics.py              # MDDMetrics (PER, FAR, FRR, DER, ROC-AUC)
│   │   └── trainer.py              # PyTorch Lightning Trainer factory
│   └── utils/
│       ├── __init__.py
│       ├── audio.py                # Static torchaudio load/save/trim/SNR utilities
│       ├── japanese_phonemes.py    # 47-phoneme Japanese IPA inventory (encode/decode/vocab)
│       └── logger.py               # Colored console + file structured logger
├── tests/
│   ├── conftest.py                 # Shared WAV, manifest, config, and processor fixtures
│   ├── test_dataset.py             # Dataset, collator, and augmentation tests
│   ├── test_inference.py           # Scorer and MDDPredictor short-audio tests
│   ├── test_model.py               # Encoder, CTC/GOP heads, Lightning module tests
│   └── test_phonemes_and_metrics.py# Pure-Python phoneme, metrics, scorer, and YAML tests
├── Dockerfile                      # Multi-stage Docker build (python:3.11-slim)
├── Makefile                        # Dev/train/eval/test/lint/docker shortcuts
├── pyproject.toml                  # Dependencies, black, ruff, mypy, pytest configuration
├── requirements.txt                # Pip requirements
└── .env.example                    # Environment variable template (W&B, HF, CUDA)
```

---

## Configuration

All training, evaluation, and inference parameters are managed with **Hydra** under `configs/`. The root config (`configs/config.yaml`) composes four groups:

| Group | Default File | Responsibility |
|-------|--------------|----------------|
| `model` | `configs/model/wav2vec2_ctc.yaml` | Backbone (`facebook/wav2vec2-xls-r-300m`), `num_phonemes: 47`, `blank_id: 1`, freezing, dropouts |
| `data` | `configs/data/japanese_mdd.yaml` | `data_dir`, train/val/test manifest paths, 16 kHz rate, duration filters, SpecAugment/noise/speed |
| `training` | `configs/training/default.yaml` | Epochs (`50`), batch size (`8` × `4` grad accum = `32`), AdamW (`3e-5`), linear warmup (`500`), FP16, W&B/TB |
| `inference` | `configs/inference/default.yaml` | `checkpoint_path`, `device: auto`, `beam_size: 1`, `gop_threshold: -5.0`, `output_format: json` |

### CLI Override Examples

```bash
# Switch to MDD model preset and adjust GOP threshold
python scripts/train.py model=wav2vec2_mdd model.mdd_threshold=-4.5

# Disable W&B logging and run 5 epochs on CPU/single GPU
python scripts/train.py training.max_epochs=5 training.logging.wandb.enabled=false

# Override learning rate and batch size
python scripts/train.py training.optimizer.learning_rate=5e-5 training.batch_size=4
```

---

## Data Format

Manifest files (`train.json`, `val.json`, `test.json`) use **JSON Lines** (`.jsonl` style, one JSON object per line):

```json
{"audio_path": "/abs/or/rel/path/utt_001.wav", "text": "こんにちは", "phonemes": "k o N n i tɕ i w a", "duration_s": 1.84, "speaker_id": "spk_01", "mdd_labels": "1 1 1 1 1 0 1 1 1"}
```

| Field | Required | Description |
|-------|----------|-------------|
| `audio_path` | Yes | Path to WAV file (automatically resampled to 16 kHz and downmixed to mono if needed). |
| `text` | Optional | Canonical Japanese text (kanji/kana). |
| `phonemes` | Yes (for training/eval) | Space-separated IPA symbols from `JapanesePhonemeSet`. |
| `duration_s` | Optional | Clip duration in seconds (used to filter samples outside `[min_duration_s, max_duration_s]`). |
| `speaker_id` | Optional | Speaker identifier (used for `--speaker_independent` splits in `prepare_data.py`). |
| `mdd_labels` | Optional | Space-separated per-phoneme binary ground-truth labels (`1` = correct, `0` = mispronounced; missing annotations default to `-1`). |

---

## Model Architecture

1. **`SpeechEncoder`** (`src/models/encoder.py`): Wraps `facebook/wav2vec2-xls-r-300m` (`hidden_size = 1024`). Supports freezing the CNN feature extractor permanently while unfreezing transformer layers after `freeze_base_model_steps` (gradual unfreezing), plus gradient checkpointing.
2. **`CTCPhonemeHead`** (`src/models/heads.py`): Applies dropout and a linear projection `(B, T_frames, 1024) -> (B, T_frames, 47)` trained with `torch.nn.CTCLoss(blank=1, zero_infinity=True)`.
3. **`GOPScoringHead`** (`src/models/heads.py`): Computes duration-normalized margin GOP scores over uniformly aligned phoneme segments:

   $$\text{GOP}(p) = \frac{1}{t_2 - t_1 + 1} \sum_{t=t_1}^{t_2} \left[ \log P(p \mid o_t) - \max_{q \neq p} \log P(q \mid o_t) \right]$$

   Phonemes with $\text{GOP}(p) < \tau$ (default $\tau = -5.0$) are flagged as mispronounced, and `PronunciationScorer` classifies errors into `substitution`, `deletion`, or `insertion` via Levenshtein sequence alignment.

---

## Metrics

`MDDMetrics` (`src/training/metrics.py`) reports standard ASR and MDD evaluation metrics:

| Metric | Definition | Ideal |
|--------|------------|-------|
| **PER** (Phoneme Error Rate) | $(S + D + I) / N_{\text{ref}}$ via Levenshtein edit distance | `0.0` (lower is better) |
| **FAR** (False Acceptance Rate) | $\text{FA} / (\text{FA} + \text{TR})$ — mispronounced phones wrongly accepted as correct | `0.0` (lower is better) |
| **FRR** (False Rejection Rate) | $\text{FR} / (\text{FR} + \text{TA})$ — correct phones wrongly rejected as mispronounced | `0.0` (lower is better) |
| **DER** (Diagnostic Error Rate) | Fraction of phonemes whose diagnosed error type (`correct`/`substitution`/`deletion`/`insertion`) mismatches ground truth | `0.0` (lower is better) |
| **ROC-AUC** (`pronunciation_auc`) | Area under the ROC curve measuring how well raw GOP scores separate correct (`1`) from mispronounced (`0`) phonemes | `1.0` (higher is better) |

---

## Japanese Phoneme Set (47 Tokens)

Defined in [`JapanesePhonemeSet`](src/utils/japanese_phonemes.py) (`num_phonemes = 47`, indices `0..46`):

| ID | IPA | Category | Romaji / Role | Example Japanese Word |
|----|-----|----------|---------------|-----------------------|
| 0 | `<pad>` | Special | Padding token | — |
| 1 | `<blank>` | Special | CTC blank token | — |
| 2 | `<unk>` | Special | Unknown phoneme | — |
| 3–7 | `a`, `i`, `ɯ`, `e`, `o` | Short vowels | `a`, `i`, `u`, `e`, `o` | あ (`a`), い (`i`), う (`ɯ`), え (`e`), お (`o`) |
| 8–12 | `aː`, `iː`, `ɯː`, `eː`, `oː` | Long vowels | `aa`, `ii`, `uu`, `ee`, `oo` | おかあさん (`okaːsaN`), とうきょう (`toːkʲoː`) |
| 13–17 | `k`, `kʲ`, `t`, `p`, `pʲ` | Voiceless stops | `k`, `ky`, `t`, `p`, `py` | かさ (`kasa`), きゃく (`kʲakɯ`), たけ (`take`) |
| 18–22 | `g`, `gʲ`, `d`, `b`, `bʲ` | Voiced stops | `g`, `gy`, `d`, `b`, `by` | がっこう (`gaQkoː`), だいがく (`daigakɯ`) |
| 23–25 | `tɕ`, `dʑ`, `ts` | Affricates | `ch`, `j`, `ts` | ちず (`tɕizɯ`), じかん (`dʑikaN`), つき (`tsɯkʲi`) |
| 26–33 | `s`, `ɕ`, `z`, `ʑ`, `ɸ`, `h`, `hʲ`, `ç` | Fricatives | `s`, `sh`, `z`, `j/z`, `f`, `h`, `hy`, `h(i)` | さくら (`sakɯɾa`), しお (`ɕio`), ふじ (`ɸɯdʑi`), ひと (`çito`) |
| 34–39 | `m`, `mʲ`, `n`, `nʲ`, `ɲ`, `ŋ` | Nasals | `m`, `my`, `n`, `ny`, `n(i)`, `ng` | みず (`mʲizɯ`), なつ (`natsɯ`), にほん (`ɲihoN`) |
| 40 | `N` | Moraic nasal | `n / m / ng` (ん) | ほん (`hoN`), こんにちは (`koNnitɕiwa`) |
| 41–42 | `ɾ`, `ɾʲ` | Liquids | `r`, `ry` | そら (`soɾa`), りょこう (`ɾʲokoː`) |
| 43–44 | `j`, `w` | Glides | `y`, `w` | やま (`jama`), わたし (`wataɕi`) |
| 45 | `Q` | Geminate | Moraic obstruent (っ) | きって (`kʲiQte`), がっこう (`gaQkoː`) |
| 46 | `pau` | Pause | Silence / inter-word pause | — |

---

## Testing & Code Quality

Run unit tests (pure-Python phoneme/metric/scorer/config tests run without PyTorch; dataset/model/predictor tests execute automatically when `torch` and `torchaudio` are installed):

```bash
make test
# or directly:
python -m pytest tests/ -v
```

Run formatting, linting, and static type checking:

```bash
make check
```

---

## Docker

Build the multi-stage container image:

```bash
docker build -t japanese-mdd:latest .
```

Run training or inference with GPU access and mounted `data/` and `outputs/` volumes:

```bash
# Training
docker run --gpus all --env-file .env \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  japanese-mdd:latest scripts/train.py

# Inference
docker run --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  japanese-mdd:latest scripts/inference.py \
  inference.checkpoint_path=outputs/checkpoints/best.ckpt \
  +inference.audio_path=data/sample.wav \
  +inference.canonical_phonemes="k o N n i tɕ i w a"
```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@misc{japanese_mdd_2026,
  title  = {Japanese Mispronunciation Detection and Diagnosis with Wav2Vec2 and GOP Scoring},
  author = {Japanese MDD Contributors},
  year   = {2026},
  note   = {GitHub repository}
}
```

---

## License

This project is licensed under the **MIT License**.
