# Báo Cáo Dự Án: Japanese Mispronunciation Detection (MDD)

**Cập nhật:** 2026-11-30  
**Workspace:** `c:\Users\Admin\OneDrive - Hanoi University of Science and Technology\2026.1\GR2\PRJ`

---

## 1. Tổng Quan Dự Án, Kiến Trúc Mô Hình & Thuật Toán

### 1.1. Bài toán & Mục tiêu
- **Đề tài:** Phát hiện và chẩn đoán lỗi phát âm tiếng Nhật (**Japanese Mispronunciation Detection & Diagnosis – MDD**) ở mức âm vị (*phoneme-level*).
- **Đầu vào:** Tín hiệu giọng nói WAV (chuẩn hóa về `16kHz`, đơn kênh `mono`) kết hợp với chuỗi âm vị chuẩn (*canonical phonemes*) của câu mẫu.
- **Đầu ra:** Chuỗi âm vị mô hình nghe được, tỷ lệ lỗi âm vị (**PER**), điểm chất lượng phát âm (**GOP**) cho từng âm vị, nhãn đánh giá `correct` / `incorrect` và loại lỗi (`substitution`, `deletion`, `insertion`).

### 1.2. Kiến trúc hệ thống
Mô hình được xây dựng trên khung **PyTorch Lightning + Hydra** (`src/models/mdd_model.py`, `src/models/encoder.py`, `src/models/heads.py`) gồm 3 thành phần chính:

| Thành phần | Lớp cài đặt | Vai trò | Quy mô / Cấu hình |
| :--- | :--- | :--- | :--- |
| **Speech Encoder** | `SpeechEncoder` | Trích xuất vector đặc trưng âm học theo từng frame (~20ms) | `facebook/wav2vec2-xls-r-300m` (**315M** tham số, vector `1024` chiều), hỗ trợ `gradient_checkpointing` (`use_reentrant=False`) |
| **CTC Phoneme Head** | `CTCPhonemeHead` | Ánh xạ từng frame sang phân phối xác suất 47 âm vị | Dropout (`0.1`) + Linear `1024 → 47` (**48.2K** tham số) |
| **GOP Scoring Head** | `GOPScoringHead` | Căn chỉnh **CTC Viterbi Forced Alignment**, tính điểm GOP & phân loại đúng/sai | Bật `gop_enabled: true`; mặc định `-5.0`, **khuyến nghị `-2.7`** sau hiệu chỉnh |

### 1.3. Bộ âm vị chuẩn & Dữ liệu huấn luyện
- **Bộ âm vị chuẩn (`src/utils/japanese_phonemes.py`):** **47 token IPA** gồm:
  - Token đặc biệt CTC: `<pad>` (`0`), `<blank>` (`1`), `<unk>` (`2`)
  - `10` nguyên âm ngắn/dài (`a, i, ɯ, e, o, aː, iː, ɯː, eː, oː`)
  - Phụ âm chuẩn và phụ âm vòm hóa (`ʲ`)
  - Dấu âm học đặc trưng tiếng Nhật: âm mũi cuối âm tiết `N`, âm tắc đôi `Q` (*sokuon* `っ`), khoảng nghỉ `pau`.
- **Dữ liệu JVS đã chuẩn hóa (`data/japanese_mdd/`, notebook `notebooks/02_dataset_splitting_analysis.ipynb`):** Tổng cộng **12.617** mẫu hợp lệ (**~25,13 giờ**) thuộc **98 speakers** (độ dài `0.5s – 15.0s`), chia độc lập theo người nói (`speaker_independent=True`, `seed=42`):
  - `data/japanese_mdd/manifests/train.json`: **10.049** mẫu (**78 speakers**, ~`19,94 giờ`)
  - `data/japanese_mdd/manifests/val.json`: **1.287** mẫu (**10 speakers**, ~`2,50 giờ`)
  - `data/japanese_mdd/manifests/test.json`: **1.281** mẫu (**10 speakers**, ~`2,69 giờ`)

### 1.4. Các thuật toán cốt lõi
1. **Biểu diễn giọng nói Self-Supervised (Wav2Vec2 Transformer):**
   - Dùng 7 tầng 1D-CNN trích xuất đặc trưng thô từ sóng âm, sau đó đi qua 24 tầng Transformer (*Multi-Head Self-Attention*) để nắm bắt ngữ cảnh âm vị toàn câu.
2. **Huấn luyện căn chỉnh không nhãn frame bằng CTC Loss:**
   - Tối ưu `torch.nn.CTCLoss` (thuật toán quy hoạch động *Forward-Backward*) với token `<blank>` (`id=1`) để học trực tiếp từ cặp `(audio, chuỗi âm vị)` mà không cần gán nhãn ranh giới frame khi train.
3. **Chiến lược tối ưu hóa 2 pha (`AdamW` + Discriminative LR + Gradual Unfreezing):**
   - Dùng optimizer **AdamW** tách riêng trọng số không phạt `weight_decay` (`bias`, `LayerNorm`), tốc độ học phân biệt (`ctc_head = 3.0e-4`, `encoder = 3.0e-5`), kèm lịch **Linear Warmup (`150` bước) + giảm dần tuyến tính**, batch hiệu dụng `32` (`batch_size=2 × accumulate_grad_batches=16`).
   - Đóng băng vĩnh viễn 7 tầng CNN (`freeze_feature_encoder: true`); khóa 24 tầng Transformer trong `300` bước đầu (`Epoch 0`) để `CTCPhonemeHead` ổn định trước khi mở khóa fine-tune toàn mạng ở `Epoch 1–2`.
4. **Giải mã CTC & Đo tỷ lệ lỗi âm vị (PER):**
   - Giải mã bằng **Greedy Decode** (`beam_size = 1`: `argmax` + gộp ký tự lặp liên tiếp + xóa `<blank>`) hoặc **Prefix Beam Search** (`beam_size > 1`).
   - Đánh giá bằng **PER (Phoneme Error Rate)** qua khoảng cách chỉnh sửa **Levenshtein**: $\text{PER} = (S + D + I) / N$.
5. **Chấm điểm phát âm GOP với CTC Viterbi Forced Alignment (`src/models/heads.py`):**
   - Ép `logits` sang `float32`, làm sạch `nan`/`inf` bằng `torch.nan_to_num` để triệt tiêu hoàn toàn `NaN` số học (kể cả trên audio siêu ngắn).
   - Dùng **CTC Viterbi Forced Alignment** (`_ctc_viterbi_align`) trên chuỗi trạng thái xen kẽ `<blank>` để khớp từng âm vị chuẩn $p$ vào đúng đoạn frame phát âm thực tế $t_1 \dots t_2$ (bỏ qua khoảng im lặng/`<blank>`), sau đó tính:
     $$\text{GOP}(p) = \frac{1}{t_2 - t_1 + 1} \sum_{t=t_1}^{t_2} \left[ \log P(p \mid o_t) - \max_{q \neq p} \log P(q \mid o_t) \right]$$
   - Nếu $\text{GOP}(p) < \text{gop\_threshold}$ (`-2.7` sau hiệu chỉnh), âm vị được gắn nhãn **`incorrect`**.

### 1.5. Phần cứng & Môi trường thực thi (`.venv`)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8 GB VRAM`, CUDA, `bf16-mixed`)
- **Thư viện đã cài đặt & kiểm chứng:** `torch 2.6.0+cu124`, `torchaudio 2.6.0+cu124`, `transformers 4.57.6`, `pytorch-lightning 2.6.6`, `hydra-core 1.3.8`, `datasets 5.0.1`, `omegaconf 2.3.1`.
- **Unit tests (`pytest tests/ -v`):** **`30/30 passed`** (0 failed, 0 skipped).

---

## 2. Kết Quả Thực Nghiệm & Đánh Giá

### 2.1. Kết quả huấn luyện (`Epoch 0 → Epoch 2`, `943` steps)
Quá trình huấn luyện 3 epochs trên **10.049** mẫu `train` đã hội tụ mượt mà với checkpoint tốt nhất lưu tại `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`:

| Mốc huấn luyện | `val_loss` | `val_per` | Độ chính xác (`1 - PER`) | `val_macro_phoneme_f1` |
| :--- | :---: | :---: | :---: | :---: |
| Cuối Epoch 0 (`step 314`, trước khi mở khóa Transformer) | `2.9694` | `95.80%` | `4.20%` | `1.60%` |
| Giữa Epoch 1 (`step 471`) | `0.4183` | `9.08%` | `90.92%` | `71.57%` |
| Cuối Epoch 1 (`step 628`) | `0.1937` | `2.83%` | `97.17%` | `91.66%` |
| Giữa Epoch 2 (`step 786`) | `0.1565` | `2.36%` | `97.64%` | `95.14%` |
| **Cuối Epoch 2 (`step 943` — Chốt)** | **`0.1458`** | **`2.20%`** | **`97.80%`** | **`96.25%`** |

### 2.2. Đánh giá nhận diện âm vị trên tập Test JVS (`notebooks/03_test_evaluation_summary.ipynb`)
Chạy `scripts/evaluate.py` trên toàn bộ **1.281 câu** (**87.039 âm vị**, **10 speaker hoàn toàn mới** trong `data/japanese_mdd/manifests/test.json`, báo cáo lưu tại `outputs/evaluation_results.json`):
- **Test PER:** **`2.09%`** (`0.0209`) → **Độ chính xác nhận diện âm vị `97.91%`**.
- **Số câu đúng tuyệt đối 100% (`PER = 0%`):** **`583 / 1.281` câu (`45.51%`)**.
- **Tổng số lỗi S/D/I:** `1.815` lỗi (`Substitution = 924`, `Deletion = 570`, `Insertion = 321`).
- **Tình trạng GOP sau nâng cấp CTC Viterbi:** **`0 / 1.281` câu có `GOP NaN`** (`0` trên `87.039` âm vị); **`Mean GOP` toàn tập tăng từ `-8.62` (chia đều cũ) lên `+4.26`**.

### 2.3. Hiệu chỉnh ngưỡng & Đánh giá MDD trên Synthetic L2 Benchmark (`notebooks/04_mdd_evaluation_and_threshold.ipynb`)
Vì bộ JVS gốc là giọng bản xứ chưa có nhãn lỗi `mdd_labels`, `scripts/build_synthetic_mdd.py` tạo 2 tập kiểm chuẩn độc lập với ~13.3% lỗi mô phỏng người học L2 (`substitution` + `deletion`): dùng `val_mdd_synth.json` (**1.287 câu / 89.737 âm vị**) để quét tìm ngưỡng tối ưu (không rò rỉ dữ liệu), và khóa ngưỡng để đánh giá cuối trên `test_mdd_synth.json` (**1.281 câu / 89.078 âm vị**, lưu tại `outputs/mdd_evaluation_results.json`).

**So sánh hiệu năng theo ngưỡng trên tập Test:**

| Cấu hình ngưỡng | FAR (%) | FRR (%) | MDD Acc (%) | Precision (%) | Recall (%) | MDD F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mặc định (`-5.0`) | `13.03` | `0.78` | `97.59` | `94.48` | `86.97` | `90.57` |
| **Tối ưu F1 trên Val (`-2.7`)** | **`1.86`** | **`1.24`** | **`98.68`** | **`92.40`** | **`98.14`** | **`95.19`** |
| Cân bằng EER trên Val (`-2.1`) | `1.42` | `1.36` | `98.63` | `91.72` | `98.58` | `95.03` |

- **Chỉ số bổ sung tại ngưỡng `-2.7`:** **`Pronunciation ROC-AUC = 0.9938`** (`99.38%`), **`DER = 1.32%`**, **`Diagnostic Accuracy = 98.68%`**.
- **Tỷ lệ nhận diện đúng theo từng loại nhãn tại `-2.7`:**
  - `correct`: `76.287 / 77.242` (**`98.76%`**)
  - `substitution`: `9.613 / 9.797` (**`98.12%`**)
  - `deletion`: `2.003 / 2.039` (**`98.23%`**)

### 2.4. Kiểm thử suy luận (`scripts/inference.py`)
- **Kiểm thử 3 kịch bản trên file mẫu `TRAVEL1000_0082.wav` (`jvs065`, 24 âm vị):**
  1. **Đọc đúng chuẩn (`outputs/predictions/demo_correct.json`):** `24/24` (`100.0%`), `Overall score = 98.93 / 100`, `Fluency = 99.67 / 100`, tất cả 24 âm vị đều có `GOP` từ `+2.093` đến `+6.106`.
  2. **Lỗi thay thế 3 âm vị (`#4 ɕ→s`, `#10 t→d`, `#23 k→g`, `outputs/predictions/demo_error_sub.json`):** Bắt trúng **`3/3`** lỗi `substitution` (`GOP = -5.005, -6.448, -5.041`), `0` báo nhầm, `Overall = 92.06 / 100`.
  3. **Lỗi bỏ sót 3 âm vị (`#17 Q`, `#26 p`, `#27 o`, `outputs/predictions/demo_error_del.json`):** Bắt trúng **`3/3`** lỗi `deletion` (`GOP = -8.008, -10.535, -8.986`), `0` báo nhầm, `Overall = 89.05 / 100`.
- **Smoke test trên dữ liệu người học L2 thật NINJAL (`ninjal_learner_audio_smoke_test/`):**
  - Đã chạy nhận diện chuỗi âm vị cho 4 file (`a010.wav`, `b003.wav`, `x007.wav`, `y006.wav`), lưu tại `outputs/predictions/ninjal_smoke_inference.json`. Do chưa truyền `canonical_phonemes` từ 4 file PDF đi kèm (`*.wma.pdf`), hiện phần `gop_scores` đang rỗng (`[]`) và sẵn sàng chấm GOP ngay khi bổ sung transcript chuẩn.

---

## 3. Hướng Dẫn Chạy & Hướng Mở Rộng Tiếp Theo

### 3.1. Kích hoạt môi trường & biến môi trường cache
```powershell
.\.venv\Scripts\Activate.ps1
$env:HF_HOME = ".cache/huggingface"
$env:HF_HUB_OFFLINE = "1"
```

### 3.2. Huấn luyện tiếp hoặc chạy lại (`scripts/train.py`)
```powershell
python scripts/train.py `
  training.max_epochs=5 `
  training.batch_size=2 `
  training.accumulate_grad_batches=16 `
  training.optimizer.learning_rate=3.0e-4 `
  training.scheduler.warmup_steps=150 `
  model.freeze_base_model_steps=300 `
  model.gradient_checkpointing=true `
  training.precision.dtype=bf16-mixed `
  training.logging.wandb.enabled=false `
  training.checkpoint.save_top_k=1 `
  training.checkpoint.save_last=false `
  data.num_workers=0
```
*(Theo dõi log training bằng `.\.venv\Scripts\tensorboard.exe --logdir outputs/tb_logs`).*

### 3.3. Đánh giá trên tập Test (`scripts/evaluate.py`)
```powershell
python scripts/evaluate.py `
  "inference.checkpoint_path='outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt'" `
  "data.manifest.test='data/japanese_mdd/manifests/test_mdd_synth.json'" `
  inference.gop_threshold=-2.7 `
  inference.batch_size=4 `
  data.num_workers=0
```

### 3.4. Chạy suy luận trên 1 file âm thanh hoặc thư mục (`scripts/inference.py`)
```powershell
python scripts/inference.py `
  "inference.checkpoint_path='outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt'" `
  "+inference.audio_path='data/raw/jvs_ver1/jvs065/nonpara30/wav24kHz16bit/TRAVEL1000_0082.wav'" `
  "+inference.canonical_phonemes='e n o ɕ a ɕ i N o t o Q t e m o i i d e s ɯ k a'" `
  inference.gop_threshold=-2.7
```

### 3.5. Việc tiếp theo cần hoàn thiện cho đồ án
1. **Chấm điểm & đánh giá trên dữ liệu L2 thật (`ninjal_learner_audio_smoke_test/`):** Trích xuất văn bản/âm vị chuẩn từ 4 file PDF (`a010.wma.pdf`, `b003.wma.pdf`, `x007.wma.pdf`, `y006.wma.pdf`) để chạy `inference.py` & `evaluate.py` có `canonical_phonemes` + `mdd_labels` thật trên giọng người học nước ngoài.
2. **Đồng bộ cấu hình ngưỡng mặc định:** Cân nhắc đổi `gop_threshold` mặc định trong `configs/model/wav2vec2_ctc.yaml` và `configs/inference/default.yaml` từ `-5.0` sang `-2.7` sau khi xác thực thêm trên L2 thật, và xóa file trung gian `outputs/checkpoints/resume_step393.ckpt` (`3.5 GB`) khi cần tiết kiệm ổ cứng.
