# Báo cáo tiến độ dự án
## Japanese Mispronunciation Detection and Diagnosis (MDD)

- **Cập nhật:** 30/11/2026
- **Checkpoint được đánh giá:** `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`
- **Trạng thái chung:** Đã huấn luyện mô hình và thử inference. Đánh giá trên người học tiếng Nhật thật chưa hoàn tất vì chưa có nhãn lỗi phát âm độc lập theo từng âm vị.

---

## 1. Tóm tắt cho người đọc

Dự án xây dựng hệ thống nhận dạng âm vị tiếng Nhật và phát hiện âm vị được phát âm sai. Mô hình dùng Wav2Vec2 XLS-R làm bộ trích xuất đặc trưng, CTC để nhận dạng chuỗi âm vị và GOP để chấm điểm âm vị khi có chuỗi phát âm đích.

Mô hình đã được huấn luyện và lưu checkpoint tốt nhất tại đường dẫn ở trên. Trên tập test JVS gốc, kết quả nhận dạng âm vị có PER khoảng **2,09%**. Tuy nhiên JVS là dữ liệu giọng Nhật bản ngữ và không có nhãn MDD phù hợp, nên kết quả đó chỉ đánh giá nhận dạng âm vị, không chứng minh khả năng phát hiện lỗi của người học.

Một lần đánh giá khác dùng nhãn lỗi tổng hợp trên audio JVS. Các chỉ số FAR/FRR/F1/AUC từ lần chạy này chỉ phản ánh benchmark tổng hợp, chưa phải kết quả trên người học thật. Bốn audio NINJAL đã được chạy inference thử, nhưng chưa có chuỗi âm vị đích và nhãn độc lập nên chưa tính được GOP hay metric MDD thực tế.

---

## 2. Mục tiêu và cách hệ thống hoạt động

### 2.1. Mục tiêu

Với một đoạn lời nói và chuỗi âm vị người nói dự kiến phát âm, hệ thống cần:

1. Nhận dạng chuỗi âm vị nghe được.
2. So sánh khả năng phát âm từng âm vị đích bằng GOP.
3. Gắn nhãn âm vị là đúng hoặc có lỗi theo ngưỡng GOP.
4. Nếu có nhãn chuẩn độc lập, đo khả năng phát hiện và chẩn đoán lỗi bằng FAR, FRR, F1, AUC và DER.

GOP cần có **chuỗi âm vị đích (canonical phonemes)**. Nếu chỉ đưa audio mà không có chuỗi này, mô hình vẫn có thể giải mã âm vị, nhưng không có cơ sở để tính GOP cho từng âm vị đích.

### 2.2. Luồng xử lý

1. Audio được đưa về mono, tần số lấy mẫu 16 kHz.
2. Wav2Vec2 XLS-R trích xuất đặc trưng âm thanh.
3. Đầu CTC dự đoán xác suất của 47 lớp đầu ra âm vị.
4. CTC giải mã thành chuỗi âm vị dự đoán.
5. Khi có chuỗi âm vị đích, GOPScoringHead căn chỉnh chuỗi đích với các frame âm thanh và tính GOP.
6. GOP được so với ngưỡng để dự đoán đúng/sai.
7. Các metric được tính bằng cách so dự đoán với nhãn gold do người chấm cung cấp.

**Kiến trúc chính:** `facebook/wav2vec2-xls-r-300m` + CTC phoneme head + GOP scoring head. Cấu hình và mã nguồn nằm trong `configs/`, `src/models/`, `src/inference/`.

### 2.3. Ý nghĩa các chỉ số

| Chỉ số | Cách hiểu |
|---|---|
| **PER** | Tỷ lệ lỗi chuỗi âm vị: số thay thế + xóa + chèn chia cho số âm vị tham chiếu. Thấp hơn là tốt hơn. |
| **FAR** | Trong số âm vị thực sự phát âm sai, tỷ lệ model bỏ sót và chấp nhận là đúng. Thấp hơn là tốt hơn. |
| **FRR** | Trong số âm vị thực sự đúng, tỷ lệ model báo nhầm là sai. Thấp hơn là tốt hơn. |
| **F1** | Điểm cân bằng giữa precision và recall khi xem “phát âm sai” là lớp cần phát hiện. |
| **AUC** | Khả năng xếp âm vị lỗi thấp điểm GOP hơn âm vị đúng trên nhiều ngưỡng; tính từ GOP liên tục, không phải nhãn sau khi áp ngưỡng. |
| **DER** | Tỷ lệ chẩn đoán sai loại lỗi, ví dụ substitution hoặc deletion. Cần nhãn loại lỗi gold độc lập. |

Trong manifest của project, nhãn nhị phân dùng quy ước **1 = đúng, 0 = lỗi, -1 = không có nhãn/không thể chấm**.

---

## 3. Dữ liệu

### 3.1. JVS dùng cho huấn luyện và đánh giá nhận dạng

Dữ liệu được chuẩn bị từ JVS, gồm giọng nói tiếng Nhật bản ngữ. Theo các manifest hiện có, dữ liệu được chia theo người nói:

| Tập | Số câu | Số speaker | Thời lượng xấp xỉ |
|---|---:|---:|---:|
| Train | 10.049 | 78 | 19,94 giờ |
| Validation | 1.287 | 10 | 2,50 giờ |
| Test | 1.281 | 10 | 2,69 giờ |
| **Tổng** | **12.617** | **98** | **25,13 giờ** |

Việc tách theo speaker giúp tránh để cùng người nói xuất hiện đồng thời ở train và test. Tuy nhiên, JVS là giọng bản ngữ; nó không thay thế được tập người học có nhãn lỗi độc lập.

### 3.2. Dữ liệu người học NINJAL đã tải

Project hiện có bốn audio mẫu cùng transcript PDF tương ứng:

- `a010.wma` và `a010.wma.pdf`
- `b003.wma` và `b003.wma.pdf`
- `x007.wma` và `x007.wma.pdf`
- `y006.wma` và `y006.wma.pdf`

Các audio đã được chuyển sang WAV mono 16 kHz. Theo chú thích của NINJAL, `T` là tester bản ngữ Nhật và `I` là người học. Đây là các trích đoạn hội thoại có transcript đi kèm; transcript không tự cung cấp mốc thời gian và nhãn phát âm theo từng âm vị. Nguồn: [audio mẫu NINJAL](https://mmsrv.ninjal.ac.jp/judan_db/pilot/onsei/) và [chú thích transcript](https://mmsrv.ninjal.ac.jp/judan_db/hanrei/index.html).

---

## 4. Huấn luyện và checkpoint

Training log ghi nhận quá trình huấn luyện tiếp tục từ checkpoint trung gian và hoàn tất ở epoch 2. Checkpoint tốt nhất được chọn theo validation loss:

- **Checkpoint:** `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`
- **Validation loss:** khoảng `0.145791`
- **Quy mô file checkpoint:** khoảng 3,75 GB

Đây là checkpoint tốt nhất theo **validation loss** trong lần huấn luyện được ghi log. Validation loss không phải là FAR, FRR hay F1 và tự nó không chứng minh mô hình phát hiện lỗi người học tốt.

---

## 5. Kết quả evaluation hiện có

### 5.1. Nhận dạng âm vị trên test JVS gốc

File kết quả: `outputs/evaluation_results.json`

- 1.281 câu, 87.039 âm vị tham chiếu.
- **PER = 0,020853**, tương đương khoảng **2,09%**.
- Kết quả này dùng để đánh giá nhận dạng âm vị trên JVS.
- Tập `test.json` không có nhãn MDD gold hợp lệ. Các giá trị FAR/FRR bằng 0, F1 bằng 0, AUC bằng 0,5 trong JSON cũ không phải là kết quả MDD có thể diễn giải; evaluator đã được cập nhật để bỏ các metric MDD khi thiếu nhãn phù hợp.

### 5.2. Evaluation trên benchmark lỗi tổng hợp

File kết quả: `outputs/mdd_evaluation_results.json`

| Thông tin | Giá trị |
|---|---:|
| Số câu | 1.281 |
| Số âm vị được chấm | 89.078 |
| GOP threshold | -2,7 |
| PER | 15,09% |
| FAR | 1,86% |
| FRR | 1,24% |
| MDD F1 | 95,19% |
| AUC | 99,38% |

**Giới hạn quan trọng:** `scripts/build_synthetic_mdd.py` tạo lỗi bằng cách thay đổi chuỗi âm vị và nhãn trong manifest, trong khi giữ nguyên đường dẫn audio JVS gốc. Do đó đây là một phép thử tổng hợp: âm thanh không phải giọng người học đã mắc đúng các lỗi được gán trong manifest. Các chỉ số trên có thể dùng để kiểm tra pipeline và hành vi trên benchmark tổng hợp, nhưng chưa dùng làm bằng chứng về hiệu quả ngoài thực tế.

DER trong JSON cũ là **1,32%**, nhưng evaluator cũ suy ra loại lỗi tham chiếu từ kết quả nhận dạng của chính model. Vì thế DER đó chưa phải phép đo dựa trên nhãn loại lỗi độc lập và không nên báo cáo như DER gold. Code evaluator hiện đã được sửa để đọc `error_types` từ manifest.

### 5.3. Inference thử trên NINJAL

File kết quả: `outputs/predictions/ninjal_smoke_inference.json`

Inference đã chạy trên cả bốn WAV và tạo chuỗi âm vị dự đoán. Tuy nhiên, các bản ghi hiện có `canonical_phonemes = null`, `gop_scores = []`, và `utterance_score = 0`. Điểm 0 ở đây xảy ra do lần chạy chưa có chuỗi âm vị đích; nó không phải kết quả chấm phát âm. Vì chưa có nhãn gold nên hiện chưa có FAR, FRR, F1, AUC hoặc DER thực tế trên NINJAL.

---

## 6. Các cập nhật kỹ thuật gần đây

- `src/inference/predictor.py`: xử lý lỗi nạp checkpoint với cấu hình runtime; sau sửa đổi, inference smoke test đã chạy được.
- `src/data/dataset.py`: hỗ trợ `start_s` và `end_s` để cắt đúng lượt nói trong audio trước khi đưa vào model.
- `scripts/evaluate.py`: đọc nhãn `error_types` từ manifest thay vì tạo nhãn tham chiếu từ dự đoán model; bỏ qua nhãn `uncertain`; bỏ FAR/FRR/F1/AUC nếu không có đủ nhãn hai lớp và bỏ DER nếu không có loại lỗi độc lập.
- Các file hướng dẫn và phiếu cho hai người chấm nằm trong `data/annotations/`.

**Trạng thái kiểm chứng:** các file kết quả cũ chưa được tạo lại sau cập nhật evaluator; bộ test project cũng chưa được chạy lại sau các sửa đổi gần đây. Chưa có evaluation MDD mới trên nhãn người học độc lập.

---

## 7. Việc cần làm tiếp theo

1. **Gán nhãn độc lập:** Hai người chấm biết tiếng Nhật điền phiếu A và B riêng biệt, không xem dự đoán của model hoặc nhãn của nhau.
2. **Chọn đúng lượt:** Chỉ lấy lời người học `I`; ghi thời điểm bắt đầu/kết thúc và bỏ lời tester `T`.
3. **Gán nhãn theo phoneme đích:** Ghi câu/cách đọc đích, chuỗi phoneme, phoneme nghe được, nhãn 1/0/-1 và loại lỗi. Chỉ chấm lỗi phát âm, không coi lỗi ngữ pháp hay lựa chọn từ là lỗi phát âm.
4. **Đối chiếu hai người chấm:** Tính mức đồng thuận, ví dụ Cohen's kappa; chuyển bất đồng cho người thứ ba phân xử. Chỉ dùng nhãn đã thống nhất cho evaluation.
5. **Tách dữ liệu theo speaker:** Dùng một tập validation độc lập để chọn GOP threshold; khóa ngưỡng rồi mới chạy một lần trên tập test người học chưa dùng để điều chỉnh.
6. **Tạo manifest và chạy lại:** Mỗi đoạn cần có `audio_path`, `start_s`, `end_s`, `phonemes`, `mdd_labels` và `error_types`. Sau đó chạy checkpoint hiện tại bằng evaluator.
7. **Báo cáo đầy đủ:** Nêu số speaker, số câu, số phoneme đúng/lỗi/không chấm, threshold, confusion counts, FAR/FRR/F1/AUC và DER. Bốn clip hiện tại chỉ phù hợp pilot; cần tập lớn hơn để kết luận khái quát.

Ví dụ lệnh sau khi đã tạo manifest có nhãn:

```powershell
python scripts/evaluate.py `
  inference.checkpoint_path=outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt `
  data.manifest.test=data/ninjal_annotated/test_real.jsonl `
  inference.gop_threshold=-2.7
```

Lệnh trên là mẫu để dùng sau khi đã tạo manifest và chọn ngưỡng trên validation người học; chưa chạy với dữ liệu thật.

---

## 8. Tệp tham chiếu trong project

- Training log: `outputs/logs/mdd.train.log`
- Kết quả PER trên JVS: `outputs/evaluation_results.json`
- Kết quả benchmark tổng hợp: `outputs/mdd_evaluation_results.json`
- Kết quả inference smoke test: `outputs/predictions/ninjal_smoke_inference.json`
- Hướng dẫn gán nhãn: `data/annotations/NINJAL_pilot_annotation_guide.md`
- Phiếu người chấm A/B: `data/annotations/NINJAL_annotator_A_form.md`, `data/annotations/NINJAL_annotator_B_form.md`

**Kết luận hiện tại:** checkpoint đã được huấn luyện; nhận dạng âm vị trên test JVS có PER 2,09%; pipeline inference đã thử với audio người học. Khả năng phát hiện và chẩn đoán lỗi phát âm trên người học thật vẫn cần được xác nhận bằng test set có nhãn phoneme-level độc lập.
