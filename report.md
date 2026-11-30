# Báo cáo dự án Japanese MDD

- **Cập nhật:** 30/11/2026
- **Checkpoint:** `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`

## 1. Tình trạng hiện tại

Mô hình đã được huấn luyện và đã chạy inference thử trên dữ liệu người học. Kết quả nhận dạng âm vị trên test JVS có PER **2,09%**. Tuy nhiên, hiện **chưa có kết quả FAR/FRR/F1/AUC/DER được xác nhận trên người học thật**, vì các audio NINJAL chưa có nhãn lỗi độc lập theo từng âm vị.

## 2. Mô hình và dữ liệu

Mô hình gồm ba phần:

1. **Wav2Vec2 XLS-R 300M** trích xuất đặc trưng từ audio.
2. **CTC head** nhận dạng chuỗi âm vị trong 47 lớp đầu ra (bao gồm token đặc biệt).
3. **GOP head** so sánh audio với chuỗi âm vị đích để chấm điểm từng âm vị.

GOP cần có **chuỗi âm vị đích**. Khi chưa có chuỗi này, model vẫn có thể dự đoán âm vị nghe được nhưng chưa thể tính điểm phát âm theo từng âm vị.

Dữ liệu JVS được chia theo người nói, giảm nguy cơ cùng speaker xuất hiện ở cả train và test:

| Tập | Số câu | Speaker | Thời lượng xấp xỉ |
|---|---:|---:|---:|
| Train | 10.049 | 78 | 19,94 giờ |
| Validation | 1.287 | 10 | 2,50 giờ |
| Test | 1.281 | 10 | 2,69 giờ |

JVS là giọng tiếng Nhật bản ngữ. Tập này phù hợp để đánh giá nhận dạng âm vị, nhưng không có nhãn MDD độc lập của người học.

## 3. Huấn luyện

Training log ghi nhận quá trình hoàn tất ở epoch 2 sau khi tiếp tục từ checkpoint trung gian. Checkpoint tốt nhất được chọn theo validation loss:

- **Validation loss:** 0,145791
- **Checkpoint:** `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`
- **Kích thước:** khoảng 3,75 GB

Validation loss đo mức sai lệch của mô hình trong quá trình huấn luyện; nó không thay thế các metric MDD trên dữ liệu người học có nhãn.

## 4. Kết quả đã có và cách hiểu

### 4.1. Test JVS gốc — nhận dạng âm vị

File: `outputs/evaluation_results.json`

- 1.281 câu, 87.039 âm vị tham chiếu.
- **PER = 2,09%**.

Đây là kết quả nhận dạng âm vị trên JVS. Tập này không có nhãn lỗi phát âm hợp lệ, nên FAR/FRR/F1/AUC/DER trong JSON cũ không thể dùng để kết luận về MDD.

### 4.2. Benchmark MDD tổng hợp

File: `outputs/mdd_evaluation_results.json`; ngưỡng GOP dùng trong lần chạy này là **-2,7**.

| Metric | Kết quả cũ |
|---|---:|
| PER | 15,09% |
| FAR | 1,86% |
| FRR | 1,24% |
| MDD F1 | 95,19% |
| AUC | 99,38% |

Các số này đến từ `test_mdd_synth`. Script tạo nhãn lỗi bằng cách sửa chuỗi phoneme trong manifest nhưng giữ audio JVS gốc. Vì vậy, kết quả chỉ phản ánh benchmark tổng hợp; chưa chứng minh hiệu quả trên giọng người học thật.

DER cũ là 1,32%, nhưng evaluator lúc đó suy ra loại lỗi tham chiếu từ chính dự đoán của model. **Không nên báo cáo DER này như kết quả gold độc lập.**

### 4.3. Inference thử trên audio NINJAL

Đã chạy inference trên bốn audio: `a010`, `b003`, `x007`, `y006`. Kết quả: `outputs/predictions/ninjal_smoke_inference.json`.

Các bản ghi chưa có chuỗi phoneme đích (`canonical_phonemes = null`), GOP rỗng và `utterance_score = 0`. Điểm 0 này xuất hiện do thiếu chuỗi đích để chấm, không phải kết quả đánh giá phát âm. NINJAL cung cấp transcript hội thoại, nhưng chưa có nhãn lỗi theo từng phoneme. [Audio mẫu](https://mmsrv.ninjal.ac.jp/judan_db/pilot/onsei/) · [Chú thích T/I](https://mmsrv.ninjal.ac.jp/judan_db/hanrei/index.html).

## 5. Các cập nhật kỹ thuật

- Sửa luồng nạp checkpoint để inference chạy được.
- Loader hỗ trợ `start_s`/`end_s`, cho phép cắt riêng lượt nói trong audio.
- Evaluator đọc `error_types` độc lập cho DER, bỏ qua nhãn `uncertain`, và bỏ metric MDD khi thiếu nhãn hoặc test chỉ có một lớp.
- Đã tạo hướng dẫn và hai phiếu chấm trong `data/annotations/`.

Các file kết quả cũ chưa được tạo lại sau cập nhật evaluator. Bộ test project cũng chưa được chạy lại sau các sửa đổi gần đây.

## 6. Việc cần làm tiếp theo

1. Nhờ hai người biết tiếng Nhật chấm riêng các lượt người học `I`; không cho họ xem dự đoán của model hoặc nhãn của nhau.
2. Ghi mốc thời gian từng lượt, câu đích, chuỗi phoneme đích, phoneme nghe được, nhãn đúng/sai và loại lỗi.
3. Đối chiếu hai bộ nhãn; phân xử điểm bất đồng và lưu mức đồng thuận.
4. Tách tập validation/test theo speaker. Chọn GOP threshold trên validation có nhãn người học, rồi khóa ngưỡng trước khi mở test.
5. Tạo manifest có `audio_path`, `start_s`, `end_s`, `phonemes`, `mdd_labels`, `error_types`; chạy lại checkpoint và báo cáo FAR/FRR/F1/AUC/DER trên test độc lập.

Bốn audio NINJAL hiện có phù hợp để thử quy trình. Cần thêm nhiều speaker có nhãn độc lập trước khi kết luận mô hình hoạt động tốt với người học nói chung.

## 7. Tệp tham khảo

- Training log: `outputs/logs/mdd.train.log`
- Kết quả JVS: `outputs/evaluation_results.json`
- Kết quả tổng hợp: `outputs/mdd_evaluation_results.json`
- Inference NINJAL: `outputs/predictions/ninjal_smoke_inference.json`
- Hướng dẫn/phiếu chấm: `data/annotations/`
