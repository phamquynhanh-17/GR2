# Huong dan gan nhan doc lap cho audio nguoi hoc NINJAL

## Muc dich
Tao gold labels theo tung am vi dich de danh gia checkpoint MDD tren loi noi nguoi hoc that. Khong gan nhan dua tren GOP hay du doan cua model.

## Audio va transcript tuong ung
| Clip | Transcript PDF trong folder | Vai tro can chon |
|---|---|---|
| a010.wav | a010.wma.pdf (bunsan01-010) | Chi cac luot I |
| b003.wav | b003.wma.pdf (bunsan02-003) | Chi cac luot I |
| x007.wav | x007.wma.pdf (shuju01-007) | Chi cac luot I |
| y006.wav | y006.wma.pdf (shuju02-006) | Chi cac luot I |

Theo chu thich chinh thuc cua NINJAL, T la tester ban ngu Nhat; I la informant, tuc nguoi hoc tieng Nhat. Cac file audio nay la cac doan hoi thoai tieu bieu, khong phai benchmark da co nhan loi phat am theo am vi. Transcript cung khong tu dong cung cap moc thoi gian hoac gold labels.

## Quy trinh gan nhan
1. Nghe audio va doi chieu transcript de xac dinh cac khoang thoi gian bat dau/ket thuc cua tung luot I. Bo qua luot T, tieng cuoi, tieng dem va doan khong nghe ro; danh dau `uncertain` neu khong the ket luan.
2. Hai nguoi cham lam doc lap, khong xem ket qua model va khong xem nhan cua nhau.
3. Voi moi luot I, ghi lai cau nguoi hoc noi va cach doc/cau dich du kien. Chi dat am vi dich khi cach noi du kien duoc xac dinh du tu transcript va ngu canh; hoi thoai tu do co the khong co duy nhat mot cach noi chuan.
4. Chia cau dich thanh chuoi phoneme theo bo tu vung cua project. Gan mot nhan cho moi phoneme dich: `1` = phat am dung, `0` = phat am sai, `-1` = khong the cham.
5. Ghi loai loi theo cung thu tu phoneme dich: `correct`, `substitution`, `deletion`, hoac `uncertain`. Am chen them ghi thanh su kien rieng; khong chen them vao mang nhan phoneme dich. Neu khong chac rang mot am bi luoc bo hay chi la bien the tu nhien, ghi `uncertain` de xu ly sau.
6. So sanh hai bo nhan. Luu ty le dong thuan va Cohen's kappa cho nhan dung/sai; cac diem bat dong duoc nguoi cham thu ba phan xu. Chi tinh metric tren cac nhan da thong nhat/adjudicate.

## Truong du lieu can co cho moi luot nguoi hoc
- `audio_path`: duong dan WAV 16 kHz mono.
- `clip_id`, `speaker_id`, `utterance_id`.
- `start_s`, `end_s`: moc thoi gian trong clip.
- `text`: noi dung nguoi hoc noi.
- `canonical_text`: cach noi dich du kien, neu xac dinh duoc.
- `phonemes`: chuoi phoneme dich, cach nhau bang dau cach.
- `mdd_labels`: chuoi 1/0/-1, phai co cung so phan tu voi `phonemes`.
- `error_types`: chuoi loai loi cung so phan tu voi `phonemes`.
- `annotator_a`, `annotator_b`, `adjudicated`: nhan va ghi chu nguoi cham.

Vi du schema JSONL (cac gia tri la mau, can thay bang nhan da cham):
```json
{"audio_path":".../a010.wav","clip_id":"a010","speaker_id":"...","utterance_id":"a010_I_001","start_s":0.0,"end_s":0.0,"text":"...","canonical_text":"...","phonemes":"k o N","mdd_labels":"1 0 1","error_types":"correct substitution correct"}
```

## Tinh metric dung
- Dung tap nguoi hoc da gan nhan rieng; tach train/validation/test theo speaker, khong de cung nguoi noi xuat hien o nhieu tap.
- Chon GOP threshold tren validation co nhan doc lap. Khoa threshold truoc khi mo test; khong toi uu threshold tren test.
- Tren test, tinh FAR, FRR, precision, recall, F1 tren cac nhan `0/1`; bo qua `-1` va bao ca so luong phoneme loi/dung. AUC dung GOP lien tuc, khong dung nhan sau threshold. Neu test chi co mot lop thi AUC la khong xac dinh, khong nen dien 0.5 nhu ket qua do duoc.
- PER so sanh chuoi phoneme model voi chuoi phoneme dich da xac minh.
- DER can nhan loai loi doc lap. Code hien tai trong `scripts/evaluate.py` suy ra `true_diagnosis` tu phan nhan dang phoneme cua chinh model; vi vay DER hien tai khong phai do do doc lap va chua nen bao cao nhu metric tin cay. Ngoai ra, loi am chen can duoc bao cao rieng hoac co dinh nghia DER theo su kien ro rang.
- Bon clip hien co phu hop smoke test luong tai audio/inference va thu quy trinh cham; kich thuoc nay chua du de dua ra ket luan tong quat ve kha nang MDD.

## Trang thai checkpoint va inference da co
Checkpoint: `outputs/checkpoints_best/epoch=02-val_loss=0.1458.ckpt`.
Inference smoke test: `outputs/predictions/ninjal_smoke_inference.json`. Ket qua truoc do khong co `canonical_phonemes`, `gop_scores` rong va `utterance_score=0`; day khong phai diem phat am, chi la inference chua co chuoi dich de tinh GOP. Can gan nhan/chuan hoa transcript va chay lai co phoneme dich truoc khi tinh MDD metrics.
