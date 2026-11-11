# v09 · aigi-detect_8 (MIL nhiều mảnh)

**Nguồn:** `aigi-detect_8/`, 09/11/2026 11:21.

**Làm gì:** bỏ cách cắt một vùng giữa. Mỗi ảnh lấy nhiều mảnh 256×256 ngẫu nhiên trên toàn ảnh, gộp bằng lớp attention (MIL) thành một điểm cho cả ảnh.

**Thay đổi so với v08:**
- `train_mil.py` (mới): train + test lại 10 run cũ với đúng cấu hình đã lưu, chỉ bật `train.mil.enable`; run mới có đuôi `_mil`.
- `src/models.py`: thêm mô hình MIL có attention pooling.
- `src/data.py`: đọc ảnh đầy đủ, lấy K mảnh mỗi ảnh.
- `src/train.py`, `src/evaluate.py`, `src/demo.py`: train/chấm điểm theo ảnh thay vì theo mảnh.
- `chay_train_mil.bat` (mới).
