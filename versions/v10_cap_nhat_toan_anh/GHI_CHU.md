# v10 · Bản vá chế độ toàn ảnh

**Nguồn:** `aigi_cap_nhat_toan_anh/`, 09/11/2026 12:02. **Chỉ chứa các file thay đổi**, chép đè lên v09.

**Làm gì:** chuyển sang chế độ `full` (xem `CAP_NHAT_TOAN_ANH.txt`):
1. Ảnh giữ nguyên kích thước, không cắt, không thu nhỏ; chỉ đệm phản chiếu mép phải/dưới cho đủ 256 và chia hết cho 4.
2. RGB, HH, WPT, NPR tính trên cả ảnh.
3. Cửa sổ 256×256 trượt bước 128 → ViT-S/4 → vector mỗi cửa sổ.
4. FFT (cửa sổ Hann) và CLIP tính trên cả ảnh → vector toàn cục ghép vào mọi cửa sổ.
5. Attention gộp các cửa sổ → một điểm cho cả ảnh. Train: 4 cửa sổ ngẫu nhiên mỗi ảnh; test: mọi cửa sổ.

File: `src/models.py`, `src/data.py`, `src/train.py`, `src/evaluate.py`, `src/demo.py`, `src/features.py`, `train_mil.py`, `chay_train_mil.bat`. Run mới có đuôi `_full`.
