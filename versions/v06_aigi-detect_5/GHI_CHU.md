# v06 · aigi-detect_5 (sửa lỗi FP16 trên GTX 16xx)

**Nguồn:** `aigi-detect_5/aigi-detect/`, 04/11/2026 11:02.

**Thay đổi so với v05:**
- `src/utils.py`: thêm `fp16_unsafe()`; GTX 16xx tự dùng FP32 (ép bằng biến môi trường `AIGI_FP32=1/0`).
- `src/features.py`: CLIP chạy FP32 trên GTX 16xx; embedding bị NaN trong cache được tính lại.
- `src/simulate.py`: VAE chạy FP32 trên GTX 16xx; ảnh nào tràn số thì decode lại bằng FP32; thêm `_bad_image` phát hiện ảnh mô phỏng hỏng (đen/đồng màu).
- `run_all.py`: quay lại GĐ2 theo cách cũ (từng đặc trưng đứng riêng), không còn profile `vittoiuu`. Đây là cách GĐ2 được dùng ở các bản sau.
