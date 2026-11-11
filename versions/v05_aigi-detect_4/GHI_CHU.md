# v05 · aigi-detect_4 (GĐ2 = ViT RGB + từng đặc trưng)

**Nguồn:** `aigi-detect_4/aigi-detect/`, 04/11/2026 10:37.

**Thay đổi so với v04:**
- `run_all.py`: GĐ2 luôn giữ nhóm RGB rồi thêm một họ đặc trưng (RGB + wavelet / HH / Fourier / NPR / CLIP), để so trực tiếp với GĐ1. Trước đó FFT và CLIP đứng riêng thì không có thân ViT.
- Thêm profile `vittoiuu`: bỏ môi trường VAE FLUX (cần đăng nhập Hugging Face, đang lỗi) và run `VIT1_rgb_raw`; luôn bật chế độ máy yếu (3 epoch, cache crop, EMA).
- `chay_vit_toi_uu.bat` (mới): chạy profile trên, không cài lại thư viện, không tải lại dữ liệu.
- `src/vit_report.py`: cập nhật mô tả GĐ2.
