# v08 · aigi-detect_7 (bản đã train 10 run ViT, cắt vùng giữa)

**Nguồn:** `aigi-detect_7/aigi_7_phan1_code_vit1_vit2/aigi-detect/`, 04/11/2026 15:31. Đây là ảnh chụp code lúc đóng gói kết quả 10 run.

**Các run đã train** (xem `DANH_SACH_RUN.txt`): `VIT1_rgb_deb/raw`, `VIT2_wpt/hh/npr/fft/clip_deb`, `VIT3_all_erm`, `VIT3_all_vrex_select`, `VIT3_all_vrex_final`. Ảnh được cắt vùng giữa 256×256.

**Thay đổi so với v07:**
- `src/train.py`: hệ số lr của cổng chỉnh được (`gate_lr_mult`, đặt 100 khi chỉ 3 epoch); tự chọn bf16/fp16/fp32 theo GPU; log có tốc độ và thời gian còn lại.
- `src/evaluate.py`, `src/vit_report.py`: chỉnh nhỏ cho bảng ViT.
- `config.yaml`: thêm `gate_lr_mult`; `requirements.txt` cập nhật.
- Thêm `chay_demo.bat`, `HUONG_DAN_DEMO.txt`, `DANH_SACH_RUN.txt`.
