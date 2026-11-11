# v02 · aigi-detect 2 (bản hội nghị gọn)

**Nguồn:** thư mục `aigi-detect 2/`, 03/11/2026.

**Làm gì:** gói code sạch để chạy bản hội nghị. Bấm đúp `chay_tat_ca.bat` → `run_conf.py` chạy 48 bước:
dữ liệu và môi trường mô phỏng → tinh chỉnh trên VAL → 5 họ đặc trưng × dữ liệu gốc/sạch → cổng + V-REx so với ERM, CNNSpot, UnivFD → ablation → bảng và hình trong `paper/short/`.

**So với v01:** không có các bản vá tốc độ và fine-tune CLIP của v01 (code gốc gọn hơn), `N_TRAIN=12000` (12k thật + 12k giả SD1.4).
