# v01 · aigi-detect (bản gốc, chỉnh trên máy)

**Nguồn:** thư mục `aigi-detect/` (ngoài cùng). File tạo 28/10/2026, sửa tiếp đến 01/11/2026.

**Làm gì:** bộ code đầy đủ đầu tiên của đề tài. Ý tưởng: mô phỏng dấu vết sinh ảnh từ ảnh thật (phóng to, VAE) → mỗi kiểu mô phỏng là một môi trường → dùng cổng + V-REx chọn nhóm đặc trưng bất biến giữa các môi trường → train bộ phát hiện gọn.

- `run_all.py`: pipeline đầy đủ, profile `core` (~87 bước, thiết kế bài tạp chí), `conf` (rút gọn), `full` (phụ lục). Tự tạo `.venv`, cài PyTorch CUDA, tải dữ liệu, chạy thử rồi chạy thật.
- `run_conf.py` + `chay_tat_ca.bat`: bản hội nghị 48 bước trong 6 phần.
- `src/prepare_data.py`: tải GenImage (bản Arrow trên Hugging Face), OpenFake, ProGAN, AIGCDetect; tạo danh sách ảnh, khử thiên lệch Grommelt.
- `src/simulate.py`: tạo 4 môi trường mô phỏng (upsample, VAE SD, VAE SDXL, VAE FLUX).
- `src/features.py`: 5 họ đặc trưng RGB, wavelet (HH, WPT), NPR, FFT, CLIP.
- `src/models.py`, `src/train.py`: mô hình có cổng theo nhóm, ERM / V-REx / IRM / GroupDRO, thân CNN (ConvNeXt) hoặc ViT.
- `src/evaluate.py`, `src/compare.py`, `src/analysis.py`, `src/short_paper.py`: đánh giá, DeLong, bảng và hình.

**Khác các bản sau:** đã có các bản vá tốc độ trên máy (giữ fp32 trên GTX 16xx, `ClipBaseFromFinetune` dùng chung một lượt CLIP khi fine-tune, cache dự đoán), thêm `tests/test_ml.py` kiểm tra thư viện thay thế sklearn. Các bản `.bak_*` không đưa lên.
