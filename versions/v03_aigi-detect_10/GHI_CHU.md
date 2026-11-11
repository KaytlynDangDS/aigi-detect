# v03 · aigi-detect_10 (thêm profile ViT và demo)

**Nguồn:** `aigi-detect_10/aigi-detect/`, 04/11/2026 09:54.

**Làm gì:** bắt đầu hướng ViT ba giai đoạn, là khung của mô hình cuối:
GĐ1 ViT chỉ RGB → GĐ2 ViT + từng đặc trưng → GĐ3 ViT + tất cả đặc trưng (ERM, rồi cổng + V-REx).

**Thay đổi so với v02:**
- `run_all.py`: thêm profile `vit` và `vitnhanh` (bản rút gọn chạy trong ngày trên GTX 1650: test 600 ảnh mỗi bộ sinh, môi trường mô phỏng 4.000 ảnh).
- `src/demo.py` (mới): đưa ảnh vào, ra THẬT/AI, xác suất, mức mở cổng từng nhóm đặc trưng, xuất HTML.
- `src/vit_report.py` (mới): gom bảng kết quả profile ViT vào `paper/vit/`.
- `src/features.py`: dùng lại embedding CLIP đã có trong cache (kể cả file chép từ máy khác).
- `config.yaml`: thêm `max_train_per_class`, `max_clean_per_class` để giới hạn số ảnh train.
- `scripts/kiem_tra_gpu.py` (mới): kiểm tra GPU/CUDA.
