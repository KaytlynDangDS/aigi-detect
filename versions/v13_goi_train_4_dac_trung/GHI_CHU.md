# v13 · Gói train mô hình gộp 4 đặc trưng

**Nguồn:** `goi_train_4_dac_trung/`, 11/11/2026. Đọc `HUONG_DAN.txt` trước.

**Làm gì:** train lại MỘT mô hình `VIT3_local4_erm_full_s0` trên máy mới: gộp 4 feature map RGB, WPT, HH, NPR (bỏ FFT và CLIP), cùng dữ liệu và cùng cấu hình với Fusion · ERM (`VIT3_all_erm_full_s0`). Dùng chung code `src/` của v11.

- `train_4_dac_trung.py`: đọc cấu hình gốc, đổi danh sách đặc trưng thành `rgb, wpt, hh, npr`, train + đánh giá.
- `cau_hinh_goc_VIT3_all_erm_full_s0.json`: cấu hình gốc của run ERM toàn ảnh.
- `doi_duong_dan_du_lieu.py`: đổi đường dẫn dữ liệu cũ (`D:/aigi-data`) sang thư mục trên máy mới, báo số ảnh còn thiếu.
- `chay_train_4_dac_trung.bat` / `.sh`: chạy trên Windows / Linux (khoảng 2–3 giờ trên GTX 1650).
