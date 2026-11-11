# v14 · Demo và kết quả mô hình gộp 4 đặc trưng

**Nguồn:** `aigi_demo_4_dac_trung/`, 11/11/2026. Đọc `HUONG_DAN_DEMO_4_DAC_TRUNG.txt`.

**Làm gì:** kết quả của run `VIT3_local4_erm_full_s0` train bằng gói v13: gộp 4 feature map RGB + WPT + HH + NPR (19 nhóm), ERM, bỏ FFT và CLIP, cùng dữ liệu và cấu hình với Fusion · ERM. Demo so sánh mô hình gộp với 4 mô hình đặc trưng đơn (RGB, WPT, HH, NPR).

| Bộ test | AUROC TB | Acc (ngưỡng VAL 0,743) | AUROC seen | AUROC unseen |
|---|---|---|---|---|
| Test gốc | 0,815 | 66,9% | 0,958 | 0,673 |
| Test sạch | 0,915 | 73,9% | 0,981 | 0,848 |

So sánh đủ 5 run: `KET_QUA_4_DAC_TRUNG.csv`.

**Thay đổi so với v11:** chỉ `src/demo.py` (thêm tên hiển thị cho mô hình gộp 4 đặc trưng) và file chạy `chay_demo_4_dac_trung.bat`. Code còn lại giống v11.

**Để chạy:** các file này và trọng số `VIT3_local4_erm_full_s0` đã được gộp vào [`v11_aigi_final`](../v11_aigi_final). Vào v11, chạy `ghep_trong_so.py` rồi `chay_demo_4_dac_trung.bat <ảnh hoặc thư mục ảnh>`. Thư mục này chỉ giữ bản gốc của gói để xem lại.
