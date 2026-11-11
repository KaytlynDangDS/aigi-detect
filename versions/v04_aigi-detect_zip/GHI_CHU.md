# v04 · aigi-detect (bản trong aigi-detect.zip)

**Nguồn:** `aigi-detect/aigi-detect/` (giải nén từ `aigi-detect.zip`), 04/11/2026 10:28.

**Thay đổi so với v03 (sửa lỗi khi dời dữ liệu):**
- `src/data.py`, `src/features.py`: khoá đường dẫn ảnh bỏ phần trước `aigi-data/`, nên cache vẫn khớp khi dữ liệu dời từ `D:/aigi-data` sang `C:/.../aigi-data`.
- `src/simulate.py`: nếu ảnh mô phỏng đã đủ thì chỉ ghi lại danh sách, không tải VAE nữa.
- `run_all.py`: chỉnh nhỏ theo các sửa trên.

Bản này không có `config.local.yaml` (file đó do máy tự tạo).
