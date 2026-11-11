# v07 · aigi-detect_6 (tạo lại ảnh mô phỏng hỏng)

**Nguồn:** `aigi-detect_6/aigi-detect/`, 04/11/2026 11:45.

**Thay đổi so với v06:**
- `src/simulate.py`: coi ảnh là hỏng nếu hơn 20% điểm ảnh đen tuyệt đối (NaN khi lưu); ưu tiên dùng lại ảnh mô phỏng đã có và còn tốt, thiếu mới tạo thêm.
- `run_all.py`: profile `vitnhanh` sắp lại thứ tự: GĐ1, GĐ2 và ERM chạy trước (không cần môi trường) và xuất bảng sơ bộ; mô phỏng + V-REx chạy sau.
