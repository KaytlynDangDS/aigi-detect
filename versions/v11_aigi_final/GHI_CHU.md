# v11 · aigi_final (BẢN CUỐI)

**Nguồn:** `aigi_final/`, 10/11/2026. Đọc `README_FINAL.txt` trước.

**Làm gì:** code của mô hình chính SFS-Net (Spatial–Frequency–Semantic Network), chế độ toàn ảnh, cùng kết quả test.

- Mô hình chính `VIT3_all_vrex_final_full_s0`: 26/28 nhóm đặc trưng (chọn cổng ở `VIT3_all_vrex_select_full`), ngưỡng τ = 0,418.
  Test sạch AUROC 0,966 / Acc 90,7%; test gốc AUROC 0,952 / Acc 87,8%.
- `KET_QUA_TOAN_ANH.md/.csv`: kết quả đủ 11 run (10 run toàn ảnh + ViT thuần).
- `runs/<run>/`: đủ 12 run (11 run toàn ảnh + ViT thuần, thêm `VIT3_local4_erm_full_s0` gộp 4 đặc trưng từ v13/v14), gồm trọng số tách nhỏ `final.pt.part*`, cấu hình, ngưỡng, log train, kết quả và dự đoán test. Chạy `ghep_trong_so.py` một lần để ghép lại `final.pt`.
- `lists/`: danh sách ảnh train / VAL / test / mô phỏng; `paper/`: bảng kết quả.

**Thay đổi so với v09 + bản vá v10:**
- Sửa tràn VRAM khi train toàn ảnh (`SUA_LOI_TRAN_VRAM_FULL.txt`): `FullClipCache.prefill/release` tính trước embedding CLIP rồi giải phóng encoder; gradient checkpointing trong `FullImageMIL._fused_map`. Đỉnh VRAM 4,3 → 2,7 GB, 17–24 → 1,2 s/bước, kết quả số học không đổi.
- `train_vit_thuan.py`, `chay_train_vit_thuan.bat` (mới): đối chứng ViT thuần (ViT-S/16, chỉ ảnh RGB).
- `tong_hop_ket_qua_full.py` (mới): gom kết quả → `KET_QUA_TOAN_ANH.md/.csv`.
- `xuat_phan_tich_loi.py` (mới): xuất dự đoán từng ảnh và chép ảnh bị đoán sai.
- `tao_goi_demo.py`, `chay_noi_tiep.ps1` (mới): đóng gói demo, chạy nối tiếp các bước.
- Phân loại: p ≥ τ thì là ảnh AI, ngược lại là ảnh thật (`src/evaluate.py`).
- Đã gộp từ v14: `src/demo.py` (thêm tên mô hình gộp 4 đặc trưng), `chay_demo_4_dac_trung.bat`, `HUONG_DAN_DEMO_4_DAC_TRUNG.txt`, `KET_QUA_4_DAC_TRUNG.csv`.
