AIGI FINAL — PHÁT HIỆN ẢNH DO AI TẠO (bản TOÀN ẢNH, 10/11/2026)
================================================================
Folder này chứa TOÀN BỘ code + cấu hình + mô hình đã train + kết quả test. Mang đi máy khác để chạy demo.
KHÔNG chứa: dữ liệu ảnh train/test (aigi-data), môi trường .venv, trọng số CLIP (tự tải lần đầu ~900 MB).

1) CHẠY DEMO (không cần GPU, không cần dữ liệu)
   - Cài Python 3.10-3.12 (tick "Add python.exe to PATH").
   - Bấm đúp chay_demo.bat. Lần đầu: tự tạo .venv, cài thư viện (10-30 phút), tải CLIP -> cần Internet.
   - Chạy trên ảnh mẫu demo_anh\ rồi mở demo.html. Thử ảnh khác: kéo thả ảnh/thư mục vào chay_demo.bat.
   - Dòng lệnh: python -m src.demo --images anh.jpg thu_muc\ --html demo.html --csv demo_ket_qua.csv
   Demo tự chọn 3 mô hình: chính (VIT3_all_vrex_final_full_s0), CLIP, RGB để so sánh. Chi tiết: HUONG_DAN_DEMO.txt

2) MÔ HÌNH CHÍNH: runs\VIT3_all_vrex_final_full_s0
   Không cắt ảnh: RGB/wavelet/HH/NPR tính trên cả ảnh, cửa sổ 256x256 trượt bước 128, FFT + CLIP toàn ảnh,
   attention gộp các cửa sổ -> 1 điểm/ảnh. 26/28 nhóm đặc trưng (chọn cổng ở VIT3_all_vrex_select_full), V-REx.
   Ngưỡng 0,418. Test (600 thật + 600 AI mỗi bộ sinh, 8 bộ sinh):
      test gốc  AUROC 0,952 | Acc 0,878        test sạch AUROC 0,966 | Acc 0,907
   Kết quả đủ 11 run (10 run toàn ảnh + ViT thuần): KET_QUA_TOAN_ANH.md / .csv

3) CẤU TRÚC
   src\                 toàn bộ code (dữ liệu, đặc trưng, mô hình, train, đánh giá, demo)
   runs\<run>\          final.pt (trọng số), config.json, result.json (ngưỡng, điểm VAL), train.log,
                        eval_tiles_clean.json (kết quả test), preds_tiles_clean_*.npz (dự đoán từng ảnh)
   config.yaml          cấu hình chung; config.local.yaml = đường dẫn tương đối cho bản mang đi (runs\, data\)
   lists\               danh sách ảnh train/val/test (.csv) — cần khi đo lại / train lại (kèm dữ liệu ảnh)
   demo_anh\            8 ảnh mẫu cho demo
   phan_tich_loi\       PHÂN TÍCH LỖI mô hình chính: loi.csv (2.064 ảnh sai), du_doan_tat_ca.csv (19.200 ảnh),
                        tong_ket_loi.csv (tỉ lệ sai theo bộ sinh), anh\ (2.224 ảnh thật: ảnh sai + ảnh đúng đối chứng).
                        Đọc phan_tich_loi\DOC_TRUOC.txt trước.
   paper\, reported\    bảng/hình cho báo cáo
   chay_demo.bat        chạy demo
   chay_train_mil.bat   train + test lại 10 run toàn ảnh (cần GPU + dữ liệu aigi-data)
   chay_train_vit_thuan.bat  train + test ViT thuần
   tong_hop_ket_qua_full.py  gom kết quả -> KET_QUA_TOAN_ANH.md/.csv
   xuat_phan_tich_loi.py     xuất CSV dự đoán từng ảnh + copy ảnh bị đoán sai (cần ảnh test gốc trên máy)
   run_all.py, run_conf.py, chay_tat_ca.bat   pipeline thực nghiệm đầy đủ (bản gốc)
   CAP_NHAT_TOAN_ANH.txt, SUA_LOI_TRAN_VRAM_FULL.txt   ghi chú thay đổi
   _sao_luu_truoc_full_anh\   bản code trước khi chuyển sang toàn ảnh

4) TRAIN LẠI TRÊN MÁY KHÁC
   Cần dữ liệu (aigi-data) và sửa đường dẫn trong config.local.yaml (data_root, cache, runs) cho đúng máy đó.
