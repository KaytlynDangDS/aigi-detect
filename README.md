# aigi-detect · Phát hiện ảnh do AI tạo dựa trên đặc trưng hình ảnh

Repo lưu **toàn bộ các phiên bản code** của đề tài, từ bản đầu tiên đến bản cuối (SFS-Net, chế độ toàn ảnh) và gói train lại mô hình 4 đặc trưng.
Mỗi phiên bản nằm trong một thư mục riêng ở `versions/`, xếp theo thời gian. Mỗi thư mục có file `GHI_CHU.md` ghi phiên bản đó làm gì và đổi gì so với bản trước.

**Bản nên dùng:** [`versions/v11_aigi_final`](versions/v11_aigi_final): code, trọng số và kết quả test của mô hình chính SFS-Net và mô hình gộp 4 đặc trưng.

## Bộ dữ liệu

Repo **không chứa ảnh**. Dữ liệu được tải tự động bằng `src/prepare_data.py` từ các nguồn sau:

| Dữ liệu | Dùng để | Link |
|---|---|---|
| **GenImage** (bản gốc, 8 bộ sinh: SD1.4, SD1.5, Midjourney, Wukong, ADM, GLIDE, VQDM, BigGAN) | Train trên SD1.4, test trên cả 8 bộ sinh | https://github.com/GenImage-Dataset/GenImage |
| GenImage bản Arrow (bản code thực sự tải về, chỉ tải phần cần) | Như trên | https://huggingface.co/datasets/nebula/GenImage-arrow |
| GenImage bản zip (bản sao trên Hugging Face) | Phương án dự phòng | https://huggingface.co/datasets/jzousz/GenImage |
| OpenFake | Bộ test phụ (các bản đầu) | https://huggingface.co/datasets/ComplexDataLab/OpenFake |
| CNNDetection / ProGAN (Wang et al.) | Giao thức ProGAN (các bản đầu) | https://huggingface.co/datasets/sywang/CNNDetection |
| AIGCDetect testset | Bộ test phụ (các bản đầu) | https://huggingface.co/datasets/jzousz/AIGCDetect_testset |

Mô hình có sẵn được tải tự động khi chạy:

| Thành phần | Link |
|---|---|
| CLIP ViT-L/14 (OpenAI, qua open_clip) | https://github.com/mlfoundations/open_clip |
| VAE của Stable Diffusion (môi trường mô phỏng) | https://huggingface.co/stabilityai/sd-vae-ft-mse |
| VAE của SDXL (môi trường mô phỏng) | https://huggingface.co/madebyollin/sdxl-vae-fp16-fix |
| VAE kiểu FLUX (môi trường giữ riêng để chọn checkpoint) | https://huggingface.co/ostris/Flex.1-alpha |

Khử thiên lệch định dạng (debias) theo Grommelt et al. (2024): ảnh AI nén lại JPEG q96; ảnh thật không nén lại, chỉ giữ ảnh vốn là JPEG q96 có hai cạnh 450–550 px.

## Danh sách phiên bản

| Thư mục | Thời điểm | Tóm tắt |
|---|---|---|
| [v01_aigi-detect_goc](versions/v01_aigi-detect_goc) | 28/10 → 01/11/2026 | Bộ code đầy đủ đầu tiên: 5 họ đặc trưng, cổng + V-REx, thân CNN/ViT, có các bản vá tốc độ (fp16, cache, fine-tune CLIP) |
| [v02_aigi-detect-2](versions/v02_aigi-detect-2) | 03/11/2026 | Bản "hội nghị" gọn: `run_conf.py` 48 bước, train SD1.4 12k ảnh, không có ViT report/demo |
| [v03_aigi-detect_10](versions/v03_aigi-detect_10) | 04/11 09:54 | Thêm profile ViT ba giai đoạn, `demo.py`, `vit_report.py`, dùng lại cache CLIP, giới hạn số ảnh train |
| [v04_aigi-detect_zip](versions/v04_aigi-detect_zip) | 04/11 10:28 | Sửa đường dẫn khi dời thư mục dữ liệu từ ổ D sang C; bỏ tải VAE khi ảnh mô phỏng đã đủ |
| [v05_aigi-detect_4](versions/v05_aigi-detect_4) | 04/11 10:37 | Giai đoạn 2 đổi thành "ViT RGB + từng đặc trưng"; thêm profile `vittoiuu` và `chay_vit_toi_uu.bat` |
| [v06_aigi-detect_5](versions/v06_aigi-detect_5) | 04/11 11:02 | Sửa lỗi FP16 trên GTX 16xx (NaN, ảnh đen) cho CLIP và VAE |
| [v07_aigi-detect_6](versions/v07_aigi-detect_6) | 04/11 11:45 | Phát hiện và tạo lại ảnh mô phỏng hỏng; dùng lại ảnh mô phỏng đã có; sắp lại thứ tự chạy `vitnhanh` |
| [v08_aigi-detect_7_vit1_vit2](versions/v08_aigi-detect_7_vit1_vit2) | 04/11 15:31 | Bản đã train xong 10 run ViT (cắt vùng giữa 256): thêm demo, hệ số lr cho cổng, chọn độ chính xác theo GPU |
| [v09_aigi-detect_8_mil](versions/v09_aigi-detect_8_mil) | 09/11 11:21 | Chế độ MIL: nhiều mảnh 256 trên mỗi ảnh, gộp bằng attention; `train_mil.py` |
| [v10_cap_nhat_toan_anh](versions/v10_cap_nhat_toan_anh) | 09/11 12:02 | Bản vá chuyển sang chế độ **toàn ảnh** (cửa sổ trượt 256, bước 128), chỉ gồm các file thay đổi |
| [v11_aigi_final](versions/v11_aigi_final) | 10/11/2026 | **Bản cuối**: SFS-Net toàn ảnh + sửa tràn VRAM + ViT thuần + tổng hợp kết quả + xuất phân tích lỗi |
| [v12_phan_tich_loi](versions/v12_phan_tich_loi) | 10/11/2026 | Kết quả phân tích lỗi của mô hình chính (CSV, không kèm ảnh) |
| [v13_goi_train_4_dac_trung](versions/v13_goi_train_4_dac_trung) | 11/11/2026 | Gói train lại mô hình gộp 4 đặc trưng RGB, WPT, HH, NPR (bỏ FFT và CLIP) trên máy mới |
| [v14_aigi_demo_4_dac_trung](versions/v14_aigi_demo_4_dac_trung) | 11/11/2026 | Kết quả + demo mô hình gộp 4 đặc trưng `VIT3_local4_erm_full_s0` (đã gộp vào v11) |

## Kết quả chính (v11, mô hình `VIT3_all_vrex_final_full_s0`)

Train chỉ trên SD1.4; test 600 ảnh thật + 600 ảnh AI cho mỗi bộ sinh, 8 bộ sinh.

| Bộ test | AUROC | Accuracy (ngưỡng 0,418) |
|---|---|---|
| Test sạch (ảnh AI nén JPEG như ảnh thật) | 0,966 | 90,7% |
| Test gốc (ảnh AI giữ PNG) | 0,952 | 87,8% |

Mô hình gộp 4 đặc trưng (RGB + WPT + HH + NPR, bỏ FFT và CLIP): AUROC 0,915 test sạch, 0,815 test gốc ([`KET_QUA_4_DAC_TRUNG.csv`](versions/v11_aigi_final/KET_QUA_4_DAC_TRUNG.csv)).

Bảng đầy đủ 11 run: [`versions/v11_aigi_final/KET_QUA_TOAN_ANH.md`](versions/v11_aigi_final/KET_QUA_TOAN_ANH.md).

## Có gì trong bản cuối (v11) để tải về chạy

- `src/`, `config.yaml`, `config.local.yaml` (đường dẫn tương đối: `runs/`, `data/`), `requirements.txt`, các file `.bat`.
- `runs/<run>/` của đủ 12 run (gồm cả mô hình gộp 4 đặc trưng): trọng số (tách thành `final.pt.part00`, `part01`, …), `config.json`, `result.json` (ngưỡng τ, điểm VAL), `train.log`, `eval_tiles_clean.json` (kết quả test), `preds_tiles_clean_*.npz` (dự đoán từng ảnh test).
- `lists/`: danh sách ảnh train / VAL / test / môi trường mô phỏng, cần khi train lại hoặc đánh giá lại.
- `paper/`: bảng kết quả.
- `TRONG_SO_SHA256.txt`: mã kiểm tra của từng `final.pt`.

Trọng số mỗi run khoảng 87 MB, vượt giới hạn tải file lên GitHub qua trình duyệt, nên được tách thành các phần khoảng 9,5 MB. **Sau khi tải repo về, chạy một lần** `ghep_trong_so.bat` (hoặc `python ghep_trong_so.py`) để ghép lại `final.pt` và kiểm tra SHA-256.

## Những gì KHÔNG có trong repo

- Ảnh: ảnh train/test, ảnh môi trường mô phỏng (thư mục `aigi-data`), ảnh mẫu demo và ảnh trong phần phân tích lỗi. Ảnh dữ liệu tải lại bằng `src/prepare_data.py` theo các link ở trên.
- Môi trường `.venv` (cài lại bằng `requirements.txt`), cache CLIP (tự tạo lại), các file sao lưu `*.bak*`.
- Trọng số của các bản cũ (v01–v09): các bản đó chỉ để xem lịch sử code.

## Chạy bản cuối

```bash
git clone https://github.com/KaytlynDangDS/aigi-detect.git
cd aigi-detect/versions/v11_aigi_final
python ghep_trong_so.py --xoa                        # ghép trọng số (một lần)
pip install -r requirements.txt                       # cài PyTorch có CUDA theo https://pytorch.org nếu có GPU
python -m src.demo --images anh.jpg thu_muc_anh/ --html demo.html
```

Trên Windows có thể bấm đúp `ghep_trong_so.bat` rồi `chay_demo.bat` (tự tạo `.venv` và cài thư viện; lần đầu tải CLIP khoảng 900 MB).
Demo mô hình gộp 4 đặc trưng: `chay_demo_4_dac_trung.bat <ảnh hoặc thư mục ảnh>` (không cần CLIP). Demo chính tự chọn mô hình chính `VIT3_all_vrex_final_full_s0`; ảnh có xác suất p ≥ 0,418 được kết luận là ảnh AI.

Train lại hoặc đánh giá lại cần dữ liệu ảnh: tải bằng `src/prepare_data.py`, rồi sửa `data_root`, `cache`, `runs` trong `config.local.yaml` cho đúng máy.
