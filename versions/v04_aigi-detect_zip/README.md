# aigi-detect — Phát hiện ảnh AI dựa trên đặc trưng hình ảnh

Code đi kèm tài liệu **"Hướng dẫn tổng hợp đề tài: Phát hiện ảnh AI dựa trên đặc trưng hình ảnh"**.
Ý tưởng: **mô phỏng dấu vết sinh ảnh từ ảnh thật → mỗi kiểu mô phỏng là một môi trường → chọn các nhóm
đặc trưng ảnh bất biến giữa các môi trường (cổng + V-REx) → train detector gọn** (thân CNN hoặc ViT).

## ▶ BẢN HỘI NGHỊ (rút gọn) — bấm đúp `chay_tat_ca.bat`

Hai cài đặt ở đầu file `.bat`: `DATA_ROOT=C:/aigi-data` (nơi lưu dữ liệu + kết quả) và `N_TRAIN=50000` (50k thật + 50k giả
train SD1.4; bản sạch Grommelt tối đa ~40k thật). File tự chuyển dữ liệu cũ từ `D:\aigi-data` sang C nếu có, tải tiếp phần
còn thiếu, rồi chạy `run_conf.py`: **48 bước tuyến tính trong 6 phần**, đọc file là hiểu từng bước:

| Phần | Làm gì | Ra gì |
|---|---|---|
| 0 | Danh sách ảnh (+5% VAL), khử thiên lệch, 4 môi trường mô phỏng, cache CLIP | `lists/`, `sim_*` |
| 1 | Tinh chỉnh siêu tham số chỉ trên VAL | `runs/tuned.json` |
| 2 | 5 họ đặc trưng (RGB, wavelet, NPR, FFT, CLIP) × dữ liệu gốc / sạch | `F_*` |
| 3 | Cổng + V-REx (3 seed) vs ERM, bản train dữ liệu gốc, CNNSpot, UnivFD | `M_*`, `B_*` |
| 4 | Ablation: cổng không phạt, chọn ngẫu nhiên, ổn định cổng qua seed | `A_*`, `RAND_*`, `STAB_*` |
| 5 | Đánh giá seen/unseen, độ bền, DeLong, bảng, hình | `paper/short/` (4 bảng + 2 hình cho bài) |

Bản đầy đủ cho tạp chí/luận văn (ViT, IRM, GroupDRO, giao thức ProGAN, hiệu năng, phân tích bất biến) vẫn ở `run_all.py`.

## ▶ Bản đầy đủ (Windows): `python run_all.py`

File này tự làm hết: tạo môi trường `.venv` → cài PyTorch có CUDA + thư viện → smoke test → hỏi ổ đĩa (một lần) →
tải dữ liệu `fit75` → kiểm tra → chạy thử ngắn (ghi vào `runs_quick`, tách khỏi kết quả thật) → CHẠY THẬT.
Bị ngắt thì chạy lại file: bước đã xong được bỏ qua. Cần cài sẵn Python 3.11 (tick "Add python.exe to PATH") và driver
NVIDIA. Không cần đăng nhập VS Code.

## ⚑ Ổ đĩa nhỏ (~75 GB trống)? Dùng gói `fit75`

```bash
python run_all.py --prepare-data --data-plan fit75   # tải + LỌC + NÉN ngay khi tải; ổ chỉ giữ ~25 GB dữ liệu
python -m src.prepare_data --usage                   # xem dung lượng từng thư mục
python run_all.py
```

`fit75`: train GenImage SD1.4 ~24k ảnh (bản gốc + bản sạch đúng chuẩn Grommelt: ảnh thật JPEG q96 cạnh 450–550,
ảnh giả nén q96), test 2.000 + 2.000 ảnh mỗi bộ sinh GenImage, OpenFake 2.000 + 2.000; phương pháp chính train trên
dữ liệu SẠCH (`main.data: debiased`), có bản train trên dữ liệu gốc để so với số đã công bố; bảng `DROP` cho thấy mỗi
mô hình sụt bao nhiêu khi bỏ đường tắt JPEG. Tổng ~44 GB kể cả môi trường và kết quả. Không có giao thức 2 (ProGAN).

## 0. CHỈ CẦN CHẠY — một file `run_all.py` làm từ A đến Z

**Câu hỏi của bài:** trong các đặc trưng ảnh (RGB, wavelet, FFT, NPR, CLIP), nhóm nào giúp detector tổng quát hoá sang
bộ sinh chưa thấy, và có tự động chọn được không? (Thiết kế đầy đủ: mục "★ Thiết kế đã chốt" trong tài liệu.)

```bash
python run_all.py --install                    # 1 lần: cài thư viện (cài PyTorch CUDA trước theo pytorch.org)
python run_all.py --smoke                      # thử toàn quy trình trên ảnh giả lập -> SMOKE TEST OK
python -m src.prepare_data --list              # xem các bộ dữ liệu, dung lượng, nguồn (đều miễn phí, không đăng nhập)
python run_all.py --prepare-data --data-plan lite_p2   # TẢI dữ liệu 2 giao thức, 1/3 ảnh train (~150 GB); đủ ổ thì dùng core_p2 (~450 GB)
python run_all.py --check                      # kiểm tra GPU, đường dẫn, ổ đĩa
python run_all.py --quick                      # chạy thử mọi bước thật ngắn để bắt lỗi
python run_all.py                              # CHẠY THẬT (profile core ~78 bước)
```

Các đợt: 0 dữ liệu + mô phỏng + cache · 1 **tinh chỉnh siêu tham số trên VAL** (`src/tune.py`) · 2 khảo sát từng đặc trưng ·
3 phương pháp chính (ConvNeXt + cổng V-REx, 3 seed), dòng ViT, baseline train lại (CNNSpot, UnivFD, Aligned) ·
4 ablation (không cổng, chọn ngẫu nhiên, IRM, GroupDRO, β) · 5 đánh giá TEST một lần, tách bộ sinh đã/chưa mô phỏng,
độ bền, baseline ngoài, DeLong, phân tích, bảng/hình.

Tuỳ chọn: `--stages 1 2`, `--only M_final RAND`, `--list` (xem mọi bước, đã điền tham số tinh chỉnh), `--profile full`
(thêm phần phụ lục ~110 bước), `--prepare-data --data-plan minimal` (bản dữ liệu nhỏ ~40 GB), `--stop-on-error`.
Chạy lại cùng lệnh: bước xong được bỏ qua, run dở tiếp tục từ `last.pt`. Log: `runs/run_all.log`.

**Profile `vit` — ba giai đoạn trên cùng thân ViT** (bài "đặc trưng nào giúp ViT học tốt; gộp + phạt có tốt hơn không"):

```bash
python run_all.py --profile vit --may-yeu     # hoặc sửa dòng cuối chay_tat_ca.bat thành --profile vit
```

GĐ1 `VIT1_rgb_*` (ViT chỉ RGB) · GĐ2 `VIT2_{wpt,hh,fft,npr,clip}_*` (ViT + từng đặc trưng, bản dữ liệu sạch và gốc) ·
GĐ3 `VIT3_all_*` (ViT + tất cả: ERM, +môi trường, cổng + V-REx, đối chứng RAND/IRM/GroupDRO) · đánh giá test gốc + sạch,
từng generator, 4 độ đo (AUROC, AP, Acc@0,5, Acc ngưỡng VAL), độ bền · bảng ra ở `paper/vit/` (`src/vit_report.py`).
Dữ liệu/cache của profile core được dùng lại, kết quả cũ không bị ghi đè. GTX 1650: ~1 ngày.

**Profile `vitnhanh` (mặc định trong `chay_tat_ca.bat`) — xong trong ngày:** cùng 3 giai đoạn nhưng 10 run
(GĐ1 RGB sạch + gốc; GĐ2 5 đặc trưng trên dữ liệu sạch; GĐ3 ERM và cổng + V-REx), test 600 ảnh mỗi (generator, nhãn),
môi trường mô phỏng 4000 ảnh/nhãn, không TUNE (chép `runs/tuned.json` từ máy đã chạy core nếu có), không độ bền.
GTX 1650: ~5-6 giờ (N_TRAIN=12000), ~5,5-6,5 giờ (N_TRAIN=25000). Chạy tiếp `--profile vit` sau để có đủ.

**Demo (đưa ảnh vào → thật/AI):** dùng bất kỳ run nào đã có `final.pt`, không cần dữ liệu GenImage, chạy được trên CPU.

```bash
python -m src.demo --list-runs                                   # xem run đang có
python -m src.demo --images anh.jpg thu_muc_anh/ --html demo.html  # tự chọn run tốt nhất; mở demo.html để trình chiếu
python -m src.demo --run VIT3_all_vrex_final --images thu_muc_anh/  # chỉ định run (sau khi profile vit chạy xong)
```

In ra P(AI) từng ảnh, kết luận theo ngưỡng chọn trên VAL, và mức mở cổng từng nhóm đặc trưng. `--csv ket_qua.csv` để lưu bảng.

**So sánh với các bài báo khác — hai giao thức chuẩn:**
- Giao thức 1: train GenImage SD1.4 → test 8 bộ sinh GenImage (+ Synthbuster, OpenFake, Chameleon).
- Giao thức 2: train ProGAN 4 lớp → test ForenSynths 8 GAN, UnivFD 8 diffusion, AIGCDetect 16 tập, UnivFD 19 tập
  (`--data-plan core_p2` để tải; các run `P_*`).
- `python -m src.compare` (bước `COMPARE`) dựng bảng Acc + AP từng tập con: bài này + mô hình chạy thật (`B_*`, `EXT_*`)
  + số đã công bố của hơn 30 phương pháp trong `reported/` (‡, có nguồn từng dòng). Xem `reported/README.md`,
  `src/baselines/README.md` (20 mô hình: repo, checkpoint, cách xử lý A/B/C/D).

**VAL và TEST — không bao giờ chỉnh tham số trên test:**
- Thư mục "val" của GenImage là **TEST chuẩn**; code chỉ dùng để báo kết quả.
- VAL = 5% ảnh train SD1.4 tách riêng (`genimage_sd14_trainval`) + họ mô phỏng VAE FLUX giữ lại không train
  (`train.val_holdout_env`, mô phỏng "bộ sinh lạ"). Mỗi run chọn epoch tốt nhất theo VAL (`best.pt`).
- `src/tune.py` thử lưới lr, β, λ, ngưỡng cổng, β của IRM, η của GroupDRO, lr của baseline — chọn theo VAL, ghi
  `runs/tuned.json`; các run chính tự dùng giá trị đã chọn.

**Dữ liệu** (`src/prepare_data.py`, mọi nguồn miễn phí): GenImage (HF `jzousz/GenImage`, `nebula/GenImage-arrow`),
COCO 2017, Synthbuster (Zenodo) + RAISE-1k, OpenFake (HF, bộ sinh 2024-2026). Chameleon phải xin qua email (tuỳ chọn).
Cần 7-Zip cho zip nhiều phần: `winget install 7zip.7zip`. Đổi ổ lưu: `python -m src.prepare_data --root E:/aigi-data`.

## 0b. Chuẩn thực nghiệm & tối ưu (đã cài sẵn trong code)

| Hạng mục | Cách làm trong code | Vì sao vẫn đúng chuẩn |
|---|---|---|
| Cache crop (`cache-crops`) | Giải nén mỗi ảnh 1 lần, lưu vùng giữa 256px dạng uint8 | Không resize, không nén lại; chỉ dùng khi train; đánh giá luôn đọc ảnh gốc |
| bf16, channels_last, (tuỳ chọn) torch.compile, AdamW 8-bit | `train.precision/channels_last/compile/optim` | Áp dụng giống nhau cho mọi run |
| Chọn cổng trên 30% dữ liệu | `train.select_frac=0.3` | Mọi run `select` (V-REx, IRM, GroupDRO, ablation) cùng tỉ lệ; `final` dùng đủ dữ liệu |
| Độ bền trên tập con cố định | `eval.max_per_source_robust=2000` + biến thể `clean_sub` | So độ sụt trên CÙNG ảnh; có khoảng tin cậy bootstrap |
| DeLong nhanh | thuật toán theo hạng (Sun & Xu 2014) | Kết quả giống hệt bản chính xác, chạy được với hàng trăm nghìn ảnh |
| Lưu dự đoán | `runs/<run>/preds_clean_<list>.npz` | DeLong / phân tích dùng lại, không chạy lại mô hình |

Thí nghiệm bắt buộc để chứng minh tính mới (tự chạy trong `run_all.py`):

- **Tách bộ sinh đã / chưa có trong mô phỏng** (`eval.sim_overlap`): bảng `paper/tables/generalization_seen_unseen.csv`. Kết luận tổng quát hoá dựa trên cột `mean_unseen`.
- **So với tổng quát hoá miền khác**: `DG_irm_*`, `DG_dro_*` (`--penalty irm|groupdro`), có và không có cổng.
- **Đối chứng chọn ngẫu nhiên** cùng số nhóm: `RAND_final` (`--keep-random`).
- **Aligned Datasets**: `ALIGNED` (ResNet-50, ảnh thật vs tái tạo VAE SD).
- **Ổn định cổng** qua seed: `python -m src.analysis gate-stability`.
- **Bất biến trên mô phỏng → chuyển giao sang bộ sinh thật**: `python -m src.analysis invariance-transfer` (tương quan Spearman trên 27 nhóm, hình `paper/figures/invariance_transfer.png`).
- **Hiệu năng**: `paper/tables/efficiency.csv` (tham số, FLOPs gồm cả CLIP, ảnh/giây, VRAM, giờ train).

**Baseline chạy bằng code gốc của tác giả** (AIDE, C2P-CLIP, DRCT, FatFormer, B-Free, NPR gốc, SAFE gốc...):

1. `run_all.py` đợt 5 đã xuất danh sách ảnh test vào `ext_lists/<danh sách>.txt`.
2. Chạy code/checkpoint của tác giả trên đúng các ảnh đó, ghi CSV 2 cột `path,score` (score = xác suất ảnh giả, logit cũng được).
3. Đặt vào `ext_scores/<TÊN>/<danh sách>.csv`, ví dụ `ext_scores/AIDE/test_chameleon.csv`, rồi chạy lại `python run_all.py --stages 5`.
   Kết quả xuất hiện như run `EXT_<TÊN>` trong mọi bảng, cùng độ đo, cùng cách chia seen/unseen, dùng được cho DeLong.

## 1. Cài đặt (mục 3 tài liệu)

```bash
nvidia-smi                                   # phải thấy GPU NVIDIA
conda create -n aigi python=3.11 -y && conda activate aigi
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # chọn đúng CUDA trên pytorch.org
pip install -r requirements.txt
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Mở thư mục này bằng VS Code → chọn interpreter `aigi` (Ctrl+Shift+P → *Python: Select Interpreter*).
Trên Windows nên dùng WSL2 (extension *WSL*), mở project trong WSL.

## 2. Kiểm tra nhanh (không cần dữ liệu thật)

```bash
python tests/smoke_test.py            # ~2-5 phút trên CPU: chạy hết quy trình trên ảnh giả lập
```

Thấy `SMOKE TEST OK` là code chạy được trên máy. Trong VS Code: tab *Run and Debug* → "Smoke test".

## 3. Cấu hình

Sửa `config.yaml`:

- `paths.*`: nơi để dữ liệu lớn, cache, kết quả (SSD lớn).
- `genimage.generators`: **kiểm tra lại tên thư mục từng bộ sinh sau khi giải nén GenImage.**
- `test_benchmarks`, `real_pool`: đường dẫn các benchmark test và kho ảnh thật.
- Ghi đè nhanh từ dòng lệnh: `--set train.batch_size=32 train.epochs=3`.

## 4. Cấu trúc

```
config.yaml          cấu hình chung
src/data.py          danh sách ảnh, khử thiên lệch JPEG/kích thước, Dataset crop gốc      (mục 5)
src/simulate.py      ngân hàng mô phỏng: upsampling ngẫu nhiên, VAE SD/SDXL/SD3/FLUX      (mục 6)
src/features.py      nhóm đặc trưng RGB, HH, wavelet packet, NPR, FFT, CLIP; cache CLIP   (mục 7)
src/models.py        GatedDetector (thân CNN/ViT/timm), mô hình mạnh: ResNet-50, ConvNeXt, DINOv2, CLIP fine-tune (mục 8)
src/train.py         train ERM / V-REx + cổng, 2 giai đoạn select -> final, resume        (mục 8)
src/train_lr.py      đặc trưng thủ công + Logistic Regression (E2)
src/evaluate.py      AUROC/AP/Acc theo bộ sinh, độ bền, kiểm tra thiên lệch, bảng, profile (mục 9)
src/plots.py         hình: bản đồ cổng, ma trận chuyển giao, đường cong độ bền
src/analysis.py      ổn định cổng qua seed; tương quan bất biến (mô phỏng) -> chuyển giao (bộ sinh thật)
src/tune.py          tinh chỉnh siêu tham số tự động, chỉ dựa trên VAL
src/compare.py       bảng so sánh với bài báo khác (chạy thật + số công bố), 5 giao thức
reported/            số liệu đã công bố, có nguồn + ghi chú bất thường
src/prepare_data.py  tải / giải nén / sắp xếp dữ liệu từ nguồn miễn phí, ghi config.local.yaml
tests/test_prepare.py kiểm tra logic chuẩn bị dữ liệu không cần mạng
src/baselines/       hướng dẫn nối baseline (NPR, SAFE, AIDE, ...)
run_all.py           MỘT FILE CHẠY TẤT CẢ (A-Z)   scripts/run_all.sh|ps1: bản shell cũ, tương đương
tests/smoke_test.py  kiểm tra toàn bộ quy trình trên dữ liệu giả lập
```

## 5. Chạy thực nghiệm (mục 10)

```bash
bash scripts/run_all.sh 0      # chuẩn bị: danh sách, khử thiên lệch, cache CLIP
bash scripts/run_all.sh 1      # E0-E3, V1, V2  (nhìn kết quả trước khi đi tiếp)
bash scripts/run_all.sh 2      # mô phỏng + N1 (ma trận chuyển giao)
bash scripts/run_all.sh 3      # phương pháp chính N2-N4, V3
bash scripts/run_all.sh 4      # ablation, hiệu quả dữ liệu, ProGAN, N5
bash scripts/run_all.sh 5      # đánh giá 6 benchmark + độ bền + bảng + hình
```

Windows: `.\scripts\run_all.ps1 -Stages 0,1`. Chạy dài trên Linux/WSL: dùng `tmux`.

Mỗi run ghi `runs/<exp>/` gồm `config.json`, `train.log`, `last.pt`, `final.pt`, `result.json`
(+ `eval_*.json` khi đánh giá thêm). Chạy lại cùng lệnh: run đã xong được bỏ qua, run dở tiếp tục từ `last.pt`.

## 6. Một số lệnh lẻ

```bash
python -m src.train --exp E1_npr_raw --features npr                         # NPR, ERM
python -m src.train --exp N2_vrex --mode a --envs all --beta 10 --lam 1e-3 --stage select
python -m src.train --exp N2_final --mode a --envs all --stage final --keep-from N2_vrex --seeds 0 1 2
python -m src.train --exp V1_vit_npr --trunk vit --features npr             # thân ViT
python -m src.train --exp V2_vit_rgb --trunk vit_rgb --pretrained 1         # ViT pretrained trên RGB
# mô hình mạnh từ khảo sát (mục 8.6): resnet50 | convnext | dinov2 | clip_ft | timm:<tên> | rgb:<tên>
python -m src.train --exp S_convnext --trunk convnext --pretrained 1 --set train.lr=1e-4
python -m src.train --exp S_clip_ft --trunk clip_ft --set train.clip_ft_blocks=2 train.lr=2e-5 train.batch_size=32
python -m src.train --exp S_gated_convnext_vrex --trunk timm:convnext_tiny.fb_in22k --pretrained 1 --mode b --envs all --beta 10 --lam 1e-3 --stage select
python -m src.evaluate run --runs "N2_final_s*" --lists genimage_all_val test_chameleon --robust all
python -m src.evaluate tables --out paper/tables
python -m src.plots gates --run N2_vrex
```

## 7. Lưu ý

- Tải VAE SD3/FLUX từ Hugging Face có thể cần `huggingface-cli login` và chấp nhận giấy phép trên trang model.
- Thiếu VRAM: giảm `train.batch_size`, `simulate --batch`; ViT dùng `train.lr=1e-4`.
- Windows native: nếu DataLoader treo, đặt `--set train.num_workers=0` hoặc dùng WSL2.
- Đã kiểm tra bằng `tests/smoke_test.py` trên CPU với dữ liệu giả lập; chưa chạy trên dữ liệu thật và GPU —
  hãy chạy smoke test trên máy bạn trước, sau đó thử đợt 1 với `--set train.epochs=1 train.steps_per_epoch=100`.
