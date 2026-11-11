# Số liệu đã công bố (dùng cho bảng so sánh với các bài báo khác)

Mỗi file là một giao thức, mỗi dòng ghi rõ **nguồn (bài báo + số bảng)**. `canonical = 1` là dòng được đưa vào bảng
so sánh (khi nhiều bài báo báo khác nhau cho cùng phương pháp, chọn nguồn gốc/được dùng nhiều nhất; các nguồn khác giữ
lại với `canonical = 0` để bạn đối chiếu). `note` ghi các điểm bất thường trong chính bài báo.

| File | Giao thức | Tập test | Độ đo | Nguồn chính |
|---|---|---|---|---|
| `genimage_sd14.csv` | Train GenImage SD1.4 | 8 bộ sinh GenImage | Acc (NPR có thêm AP) | GenImage T3, DRCT T2, C2P-CLIP T3, AIDE T4, Effort T9, NPR README, PPL T1, IAPL T3 |
| `progan_forensynths8.csv` | Train ProGAN (1/2/4 lớp) | 8 GAN ForenSynths | Acc, AP | NPR T1, FreqNet T1, FatFormer T1, SAFE T1 |
| `progan_ojha8.csv` | Train ProGAN 4 lớp | 8 tập diffusion UnivFD | Acc, AP | NPR T4, SAFE T3 |
| `progan_ojha10.csv` | Train ProGAN 4 lớp | 10 tập (thêm PNDM, VQ-Diffusion) | Acc, AP | FatFormer T2 — trung bình KHÔNG so được với bảng 8 tập |
| `progan_univfd19.csv` | Train ProGAN | 19 tập UnivFD | Acc, AP | C2P-CLIP T1–2, Effort T2–3 |
| `progan_aigcdetect16.csv` | Train ProGAN | 16 tập AIGCDetectBenchmark | Acc | AIDE T3 |

Cách thu thập (10/2026): đọc bảng từ arXiv HTML/PDF, README chính thức, ảnh bảng trong repo; mọi trung bình in sẵn được
tính lại từ các ô để phát hiện lỗi. Điểm bất thường đã phát hiện (ghi trong `note`):
- Effort T9: mAcc in 91.1 nhưng 8 ô trung bình 90.09 (đã đối chiếu ảnh bảng gốc trong repo).
- AIDE T4: PatchCraft trung bình in 82.30, tính lại 82.36.
- DRCT/ConvB BigGAN: bài in 58.81, README chính thức sửa thành 59.81.
- UnivFD trên GenImage: DRCT 79.45, C2P-CLIP 88.8, AIDE 73.29 — ba bài ba kết quả -> dùng kết quả tự chạy `B_univfd`.
- C2P-CLIP T3 (Deepfake/Camera): ô SDv1.4 = 90.9 cần đối chiếu PDF trước khi trích.
- Giao thức ProGAN: C2P-CLIP ghi train 4 lớp nhưng chép baseline của Ojha (20 lớp); Effort ghi 20 lớp nhưng chép bảng
  C2P-CLIP. Trong bài nên ghi rõ "số do tác giả báo cáo, thiết lập train có thể khác".
- PPL, IAPL: hiện chỉ có trung bình — chép số từng bộ sinh từ bảng gốc trước khi đưa vào bảng chính.

**Trước khi nộp bài, mở PDF gốc kiểm tra lại từng con số bạn trích** (số liệu ở đây được trích tự động, có thể sai sót).
Số chép (‡) không có dự đoán từng ảnh nên không dùng cho kiểm định DeLong; khi so sánh thống kê, dùng các baseline chạy
thật (`B_*`, `EXT_*`).
