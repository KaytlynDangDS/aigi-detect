"""Kiểm tra vì sao GPU chạy chậm — tách riêng: sức tính GPU, CLIP trên ảnh giả, đọc ảnh từ ổ.

  .venv\\Scripts\\python scripts\\kiem_tra_gpu.py

Mất khoảng 1-2 phút. Gửi toàn bộ phần in ra cho Claude.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"(không chạy được: {e})"


print("=" * 70)
print("PyTorch", torch.__version__, "| CUDA", torch.version.cuda, "| có GPU:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("KHÔNG thấy GPU -> cài lại PyTorch bản CUDA.")
dev = torch.device("cuda")
p = torch.cuda.get_device_properties(0)
print("GPU:", p.name, f"| VRAM {p.total_memory / 1e9:.1f} GB")

print("\n--- nvidia-smi: tiến trình đang dùng GPU, xung nhịp, công suất, lý do hạ xung ---")
print(sh(["nvidia-smi", "--query-gpu=pstate,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,utilization.gpu",
          "--format=csv"]))
print(sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]))
print(sh(["nvidia-smi", "-q", "-d", "PERFORMANCE"]))


def bench_matmul(dtype, n=4096, it=20):
    a = torch.randn(n, n, device=dev, dtype=dtype); b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(it):
        a @ b
    torch.cuda.synchronize()
    return 2 * n ** 3 * it / (time.time() - t) / 1e12


print("\n--- 1. Sức tính GPU (GTX 1650 bình thường: FP32 ~2,5-3 TFLOPS) ---")
f32, f16 = bench_matmul(torch.float32), bench_matmul(torch.float16)
print(f"FP32: {f32:.2f} TFLOPS | FP16: {f16:.2f} TFLOPS")

print("\n--- 2. CLIP ViT-L/14 trên ảnh ngẫu nhiên (không đọc ổ) ---")
from src.features import ClipEncoder  # noqa: E402
enc = ClipEncoder("ViT-L-14", "openai", dev)
x = torch.rand(32, 3, 256, 256)
enc(x); torch.cuda.synchronize(); t = time.time()
for _ in range(3):
    enc(x)
torch.cuda.synchronize()
clip_rate = 96 / (time.time() - t)
print(f"CLIP: {clip_rate:.1f} ảnh/s | VRAM đỉnh {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

print("\n--- 3. Đọc ảnh từ ổ (không dùng GPU) ---")
read_rate = None
try:
    from torch.utils.data import DataLoader
    from src.config import load_config, lists_dir
    from src.data import ImageListDataset
    from src.utils import read_list
    cfg = load_config()
    rows = read_list(lists_dir(cfg) / "genimage_sd14_train.csv")[:512]
    for w in (0, 4):
        dl = DataLoader(ImageListDataset(rows, crop=256, train=False), batch_size=32, num_workers=w)
        t = time.time(); n = 0
        for xb, *_ in dl:
            n += len(xb)
        read_rate = n / (time.time() - t)
        print(f"num_workers={w}: {read_rate:.1f} ảnh/s")
except Exception as e:
    print("Không đo được:", e)

print("\n--- KẾT LUẬN ---")
if f32 < 1.0:
    print("GPU tính quá chậm so với GTX 1650 (bị hạ xung). Thường do: máy laptop đang chạy PIN hoặc chế độ tiết kiệm điện;"
          " Windows Power mode = Best power efficiency; phần mềm NVIDIA/hãng máy đặt chế độ Silent/Quiet.\n"
          "-> Cắm sạc, Settings > System > Power > Power mode = Best performance, chế độ Performance/Turbo trong phần mềm hãng.")
elif clip_rate < 8:
    print("Sức tính GPU bình thường nhưng CLIP chậm -> gửi kết quả này cho Claude.")
elif read_rate is not None and read_rate < 15:
    print("GPU ổn, ĐỌC ẢNH chậm (ổ/CPU/antivirus). -> Thêm thư mục D:\\aigi-data vào Exclusions của Windows Defender.")
else:
    print("GPU và đọc ảnh đều ổn khi chạy riêng -> lúc chạy thật có chương trình khác tranh GPU (xem danh sách tiến trình ở trên).")
