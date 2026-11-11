"""Tiện ích chung: thiết bị, seed, log, đọc/ghi danh sách ảnh."""
from __future__ import annotations

import csv
import json
import logging
import os
import time
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LIST_FIELDS = ["path", "label", "env", "source", "split"]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_FP16_FAST: bool | None = None


def fp16_is_fast(log=None) -> bool:
    """fp16 trên GPU này có NHANH hơn fp32 không?
    GTX 1650/1630 (TU117) không có tensor core: nhân ma trận fp16 CHẬM hơn fp32 3-8 lần dù PyTorch vẫn "hỗ trợ"
    (ViT-L 2,1 so với 9,1 ảnh/giây; ConvNeXt/ResNet train chậm 3 lần). Đo một lần mỗi tiến trình (~0,3 s).
    Ghi đè bằng biến môi trường AIGI_FP16=0 (ép fp32) hoặc AIGI_FP16=1 (ép fp16)."""
    global _FP16_FAST
    if _FP16_FAST is None:
        env = os.environ.get("AIGI_FP16")
        if env in ("0", "1"):
            _FP16_FAST = env == "1"
        elif not torch.cuda.is_available():
            _FP16_FAST = False
        else:
            def _t(dt, n=1024, k=8):
                a = torch.randn(n, n, device="cuda", dtype=dt)
                b = torch.randn(n, n, device="cuda", dtype=dt)
                for _ in range(2):
                    a @ b
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(k):
                    a @ b
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) / k
            t32, t16 = _t(torch.float32), _t(torch.float16)
            _FP16_FAST = t16 < 0.9 * t32
            (log or logging.getLogger("aigi")).info(
                f"Đo GEMM 1024^3: fp32 {t32 * 1e3:.1f} ms | fp16 {t16 * 1e3:.1f} ms -> dùng "
                + ("fp16" if _FP16_FAST else "fp32 (GPU không có tensor core, fp16 chậm hơn)"))
    return _FP16_FAST


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    logger.addHandler(h)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def write_list(rows: list[dict], path: str | Path):
    """rows: dict có path,label,env,source,split."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LIST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LIST_FIELDS})


def read_list(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["env"] = int(r["env"]) if r.get("env", "") != "" else 0
    return rows


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).resolve().parents[1]).decode().strip()
    except Exception:
        return "unknown"


def save_json(obj, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
