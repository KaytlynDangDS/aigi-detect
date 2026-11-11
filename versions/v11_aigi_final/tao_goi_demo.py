"""Đóng gói DEMO chế độ toàn ảnh: gom code + cấu hình + run (_full, ViT thuần) + kết quả vào 1 thư mục rồi nén zip.
   python tao_goi_demo.py                 # -> ../../aigi_demo_toan_anh/ + aigi_demo_toan_anh.zip (mọi run có final.pt)
   python tao_goi_demo.py --nhe           # chỉ kèm final.pt của 3 run demo dùng (chính + CLIP + RGB) -> nhẹ hơn
   python tao_goi_demo.py --kem-clip      # kèm trọng số CLIP ViT-L/14 (1,6 GB) để máy demo không cần tải
   python tao_goi_demo.py --dry-run       # chỉ liệt kê
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path("C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-data")
BUNDLE_OLD = Path("C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-detect_8")  # gói demo cũ: chay_demo.bat, demo_anh, hướng dẫn
OUT = Path("C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi_demo_toan_anh")

RUNS = ["VIT1_rgb_deb_full_s0", "VIT2_wpt_deb_full_s0", "VIT2_hh_deb_full_s0", "VIT2_npr_deb_full_s0", "VIT2_fft_deb_full_s0",
        "VIT2_clip_deb_full_s0", "VIT3_all_erm_full_s0", "VIT1_rgb_raw_full_s0", "VIT3_all_vrex_select_full",
        "VIT3_all_vrex_final_full_s0", "VIT0_vit_thuan_s0"]
DEMO_RUNS = ["VIT3_all_vrex_final_full_s0", "VIT2_clip_deb_full_s0", "VIT1_rgb_deb_full_s0"]  # src/demo.py tự chọn 3 run này
FILES_HERE = ["config.yaml", "requirements.txt", "environment.yml", "README.md", "train_mil.py", "chay_train_mil.bat",
              "train_vit_thuan.py", "chay_train_vit_thuan.bat", "tong_hop_ket_qua_full.py", "tao_goi_demo.py",
              "CAP_NHAT_TOAN_ANH.txt", "SUA_LOI_TRAN_VRAM_FULL.txt", "KET_QUA_TOAN_ANH.md", "KET_QUA_TOAN_ANH.csv",
              "train_mil_full.log", "train_vit_thuan.log"]
FILES_OLD = ["chay_demo.bat", "HUONG_DAN_DEMO.txt", "DANH_SACH_RUN.txt", "config.local.yaml"]
DIRS_HERE = ["lists", "scripts", "tests", "paper"]
DIRS_OLD = ["demo_anh"]
RUN_FILES = ["config.json", "result.json", "train.log", "eval_tiles_clean.json", "eval_clean.json"]


def copy(src: Path, dst: Path, dry, log):
    if not src.exists():
        log.append(f"  [thiếu] {src}"); return
    log.append(f"  {src} -> {dst.relative_to(OUT)}")
    if dry:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*"))
    else:
        shutil.copy2(src, dst)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhe", action="store_true"); ap.add_argument("--kem-clip", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    log = []
    if OUT.exists() and not a.dry_run:
        shutil.rmtree(OUT)
    copy(HERE / "src", OUT / "src", a.dry_run, log)
    for f in FILES_HERE: copy(HERE / f, OUT / f, a.dry_run, log)
    for d in DIRS_HERE: copy(HERE / d, OUT / d, a.dry_run, log)
    for f in FILES_OLD: copy(BUNDLE_OLD / f, OUT / f, a.dry_run, log)
    for d in DIRS_OLD: copy(BUNDLE_OLD / d, OUT / d, a.dry_run, log)
    for r in RUNS:
        for f in RUN_FILES: copy(DATA / "runs" / r / f, OUT / "runs" / r / f, a.dry_run, log)
        for p in sorted((DATA / "runs" / r).glob("preds_tiles_clean_*.npz")) if (DATA / "runs" / r).exists() else []:
            copy(p, OUT / "runs" / r / p.name, a.dry_run, log)
        if not a.nhe or r in DEMO_RUNS:
            copy(DATA / "runs" / r / "final.pt", OUT / "runs" / r / "final.pt", a.dry_run, log)
    if a.kem_clip:
        copy(DATA / "hf_cache" / "hub" / "models--timm--vit_large_patch14_clip_224.openai",
             OUT / "hf_cache" / "hub" / "models--timm--vit_large_patch14_clip_224.openai", a.dry_run, log)
    if not a.dry_run:
        (OUT / "_sao_luu_truoc_full_anh").mkdir(exist_ok=True)
        for p in (HERE / "_sao_luu_truoc_full_anh").glob("*"):
            copy(p, OUT / "_sao_luu_truoc_full_anh" / p.name, False, log)
        zp = shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
        log.append(f"ZIP: {zp} ({Path(zp).stat().st_size / 2**20:.0f} MB)")
    print("\n".join(log))


if __name__ == "__main__":
    main()
