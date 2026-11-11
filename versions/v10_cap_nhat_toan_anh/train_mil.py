"""Train + test lại các run ViT trên ảnh kích thước bất kỳ, các vùng 256x256 được LIÊN KẾT bằng MIL.

Hai chế độ (--mode):
  full (mặc định): KHÔNG cắt ảnh. Đặc trưng RGB/HH/WPT/NPR tính trên cả ảnh; cửa sổ 256x256 trượt chồng lấn (bước 128)
                   trên bản đồ đặc trưng; FFT (cửa sổ Hann) + CLIP tính trên cả ảnh. Run mới đuôi _full.
  tile           : cắt mảnh 256x256 rồi mới tính đặc trưng (cách trước). Run mới đuôi _mil.

Mỗi run cũ trong runs/ được train lại với ĐÚNG cấu hình đã lưu (config.json), chỉ đổi:
  - train.mil.enable = true   : mỗi ảnh lấy tối đa K mảnh ngẫu nhiên trên toàn ảnh, gộp bằng lớp chú ý -> 1 điểm/ảnh
  - cache.use = false         : đọc ảnh đầy đủ (cache cũ chỉ lưu vùng giữa)
Tên run mới: <tên cũ>_full hoặc _mil (ví dụ VIT3_all_vrex_final_full_s0). Run cũ giữ nguyên để so sánh.
Sau khi train: tự đánh giá trên test gốc + test sạch (600 ảnh mỗi bộ sinh mỗi nhãn), chấm điểm toàn ảnh.

  python train_mil.py                       # train + test cả 10 run (theo đúng thứ tự: select trước final)
  python train_mil.py --runs VIT3_all_vrex_select VIT3_all_vrex_final_s0   # chỉ vài run
  python train_mil.py --eval-only           # chỉ đánh giá lại các run *_mil đã có
  python train_mil.py --dry-run             # in kế hoạch, không chạy
  python train_mil.py --old-tiles           # thêm: đánh giá run CŨ ở chế độ toàn ảnh (chọn lại ngưỡng trên VAL trước)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import deepcopy, load_config
from src.evaluate import cmd_retune_thr, cmd_run

ORDER = ["VIT1_rgb_deb_s0", "VIT2_wpt_deb_s0", "VIT2_hh_deb_s0", "VIT2_npr_deb_s0", "VIT2_fft_deb_s0", "VIT2_clip_deb_s0",
         "VIT3_all_erm_s0", "VIT1_rgb_raw_s0", "VIT3_all_vrex_select", "VIT3_all_vrex_final_s0"]
TEST_LISTS = ["genimage_all_val_s600", "genimage_all_val_debiased_s600"]


def mil_name(run: str, suffix: str = "_full") -> str:
    if run[-3:-1] == "_s" and run[-1].isdigit():
        return f"{run[:-3]}{suffix}{run[-3:]}"
    return f"{run}{suffix}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=ORDER)
    ap.add_argument("--mode", choices=["full", "tile"], default="full",
                    help="full: không cắt, đặc trưng toàn ảnh + cửa sổ trượt (mặc định) | tile: cắt mảnh như bản trước")
    ap.add_argument("--tiles-train", type=int, help="số mảnh/cửa sổ mỗi ảnh khi train (mặc định theo config: 4)")
    ap.add_argument("--stride", type=int, help="full: bước trượt cửa sổ, pixel (mặc định 128)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--old-tiles", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="train lại cả run _mil đã có result.json")
    a = ap.parse_args()
    cur = load_config(None, [])
    runs_dir = Path(cur["paths"]["runs"])
    runs = [r for r in ORDER if r in a.runs] + [r for r in a.runs if r not in ORDER]
    from src.train import train_one
    suffix = "_full" if a.mode == "full" else "_mil"
    new = []
    for run in runs:
        f = runs_dir / run / "config.json"
        if not f.exists():
            print(f"[bỏ qua] không có {f}"); continue
        c = json.loads(f.read_text(encoding="utf-8"))
        c["paths"], c["eval"] = deepcopy(cur["paths"]), deepcopy(cur["eval"])
        c.setdefault("cache", {})["use"] = False
        t = c["train"]
        t["mil"] = deepcopy(cur["train"].get("mil") or {"enable": True, "tiles_train": 4, "attn_dim": 128})
        t["mil"]["enable"] = True
        t["mil"]["feature_mode"] = a.mode
        if a.tiles_train:
            t["mil"]["tiles_train"] = t["mil"]["windows_train"] = a.tiles_train
        if a.stride:
            t["mil"]["stride"] = a.stride
        t["full_image_crop"] = True
        t["test_lists"] = []  # đánh giá riêng ở dưới trên test rút gọn (giống các run cũ)
        if t.get("keep_from"):
            t["keep_from"] = mil_name(t["keep_from"], suffix)
        name = mil_name(run, suffix)
        new.append(name)
        print(f"[{'đánh giá' if a.eval_only else 'train'}] {run} -> {name} | stage {t.get('stage')} | "
              f"đặc trưng {c.get('features')} | dữ liệu {c.get('data_variant')} | chế độ {a.mode} | "
              f"K={t['mil'].get('windows_train' if a.mode == 'full' else 'tiles_train', 4)}"
              + (f" | keep_from {t['keep_from']}" if t.get("keep_from") else ""))
        if not a.dry_run and not a.eval_only:
            train_one(c, name, force=a.force)
    if a.dry_run:
        return
    ev = deepcopy(cur); ev["eval"]["mode"] = "tiles"
    have = [n for n in new if (runs_dir / n / "final.pt").exists()]
    if have:
        cmd_run(ev, have, TEST_LISTS, False)  # -> runs/<run>/eval_tiles_clean.json + preds_tiles_clean_*.npz
    if a.old_tiles:
        old = [r for r in runs if (runs_dir / r / "final.pt").exists()]
        cmd_retune_thr(ev, old)
        cmd_run(ev, old, TEST_LISTS, False)
    print("Xong. Bảng tổng hợp: python -m src.evaluate tables --out paper/tables")


if __name__ == "__main__":
    main()
