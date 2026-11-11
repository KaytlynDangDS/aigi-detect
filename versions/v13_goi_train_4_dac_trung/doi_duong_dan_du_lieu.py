"""Dùng LẠI ĐÚNG dữ liệu cũ (cùng ảnh, cùng chia train/VAL/test) trên máy mới có thư mục dữ liệu khác.

Các file danh sách lists/*.csv lưu đường dẫn tuyệt đối của máy cũ (ví dụ D:/aigi-data/...). Script này:
  1. Thay tiền tố đường dẫn cũ -> mới trong mọi lists/*.csv (sao lưu bản cũ vào lists_backup_<thời gian>/).
  2. Ghi config.local.yaml trỏ data_root, cache, runs, genimage, forensynths, real_pool về thư mục mới.
  3. Kiểm tra ngẫu nhiên các ảnh trong danh sách cần cho train/đánh giá có tồn tại không.

  python doi_duong_dan_du_lieu.py --cu D:/aigi-data --moi E:/data/aigi-data --dry-run   # xem trước
  python doi_duong_dan_du_lieu.py --cu D:/aigi-data --moi E:/data/aigi-data

Yêu cầu: chép NGUYÊN thư mục dữ liệu cũ sang máy mới (raw/genimage, debiased/, cache/ nếu có), giữ cấu trúc bên trong.
"""
from __future__ import annotations
import argparse, csv, random, shutil, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEED = ["genimage_sd14_train_debiased", "genimage_sd14_trainval_debiased", "genimage_sd14_trainval",
        "genimage_all_val_s600", "genimage_all_val_debiased_s600"]


def norm(p: str) -> str:
    return p.replace("\\", "/").rstrip("/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cu", required=True, help="thư mục dữ liệu trên máy cũ, ví dụ D:/aigi-data")
    ap.add_argument("--moi", required=True, help="thư mục dữ liệu trên máy mới")
    ap.add_argument("--lists", default="lists")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    old, new = norm(a.cu), norm(a.moi)
    lists = (ROOT / a.lists) if not Path(a.lists).is_absolute() else Path(a.lists)
    files = sorted(lists.glob("*.csv"))
    if not files:
        raise SystemExit(f"Không thấy file .csv trong {lists}. Chép thư mục lists/ của máy cũ sang trước.")

    changed = 0
    if not a.dry_run:
        bk = lists.parent / f"lists_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copytree(lists, bk)
        print(f"Đã sao lưu danh sách cũ: {bk}")
    for f in files:
        with open(f, newline="", encoding="utf-8") as h:
            rows = list(csv.reader(h))
        n = 0
        for r in rows[1:]:
            for i, v in enumerate(r):
                vv = norm(v)
                if vv.lower().startswith(old.lower() + "/"):
                    r[i] = new + vv[len(old):]; n += 1
        changed += n
        print(f"{f.name}: {n} đường dẫn")
        if n and not a.dry_run:
            with open(f, "w", newline="", encoding="utf-8") as h:
                csv.writer(h).writerows(rows)

    local = (f"# Ghi bởi doi_duong_dan_du_lieu.py: dữ liệu cũ {old} -> {new}\n"
             f"paths:\n  data_root: {new}\n  cache: {new}/cache\n  runs: {new}/runs\n"
             f"genimage:\n  root: {new}/raw/genimage\n"
             f"forensynths:\n  root: {new}/raw/forensynths\n"
             f"real_pool:\n  imagenet: {new}/raw/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/train/nature\n")
    print("\nconfig.local.yaml:\n" + local)
    if not a.dry_run:
        cl = ROOT / "config.local.yaml"
        if cl.exists():
            shutil.copy2(cl, cl.with_suffix(".yaml.bak"))
        cl.write_text(local, encoding="utf-8")

    # kiểm tra ảnh tồn tại (sau khi đổi; với --dry-run thì tự đổi trong bộ nhớ)
    miss = tot = 0
    for name in NEED:
        if not (lists / f"{name}.csv").exists():
            print(f"[THIẾU DANH SÁCH cần cho train/đánh giá] {name}.csv")
    for f in files:  # mọi danh sách (kể cả môi trường mô phỏng sim_*), mỗi file 20 ảnh ngẫu nhiên
        with open(f, newline="", encoding="utf-8") as h:
            rows = [r for r in csv.DictReader(h) if r.get("path")]
        for r in random.Random(0).sample(rows, min(20, len(rows))):
            p = norm(r["path"]);
            if p.lower().startswith(old.lower() + "/"):
                p = new + p[len(old):]
            tot += 1; miss += not Path(p).exists()
    print(f"\nKiểm tra {tot} ảnh ngẫu nhiên: thiếu {miss}." + (" OK." if tot and not miss else
          " -> kiểm tra lại --moi hoặc đã chép đủ dữ liệu chưa."))
    print(f"Tổng số đường dẫn đã đổi: {changed}" + (" (chưa ghi, đang --dry-run)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
