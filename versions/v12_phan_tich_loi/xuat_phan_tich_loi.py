"""Xuất bộ phân tích lỗi của một run: CSV dự đoán từng ảnh + copy ảnh bị đoán sai (kèm ảnh đúng tự tin để đối chiếu).
   python xuat_phan_tich_loi.py                                  # mô hình chính
   python xuat_phan_tich_loi.py --run VIT0_vit_thuan_s0 --out ../phan_tich_loi_vit_thuan
Kết quả (--out, mặc định ../aigi_phan_tich_loi):
   du_doan_tat_ca.csv      mọi ảnh test: bộ test, nguồn (bộ sinh), nhãn, điểm AI, dự đoán, đúng/sai, loại lỗi, đường dẫn gốc
   loi.csv                 chỉ ảnh sai, xếp theo mức sai (điểm xa ngưỡng nhất lên đầu)
   tong_ket_loi.csv        số ảnh / số sai / tỉ lệ sai theo (bộ test, nguồn, nhãn)
   anh/<bo_test>/<loai_loi>/<nguon>/<diem>_<ten>.ext
        loai_loi: THAT_bi_doan_AI (dương tính giả) | AI_bi_doan_THAT (bỏ sót)
                  doi_chung_dung/... : vài ảnh đúng tự tin nhất mỗi nguồn để so sánh
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LISTS = {"genimage_all_val_s600": "test_goc", "genimage_all_val_debiased_s600": "test_sach"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="VIT3_all_vrex_final_full_s0")
    ap.add_argument("--out", default=str(HERE.parent / "aigi_phan_tich_loi"))
    ap.add_argument("--thr", type=float, help="ngưỡng (mặc định: ngưỡng VAL trong result.json)")
    ap.add_argument("--doi-chung", type=int, default=5, help="số ảnh đúng tự tin mỗi (nguồn, nhãn) để đối chiếu")
    ap.add_argument("--khong-copy-anh", action="store_true")
    a = ap.parse_args()
    rd = HERE / "runs" / a.run
    thr = a.thr if a.thr is not None else float(json.loads((rd / "result.json").read_text(encoding="utf-8"))["val_threshold"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for lst, tag in LISTS.items():
        f = rd / f"preds_tiles_clean_{lst}.npz"
        if not f.exists():
            print(f"[thiếu] {f}"); continue
        z = np.load(f, allow_pickle=False)
        for path, p, y, src in zip(z["path"], z["prob"], z["label"], z["source"]):
            p, y = float(p), int(y)
            pred = int(p >= thr)
            loai = "dung" if pred == y else ("THAT_bi_doan_AI" if y == 0 else "AI_bi_doan_THAT")
            rows.append(dict(bo_test=tag, nguon=str(src), nhan="AI" if y else "THAT", diem_AI=round(p, 5),
                             du_doan="AI" if pred else "THAT", dung_sai="dung" if pred == y else "SAI", loai_loi=loai,
                             do_lech_nguong=round(abs(p - thr), 5), duong_dan=str(path)))
    cols = list(rows[0].keys())
    with open(out / "du_doan_tat_ca.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
    loi = sorted([r for r in rows if r["dung_sai"] == "SAI"], key=lambda r: -r["do_lech_nguong"])
    with open(out / "loi.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(loi)
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["bo_test"], r["nguon"], r["nhan"]); agg[k][0] += 1; agg[k][1] += r["dung_sai"] == "SAI"
    with open(out / "tong_ket_loi.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["bo_test", "nguon", "nhan", "so_anh", "so_sai", "ti_le_sai"])
        for (b, s, n), (c, e) in sorted(agg.items()):
            w.writerow([b, s, n, c, e, round(e / c, 4)])
    copied = missing = 0
    if not a.khong_copy_anh:
        chosen = [(r, r["loai_loi"]) for r in loi]
        groups = defaultdict(list)
        for r in rows:
            if r["dung_sai"] == "dung":
                groups[(r["bo_test"], r["nguon"], r["nhan"])].append(r)
        for k, g in groups.items():
            g.sort(key=lambda r: -r["do_lech_nguong"])
            chosen += [(r, f"doi_chung_dung/{r['nhan']}") for r in g[:a.doi_chung]]
        for r, sub in chosen:
            src = Path(r["duong_dan"])
            if not src.exists():
                missing += 1; continue
            dst = out / "anh" / r["bo_test"] / sub / r["nguon"] / f"{r['diem_AI']:.3f}_{src.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst); copied += 1
    (out / "DOC_TRUOC.txt").write_text(
        f"Run: {a.run} | ngưỡng {thr:.4f} (điểm AI >= ngưỡng -> đoán AI)\n"
        f"Tổng {len(rows)} dự đoán, sai {len(loi)}. Ảnh đã copy: {copied} (không tìm thấy: {missing}).\n"
        "Files: du_doan_tat_ca.csv (mọi ảnh), loi.csv (ảnh sai, sai nặng nhất lên đầu), tong_ket_loi.csv (tỉ lệ sai theo nguồn).\n"
        "Ảnh: anh/<test_goc|test_sach>/<THAT_bi_doan_AI|AI_bi_doan_THAT|doi_chung_dung>/<nguồn>/<điểm>_<tên file>\n"
        "Lưu ý: mỗi bộ sinh có 600 ảnh THẬT riêng (ImageNet, không trùng giữa các bộ sinh).\n",
        encoding="utf-8")
    print(f"ngưỡng {thr:.4f} | {len(rows)} dự đoán | sai {len(loi)} | copy {copied} ảnh, thiếu {missing} -> {out}")


if __name__ == "__main__":
    main()
