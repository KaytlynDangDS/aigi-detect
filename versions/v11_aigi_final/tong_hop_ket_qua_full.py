"""Gom kết quả TEST (chấm toàn ảnh) của các run chế độ full + run ViT thuần vào MỘT file:
   KET_QUA_TOAN_ANH.md (bảng) và KET_QUA_TOAN_ANH.csv (số liệu). Có kèm AUROC của run cũ (cắt vùng giữa) để so sánh.
   python tong_hop_ket_qua_full.py            # mặc định 11 run
   python tong_hop_ket_qua_full.py --runs A B # tuỳ chọn
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from src.config import load_config

RUNS = [  # (run full, run cũ để so sánh, mô tả)
    ("VIT1_rgb_deb_full_s0", "VIT1_rgb_deb_s0", "GĐ1 ViT chỉ RGB (dữ liệu sạch)"),
    ("VIT2_wpt_deb_full_s0", "VIT2_wpt_deb_s0", "GĐ2 ViT trên wavelet 16 dải"),
    ("VIT2_hh_deb_full_s0", "VIT2_hh_deb_s0", "GĐ2 ViT trên HH"),
    ("VIT2_npr_deb_full_s0", "VIT2_npr_deb_s0", "GĐ2 ViT trên NPR"),
    ("VIT2_fft_deb_full_s0", "VIT2_fft_deb_s0", "GĐ2 chỉ Fourier (không thân ViT)"),
    ("VIT2_clip_deb_full_s0", "VIT2_clip_deb_s0", "GĐ2 chỉ CLIP (không thân ViT)"),
    ("VIT3_all_erm_full_s0", "VIT3_all_erm_s0", "GĐ3 ViT + tất cả đặc trưng, ERM"),
    ("VIT1_rgb_raw_full_s0", "VIT1_rgb_raw_s0", "GĐ1 ViT chỉ RGB (dữ liệu gốc)"),
    ("VIT3_all_vrex_select_full", "VIT3_all_vrex_select", "GĐ3 chọn cổng + V-REx"),
    ("VIT3_all_vrex_final_full_s0", "VIT3_all_vrex_final_s0", "GĐ3 ViT + tất cả + V-REx (mô hình chính)"),
    ("VIT0_vit_thuan_s0", None, "ViT thuần (ViT-S/16 pretrained, chỉ ảnh RGB, không đặc trưng/CLIP/cổng/MIL)"),
]
GENS = ["sd14", "sd15", "mj", "wukong", "adm", "glide", "vqdm", "biggan"]
LISTS = ["genimage_all_val_s600", "genimage_all_val_debiased_s600"]
LIST_LABEL = {"genimage_all_val_s600": "test gốc", "genimage_all_val_debiased_s600": "test sạch"}


def load_eval(run_dir: Path, names=("eval_tiles_clean.json", "eval_clean.json")):
    for n in names:
        p = run_dir / n
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), n
    return None, None


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--out", default="KET_QUA_TOAN_ANH")
    a = ap.parse_args()
    cfg = load_config(None, [])
    runs_dir = Path(cfg["paths"]["runs"])
    items = [r for r in RUNS if not a.runs or r[0] in a.runs]
    rows_csv, md = [], []
    md.append(f"# KẾT QUẢ TEST — chế độ TOÀN ẢNH (không cắt) + ViT thuần\n")
    md.append(f"Tạo lúc {datetime.now():%Y-%m-%d %H:%M}. Thư mục run: `{runs_dir}`. "
              f"Mỗi bộ test: 600 ảnh thật + 600 ảnh AI cho mỗi bộ sinh (8 bộ sinh). Điểm = chấm cả ảnh "
              f"(cửa sổ trượt + attention với run _full; mọi mảnh gộp trung bình logit với ViT thuần). "
              f"Cột 'cũ' = run cắt vùng giữa 256x256 trước đây (eval_clean.json) để so sánh.\n")
    for lst in LISTS:
        md.append(f"\n## Bộ {LIST_LABEL.get(lst, lst)} (`{lst}`)\n")
        md.append("| Run | Mô tả | AUROC TB | AUROC cũ | AP TB | Acc (ngưỡng VAL) | AUROC seen | AUROC unseen | "
                  + " | ".join(GENS) + " |")
        md.append("|---|---|---|---|---|---|---|---|" + "---|" * len(GENS))
        for run, old, desc in items:
            ev, src = load_eval(runs_dir / run)
            ev_old, _ = load_eval(runs_dir / old, ("eval_clean.json",)) if old else (None, None)
            d = (ev or {}).get(lst) or {}
            do = (ev_old or {}).get(lst) or {}
            m, mo = d.get("mean") or {}, do.get("mean") or {}
            seen, unseen = d.get("mean_seen") or {}, d.get("mean_unseen") or {}
            gens = [(d.get(g) or {}).get("auroc") for g in GENS]
            status = "" if ev else " (chưa có kết quả)"
            md.append(f"| {run} | {desc}{status} | {f(m.get('auroc'))} | {f(mo.get('auroc'))} | {f(m.get('ap'))} | "
                      f"{f(m.get('acc_vt'))} | {f(seen.get('auroc'))} | {f(unseen.get('auroc'))} | "
                      + " | ".join(f(x) for x in gens) + " |")
            rows_csv.append(dict(run=run, mo_ta=desc, bo_test=lst, nguon=src or "", auroc_tb=m.get("auroc"),
                                 auroc_cu=mo.get("auroc"), ap_tb=m.get("ap"), acc_nguong_val=m.get("acc_vt"),
                                 auroc_seen=seen.get("auroc"), auroc_unseen=unseen.get("auroc"),
                                 **{f"auroc_{g}": x for g, x in zip(GENS, gens)}))
    md.append("\n## Thông tin train\n")
    md.append("| Run | Điểm VAL tốt nhất | Epoch tốt nhất | Ngưỡng VAL | Thời gian train (phút) | VRAM đỉnh (GB) | Nhóm giữ |")
    md.append("|---|---|---|---|---|---|---|")
    for run, _, _ in items:
        p = runs_dir / run / "result.json"
        if not p.exists():
            md.append(f"| {run} | chưa có | | | | | |"); continue
        r = json.loads(p.read_text(encoding="utf-8"))
        vs = r.get("val_score"); tt = r.get("train_time_s")
        md.append(f"| {run} | {f(vs) if isinstance(vs, (int, float)) else vs} | {r.get('best_epoch')} | "
                  f"{f(r.get('val_threshold'))} | {f(tt / 60, 0) if tt else '–'} | {f(r.get('peak_mem_gb'), 2)} | "
                  f"{len(r.get('groups') or [])} |")
    out_md, out_csv = Path(a.out + ".md"), Path(a.out + ".csv")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys())); w.writeheader(); w.writerows(rows_csv)
    print(f"Đã ghi {out_md.resolve()} và {out_csv.resolve()}")


if __name__ == "__main__":
    main()
