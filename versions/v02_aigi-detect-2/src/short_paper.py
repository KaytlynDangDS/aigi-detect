"""Gom đúng bảng/hình cho BÀI HỘI NGHỊ RÚT GỌN (hạng B) từ kết quả đã có — không chạy lại gì.

  python -m src.short_paper --out paper/short

Đầu ra (paper/short/):
  table1_features.csv/.tex   5 họ đặc trưng: AUROC seen / unseen trên test sạch, và DROP (Acc gốc - Acc sạch)
  table2_main.csv/.tex       Phương pháp chính vs ERM, cổng không phạt, chọn ngẫu nhiên, CNNSpot, UnivFD (mean±std, 3 seed) + p DeLong
  table3_published.csv/.tex  Acc từng bộ sinh GenImage (train dữ liệu gốc) đặt cạnh số đã công bố ‡ (từ compare_genimage_acc.csv)
  table4_stability.csv       Jaccard / Spearman của cổng qua seed (nếu có)
  fig_gates.png, fig_robust.png (chép từ paper/figures nếu có)
  README.md                  ghi rõ bảng nào lấy từ file nào, thiếu gì
Các run không có thì bỏ dòng, không lỗi.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import pandas as pd

from .config import load_config
from .utils import get_logger

log = get_logger("short")

FAMILIES = [("rgb", "RGB"), ("wpt", "Wavelet"), ("fft", "Phổ (FFT)"), ("npr", "NPR"), ("clip", "CLIP")]
MAIN_ROWS = [("M_final", "Cổng + V-REx (đề xuất)"), ("M_erm", "ERM mọi nhóm"), ("A_nopen_final", "Cổng không phạt (β=0)"),
             ("RAND_final", "Chọn ngẫu nhiên cùng số nhóm"), ("B_cnnspot", "CNNSpot (train lại)"), ("B_univfd", "UnivFD (train lại)")]
DELONG_B = {"M_erm": "M_erm_s0", "A_nopen_final": None, "RAND_final": "RAND_final_s0", "B_cnnspot": "B_cnnspot_s0",
            "B_univfd": "B_univfd_s0"}


def _tex(df: pd.DataFrame, path: Path, caption: str):
    path.write_text("% " + caption + "\n" + df.to_latex(index=False, na_rep="-", escape=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/short")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--figures", default="paper/figures")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out, tb = Path(a.out), Path(a.tables)
    out.mkdir(parents=True, exist_ok=True)
    notes = []

    allres = tb / "all_results.csv"
    if not allres.exists():
        raise SystemExit(f"Chưa có {allres} — chạy: python -m src.evaluate tables --out {tb}")
    df = pd.read_csv(allres)
    df["exp_base"] = df["exp"].str.replace(r"_s\d+$", "", regex=True)
    clean = df[df.variant == "clean"]

    def pick(exp_base, lst, source, col="auroc"):
        for l in (lst, lst.replace("_debiased", "")):  # chưa có test sạch thì lấy test gốc (ghi chú trong README)
            s = clean[(clean.exp_base == exp_base) & (clean.list == l) & (clean.source == source)][col]
            if len(s):
                if l != lst and f"dùng {l} thay {lst}" not in notes:
                    notes.append(f"dùng {l} thay {lst}")
                return (s.mean(), s.std(), len(s))
        return (float("nan"), float("nan"), 0)

    # ---------- Bảng 1: 5 họ đặc trưng
    rows = []
    for key, name in FAMILIES:
        seen = pick(f"F_{key}_deb", "genimage_all_val_debiased", "mean_seen")[0]
        unseen = pick(f"F_{key}_deb", "genimage_all_val_debiased", "mean_unseen")[0]
        acc_raw = pick(f"F_{key}_raw", "genimage_all_val", "mean", "acc05")[0]
        acc_cln = pick(f"F_{key}_raw", "genimage_all_val_debiased", "mean", "acc05")[0]
        rows.append({"Họ đặc trưng": name, "AUROC seen": seen, "AUROC unseen": unseen, "Seen − unseen": seen - unseen,
                     "DROP (Acc gốc − sạch, mô hình train gốc)": acc_raw - acc_cln})
    t1 = pd.DataFrame(rows)
    if t1.iloc[:, 1:].isna().all().all():
        notes.append("Bảng 1: không thấy run F_*_deb / F_*_raw — chưa chạy đợt 2?")
    t1.to_csv(out / "table1_features.csv", index=False)
    _tex((t1.set_index("Họ đặc trưng") * 100).round(1).reset_index(), out / "table1_features.tex",
         "Bảng 1: họ đặc trưng trên GenImage đã khử thiên lệch (train SD1.4, test 7 bộ sinh), ×100")

    # ---------- Bảng 1b: mỗi họ đặc trưng trên nhiều thân mạng (AUROC unseen, test sạch)
    rows = []
    for key, name in FAMILIES + [("hh", "HH")]:
        r = {"Họ đặc trưng": name,
             "ConvNeXt-Tiny": pick(f"F_{key}_deb", "genimage_all_val_debiased", "mean_unseen")[0]}
        for b in ("resnet50", "vit", "cnn"):
            r[b] = pick(f"FB_{key}_{b}", "genimage_all_val_debiased", "mean_unseen")[0]
        rows.append(r)
    t1b = pd.DataFrame(rows)
    if t1b.iloc[:, 1:].isna().all().all():
        notes.append("Bảng 1b: không thấy run FB_<họ>_<thân> — chưa chạy đợt 2b (nhiều thân mạng)?")
    else:
        t1b.to_csv(out / "table1b_backbones.csv", index=False)
        _tex((t1b.set_index("Họ đặc trưng") * 100).round(1).reset_index(), out / "table1b_backbones.tex",
             "Bảng 1b: mỗi họ đặc trưng trên 4 thân mạng, AUROC unseen trên test sạch, ×100")

    # ---------- Bảng 2: phương pháp chính vs đối chứng (3 seed) + DeLong
    runs_dir = Path(cfg["paths"]["runs"])
    rows = []
    for exp, name in MAIN_ROWS:
        m, s, n = pick(exp, "genimage_all_val_debiased", "mean_unseen")
        if n == 0:
            notes.append(f"Bảng 2: không có run {exp}"); continue
        ap_m = pick(exp, "genimage_all_val_debiased", "mean_unseen", "ap")[0]
        acc_m = pick(exp, "genimage_all_val_debiased", "mean", "acc_vt")[0]
        if acc_m != acc_m:  # chưa có ngưỡng VAL -> Acc@0.5
            acc_m = pick(exp, "genimage_all_val_debiased", "mean", "acc05")[0]
        p = ""
        rb = DELONG_B.get(exp)
        if rb:
            f = runs_dir / f"delong_M_final_s0_vs_{rb}_genimage_all_val.json"
            if f.exists():
                p = f"{json.load(open(f))['p_value']:.3g}"
        rows.append({"Phương pháp": name, "AUROC unseen": m, "± std": s, "seed": n, "AP unseen": ap_m,
                     "Acc (ngưỡng VAL)": acc_m, "p DeLong vs đề xuất": p})
    t2 = pd.DataFrame(rows)
    t2.to_csv(out / "table2_main.csv", index=False)
    if not t2.empty:
        t2f = t2.copy()
        for c in ("AUROC unseen", "± std", "AP unseen", "Acc (ngưỡng VAL)"):
            t2f[c] = (t2f[c] * 100).round(1)
        _tex(t2f, out / "table2_main.tex", "Bảng 2: so với đối chứng trên bộ sinh chưa thấy, test sạch, ×100")

    # ---------- Bảng 3: so với số đã công bố (dữ liệu gốc)
    cmp = tb / "compare_genimage_acc.csv"
    if cmp.exists():
        c = pd.read_csv(cmp)
        keep = c[c.iloc[:, 0].astype(str).str.contains("M_final_raw|M_erm_raw|‡|dagger|EXT_|CNNSpot|UnivFD|NPR|FreqNet|AIDE|DRCT|Effort|C2P",
                                                      regex=True, na=False)] if len(c) else c
        (keep if len(keep) else c).to_csv(out / "table3_published.csv", index=False)
        _tex(keep if len(keep) else c, out / "table3_published.tex", "Bảng 3: Acc trên GenImage gốc, ‡ = số đã công bố, † = checkpoint gốc")
    else:
        notes.append("Bảng 3: chưa có compare_genimage_acc.csv — chạy bước COMPARE")

    # ---------- Bảng 4: ổn định cổng
    st = runs_dir / "analysis_gate_stability.json"
    if st.exists():
        d = json.load(open(st))
        pd.json_normalize(d).to_csv(out / "table4_stability.csv", index=False)
    else:
        notes.append("Bảng 4: chưa có analysis_gate_stability.json — chạy bước ANA_STAB (cần STAB)")

    # ---------- Hình
    for pat, dst in (("*gate*", "fig_gates.png"), ("*robust*", "fig_robust.png")):
        fs = sorted(glob.glob(str(Path(a.figures) / pat)))
        if fs:
            shutil.copy(fs[0], out / dst)
        else:
            notes.append(f"Hình {dst}: không thấy {pat} trong {a.figures}")

    readme = ["# Bài hội nghị rút gọn — bảng/hình", "",
              "| File | Nguồn | Dùng ở mục |", "|---|---|---|",
              "| table1_features | all_results.csv (F_*_deb, F_*_raw) | 4.1 Họ đặc trưng nào tổng quát hoá |",
              "| table2_main | all_results.csv + delong_*.json | 4.2 Cổng + V-REx vs đối chứng |",
              "| table3_published | compare_genimage_acc.csv | 4.3 So với số đã công bố |",
              "| table4_stability | analysis_gate_stability.json | 4.4 Ổn định cổng |",
              "| fig_gates / fig_robust | paper/figures | 4.4 / 4.5 |", ""]
    if notes:
        readme += ["## Thiếu", ""] + [f"- {n}" for n in notes]
    (out / "README.md").write_text("\n".join(readme), encoding="utf-8")
    log.info(f"Đã gom vào {out}" + (f" — thiếu {len(notes)} mục, xem README.md" if notes else ""))


if __name__ == "__main__":
    main()
