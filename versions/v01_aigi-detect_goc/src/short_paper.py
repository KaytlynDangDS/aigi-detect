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
import math
import re
import shutil
import statistics
from pathlib import Path

from .config import load_config
from .table_utils import read_csv, write_csv, write_latex
from .utils import get_logger

log = get_logger("short")

FAMILIES = [("rgb", "RGB"), ("wpt", "Wavelet"), ("fft", "Phổ (FFT)"), ("npr", "NPR"), ("clip", "CLIP")]
MAIN_ROWS = [("M_final", "Cổng + V-REx (đề xuất)"), ("M_erm", "ERM mọi nhóm"), ("A_nopen_final", "Cổng không phạt (β=0)"),
             ("RAND_final", "Chọn ngẫu nhiên cùng số nhóm"), ("B_cnnspot", "CNNSpot (train lại)"), ("B_univfd", "UnivFD (train lại)")]
DELONG_B = {"M_erm": "M_erm_s0", "A_nopen_final": None, "RAND_final": "RAND_final_s0", "B_cnnspot": "B_cnnspot_s0",
            "B_univfd": "B_univfd_s0"}


def _tex(columns, rows, path: Path, caption: str):
    write_latex(path, columns, rows, caption)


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
    _, all_rows = read_csv(allres)
    clean = [dict(row, exp_base=re.sub(r"_s\d+$", "", row["exp"]))
             for row in all_rows if row["variant"] == "clean"]

    def pick(exp_base, lst, source, col="auroc"):
        for l in (lst, lst.replace("_debiased", "")):  # chưa có test sạch thì lấy test gốc (ghi chú trong README)
            values = []
            for row in clean:
                if row["exp_base"] == exp_base and row["list"] == l and row["source"] == source:
                    try:
                        value = float(row[col])
                        if math.isfinite(value):
                            values.append(value)
                    except (KeyError, TypeError, ValueError):
                        continue
            if values:
                if l != lst and f"dùng {l} thay {lst}" not in notes:
                    notes.append(f"dùng {l} thay {lst}")
                return (statistics.mean(values),
                        statistics.stdev(values) if len(values) > 1 else float("nan"),
                        len(values))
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
    t1_columns = list(rows[0])
    if all(math.isnan(row[column]) for row in rows for column in t1_columns[1:]):
        notes.append("Bảng 1: không thấy run F_*_deb / F_*_raw — chưa chạy đợt 2?")
    write_csv(out / "table1_features.csv", rows, t1_columns)
    t1_tex_rows = [[row[t1_columns[0]], *[
        "-" if math.isnan(row[column]) else f"{row[column] * 100:.1f}"
        for column in t1_columns[1:]
    ]] for row in rows]
    _tex(t1_columns, t1_tex_rows, out / "table1_features.tex",
         "Bảng 1: họ đặc trưng trên GenImage đã khử thiên lệch (train SD1.4, test 7 bộ sinh), ×100")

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
    t2_columns = ["Phương pháp", "AUROC unseen", "± std", "seed", "AP unseen",
                  "Acc (ngưỡng VAL)", "p DeLong vs đề xuất"]
    write_csv(out / "table2_main.csv", rows, t2_columns)
    if rows:
        t2_tex_rows = [[
            row[column] if column in ("Phương pháp", "seed", "p DeLong vs đề xuất")
            else "-" if isinstance(row[column], float) and math.isnan(row[column])
            else f"{row[column] * 100:.1f}"
            for column in t2_columns
        ] for row in rows]
        _tex(t2_columns, t2_tex_rows, out / "table2_main.tex",
             "Bảng 2: so với đối chứng trên bộ sinh chưa thấy, test sạch, ×100")

    # ---------- Bảng 3: so với số đã công bố (dữ liệu gốc)
    cmp = tb / "compare_genimage_acc.csv"
    if cmp.exists():
        columns, comparison = read_csv(cmp)
        pattern = re.compile("M_final_raw|M_erm_raw|‡|dagger|EXT_|CNNSpot|UnivFD|NPR|FreqNet|AIDE|DRCT|Effort|C2P")
        keep = [row for row in comparison if columns and pattern.search(str(row.get(columns[0], "")))]
        selected = keep or comparison
        write_csv(out / "table3_published.csv", selected, columns)
        _tex(columns, [[row.get(column, "") for column in columns] for row in selected],
             out / "table3_published.tex", "Bảng 3: Acc trên GenImage gốc, ‡ = số đã công bố, † = checkpoint gốc")
    else:
        notes.append("Bảng 3: chưa có compare_genimage_acc.csv — chạy bước COMPARE")

    # ---------- Bảng 4: ổn định cổng
    st = runs_dir / "analysis_gate_stability.json"
    if st.exists():
        with open(st, encoding="utf-8") as f:
            data = json.load(f)
        flattened = {}

        def flatten(prefix, value):
            if isinstance(value, dict):
                for key, child in value.items():
                    flatten(f"{prefix}.{key}" if prefix else str(key), child)
            elif isinstance(value, list):
                flattened[prefix] = json.dumps(value, ensure_ascii=False)
            else:
                flattened[prefix] = value

        flatten("", data)
        write_csv(out / "table4_stability.csv", [flattened])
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
