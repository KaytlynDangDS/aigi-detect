#!/usr/bin/env python
"""
run_conf.py — BẢN HỘI NGHỊ (rút gọn): chạy tuần tự 6 phần, mỗi phần vài lệnh, đọc từ trên xuống là hiểu.

  python run_conf.py            # chạy tất cả; bước đã xong được bỏ qua (có result.json / file đầu ra)
  python run_conf.py --list     # chỉ in các lệnh sẽ chạy
  python run_conf.py --from 3   # chạy từ phần 3 trở đi
  python run_conf.py --may-yeu  # GPU yếu (GTX 1650 4 GB...): cache crop, 3 epoch, tinh chỉnh lưới nhỏ, không đánh giá
                                # test trong lúc train, baseline 1 seed -> ~1 ngày thay vì 2,5-3 ngày. Phương pháp không đổi.

PHẦN 0  Dữ liệu : danh sách ảnh (+5% VAL), khử thiên lệch Grommelt, 4 môi trường mô phỏng, cache CLIP
PHẦN 1  Tinh chỉnh siêu tham số CHỈ trên VAL                      -> runs/tuned.json
PHẦN 2  Khảo sát 5 họ đặc trưng (RGB, wavelet, NPR, FFT, CLIP), dữ liệu gốc vs sạch   -> F_*
PHẦN 3  Phương pháp chính (cổng + V-REx) vs ERM, bản train dữ liệu gốc, 2 baseline (CNNSpot, UnivFD)
PHẦN 4  Ablation: cổng không phạt (β=0), chọn ngẫu nhiên, lặp seed để đo ổn định cổng
PHẦN 5  Đánh giá test (tách seen/unseen), độ bền, DeLong, bảng, hình -> paper/tables, paper/short

Bản đầy đủ cho tạp chí (ViT, IRM, GroupDRO, giao thức ProGAN, hiệu năng...) nằm ở run_all.py.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PY = sys.executable
FAMILIES = ["rgb", "wpt", "npr", "fft", "clip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--may-yeu", action="store_true", help="chế độ GPU yếu (xem đầu file)")
    a = ap.parse_args()

    from src.config import load_config, lists_dir
    from src.tune import load_tuned
    cfg = load_config(a.config)
    SEEDS3 = ["--seeds", "0", "1", "2"]
    SEEDS_B = ["--seeds", "0"] if a.may_yeu else SEEDS3            # baseline / đối chứng phụ: 1 seed khi máy yếu
    # Cài đặt máy yếu + tăng độ chính xác với ít epoch: EMA trọng số, lr stem/head x5, weight decay 0.05 (ConvNeXt),
    # ngưỡng Acc chọn trên VAL (train.py tự làm). Mọi phương pháp (kể cả baseline, ERM) dùng cùng cài đặt -> công bằng.
    ACC = ["train.ema=0.999", "train.head_lr_mult=5", "train.weight_decay=0.05"]
    EXTRA_TRAIN = ["train.epochs=3", "cache.use=true", "train.test_lists=[]", *ACC] if a.may_yeu else []
    EXTRA_TUNE = ["--space", "quick", "--set", "cache.use=true", *ACC] if a.may_yeu else []
    runs = Path(cfg["paths"]["runs"]); runs.mkdir(parents=True, exist_ok=True)
    M = cfg.get("main", {})
    TRUNK = ["--trunk", M.get("trunk", "timm:convnext_tiny.fb_in22k"), "--pretrained", "1", "--mode", "b", "--envs", "all"]
    DATA = M.get("data", "debiased")
    fams = cfg["sim"]["families"]
    bench = [f"test_{k}" for k in cfg.get("core_benchmarks", [])]
    tests = ["genimage_all_val", "genimage_all_val_debiased", "genimage_hard4_val"] + bench

    def has_list(name): return (lists_dir(cfg) / f"{name}.csv").exists()
    def has_run(name): return (runs / name / "result.json").exists()

    steps = []  # (phần, mô tả, lệnh, hàm "đã xong?")

    def add(part, desc, args, done=lambda: False):
        steps.append((part, desc, args, done))

    def train(exp, *extra, done_name=None):
        """Một run train; bỏ qua nếu đã có result.json (seed 0). Ghi đè của --may-yeu nối vào sau --set."""
        ex = list(extra)
        if EXTRA_TRAIN:
            ex = ex + EXTRA_TRAIN if "--set" in ex else ex + ["--set", *EXTRA_TRAIN]
        add(part, exp, ["src.train", "--exp", exp, *ex], lambda n=(done_name or exp + "_s0"): has_run(n))

    # ================= PHẦN 0: dữ liệu =================
    part = 0
    add(part, "Danh sách GenImage (+VAL)", ["src.data", "make-lists", "--source", "genimage"], lambda: has_list("genimage_sd14_trainval"))
    add(part, "Danh sách benchmark", ["src.data", "make-lists", "--source", "benchmarks"], lambda: all(has_list(b) for b in bench))
    add(part, "Danh sách ảnh thật cho mô phỏng", ["src.data", "make-lists", "--source", "realpool"], lambda: has_list("realpool"))
    add(part, "Khử thiên lệch tập train", ["src.data", "build-debiased", "--list", "genimage_sd14_train"], lambda: has_list("genimage_sd14_train_debiased"))
    add(part, "Test sạch (nén ảnh giả q96)", ["src.data", "build-debiased", "--list", "genimage_all_val", "--fakes-only"], lambda: has_list("genimage_all_val_debiased"))
    for f in fams:
        add(part, f"Mô phỏng {f}", ["src.simulate", "--family", f], lambda f=f: has_list(f"sim_{f}"))
    if a.may_yeu:
        add(part, "Cache crop (một lần, ~12 GB)", ["src.data", "cache-crops", "--lists", "genimage_sd14_train",
                                                   "genimage_sd14_train_debiased", *[f"sim_{f}" for f in fams]])
    add(part, "Cache CLIP", ["src.features", "cache-clip", "--lists", "genimage_sd14_train", "genimage_sd14_train_debiased",
                              "genimage_sd14_trainval", *tests, *[f"sim_{f}" for f in fams]])

    # ================= PHẦN 1: tinh chỉnh trên VAL =================
    part = 1
    add(part, "Tinh chỉnh siêu tham số (VAL)", ["src.tune", *EXTRA_TUNE], lambda: (runs / "tuned.json").exists())

    # ================= PHẦN 2: 5 họ đặc trưng =================
    part = 2
    for f in FAMILIES:
        for data in ("raw", "debiased"):
            tl = "genimage_all_val" + ("_debiased" if data == "debiased" else "")
            train(f"F_{f}_{data[:3]}", "--features", f, "--data", data, *TRUNK[:4], "--mode", "b", "--envs", "none",
                  "--stage", "final", "--seeds", "0", "--set", "train.lr={main_lr}", "train.beta=0", f"train.test_lists=[{tl}]")

    # ================= PHẦN 3: phương pháp chính + đối chứng =================
    part = 3
    train("M_vrex_select", *TRUNK, "--data", DATA, "--stage", "select", "--penalty", "vrex", "--beta", "{vrex.beta}",
          "--lam", "{vrex.lam}", "--set", "train.lr={main_lr}", done_name="M_vrex_select")
    train("M_final", *TRUNK, "--data", DATA, "--stage", "final", "--keep-from", "M_vrex_select", *SEEDS3,
          "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}")
    train("M_erm", *TRUNK, "--data", DATA, "--stage", "final", "--beta", "0", *SEEDS3, "--set", "train.lr={main_lr}")
    train("M_final_raw", *TRUNK, "--data", "raw", "--stage", "final", "--keep-from", "M_vrex_select", *SEEDS_B,
          "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}")
    train("B_cnnspot", "--trunk", M.get("baseline_trunk", "resnet50"), "--pretrained", "1", "--mode", "b", "--envs", "none",
          "--data", DATA, "--stage", "final", "--beta", "0", *SEEDS_B, "--set", "train.lr={lr.cnnspot}", "train.aug_prob=0.1")
    train("B_univfd", "--trunk", "clip_ft", "--mode", "b", "--envs", "none", "--data", DATA, "--stage", "final", "--beta", "0",
          *SEEDS_B, "--set", "train.lr={lr.univfd}", "train.clip_ft_blocks=0")

    # ================= PHẦN 4: ablation =================
    part = 4
    train("A_nopen_select", *TRUNK, "--data", DATA, "--stage", "select", "--beta", "0", "--lam", "{vrex.lam}",
          "--set", "train.lr={main_lr}", done_name="A_nopen_select")
    train("A_nopen_final", *TRUNK, "--data", DATA, "--stage", "final", "--keep-from", "A_nopen_select", "--seeds", "0",
          "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}")
    train("RAND_final", *TRUNK, "--data", DATA, "--stage", "final", "--keep-from", "M_vrex_select", "--keep-random", *SEEDS_B,
          "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}")
    train("STAB_vrex_select", *TRUNK, "--data", DATA, "--stage", "select", "--penalty", "vrex", "--beta", "{vrex.beta}",
          "--lam", "{vrex.lam}", "--seeds", "1", "2", "--set", "train.lr={main_lr}", done_name="STAB_vrex_select_s2")

    # ================= PHẦN 5: đánh giá, kiểm định, bảng, hình =================
    part = 5
    EV = ["--set", "eval.bootstrap=300"] if a.may_yeu else []
    add(part, "Đánh giá test mọi run (seen/unseen)", ["src.evaluate", "run", "--runs", "M_final_s*", "M_erm_s*", "M_final_raw_s*",
                                                       "B_*_s*", "F_*", "A_nopen_final_s0", "RAND_final_s*", "--lists", *tests, *EV])
    add(part, "Độ bền JPEG/resize/blur", ["src.evaluate", "run", "--runs", "M_final_s*", "M_erm_s0", "B_cnnspot_s0", "B_univfd_s0",
                                          "--lists", "genimage_all_val", "--robust", "all"])
    for rb in ("M_erm_s0", "RAND_final_s0", "B_cnnspot_s0", "B_univfd_s0"):
        for lst in ("genimage_all_val", "genimage_hard4_val"):
            add(part, f"DeLong M_final vs {rb}", ["src.evaluate", "compare", "--run", "M_final_s0", "--run-b", rb, "--list", lst],
                lambda rb=rb, lst=lst: (runs / f"delong_M_final_s0_vs_{rb}_{lst}.json").exists())
    add(part, "Ổn định cổng qua seed", ["src.analysis", "gate-stability", "--runs", "M_vrex_select", "STAB_vrex_select_s1", "STAB_vrex_select_s2"],
        lambda: (runs / "analysis_gate_stability.json").exists())
    add(part, "Hình bản đồ cổng", ["src.plots", "gates", "--run", "M_vrex_select"])
    add(part, "Hình độ bền", ["src.plots", "robust", "--runs", "M_final_s0", "M_erm_s0", "B_cnnspot_s0", "B_univfd_s0", "--list", "genimage_all_val"])
    add(part, "Bảng đầy đủ", ["src.evaluate", "tables", "--out", "paper/tables"])
    add(part, "So với số đã công bố", ["src.compare", "--out", "paper/tables"])
    add(part, "Bảng DROP", ["src.compare", "--drop", "--out", "paper/tables"])
    add(part, "Gom bảng/hình cho bài hội nghị", ["src.short_paper", "--out", "paper/short"])

    # ================= chạy =================
    tok = re.compile(r"\{([a-z_.]+)\}")

    def fill(args):  # thay {vrex.beta}, {main_lr}... bằng giá trị trong runs/tuned.json
        t = load_tuned(cfg)
        def look(m):
            v = t
            for k in m.group(1).split("."):
                v = v[k]
            return f"{v:g}" if isinstance(v, float) else str(v)
        return [tok.sub(look, x) for x in args]

    todo = [s for s in steps if s[0] >= a.start]
    print(f"{len(todo)} bước, kết quả ở {runs}")
    n_err = 0
    for i, (part, desc, args, done) in enumerate(todo, 1):
        if done():
            print(f"[{i}/{len(todo)}] phần {part} | {desc} -> đã xong, bỏ qua"); continue
        cmd = [PY, "-m", *fill(args), "--config", a.config]
        print(f"\n[{i}/{len(todo)}] phần {part} | {desc}\n   {' '.join(cmd[2:])}", flush=True)
        if a.list:
            continue
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            n_err += 1; print(f"   -> LỖI ở bước '{desc}', chạy tiếp bước sau")
    print(f"\nXong. {n_err} bước lỗi. Bảng cho bài: paper/short | bảng đầy đủ: paper/tables | hình: paper/figures")


if __name__ == "__main__":
    main()
