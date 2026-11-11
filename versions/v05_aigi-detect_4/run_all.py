#!/usr/bin/env python
"""
================================================================================
 run_all.py — CHẠY TOÀN BỘ ĐỀ TÀI TỪ A ĐẾN Z BẰNG MỘT LỆNH
 "Phát hiện ảnh AI dựa trên đặc trưng hình ảnh — mô phỏng rồi chọn đặc trưng bất biến"
================================================================================

CÁCH DÙNG (Windows / Linux / macOS, trong terminal VS Code):

  python run_all.py --install          # cài thư viện còn thiếu rồi kiểm tra
  python run_all.py --smoke            # chạy thử toàn bộ trên dữ liệu giả lập (không cần dữ liệu thật)
  python run_all.py --prepare-data     # tải + giải nén + sắp xếp dữ liệu (nguồn miễn phí), ghi config.local.yaml
  python run_all.py --check            # kiểm tra máy, thư viện, đường dẫn dữ liệu
  python run_all.py --quick            # chạy thật nhưng rút ngắn để thử quy trình
  python run_all.py                    # chạy tất cả (profile core = thiết kế bài tạp chí, ~87 bước)
  python run_all.py --profile conf     # bản RÚT GỌN cho hội nghị hạng B (~35 bước); đã chạy core thì chỉ gom bảng
  python run_all.py --profile full     # thêm phần phụ lục / luận văn
  python run_all.py --may-yeu          # GPU 4 GB: đủ 87 bước nhưng 3 epoch, cache, 1 seed cho run phụ (~2 ngày trên GTX 1650)
  python run_all.py --stages 0 1       # chỉ chạy một số đợt (0..5)
  python run_all.py --list             # in mọi bước sẽ chạy (đã điền tham số tinh chỉnh)

ĐẶC ĐIỂM:
  - Chạy lại an toàn: bước đã xong được bỏ qua; run dở chạy tiếp từ last.pt.
  - Một bước lỗi không làm dừng cả quy trình (trừ khi --stop-on-error); cuối cùng in bảng tổng kết.
  - Bước thiếu dữ liệu đầu vào được bỏ qua kèm lý do.
  - Siêu tham số {..} trong lệnh được lấy từ <runs>/tuned.json (bước TUNE chọn trên tập VAL, không nhìn test).

CÁC ĐỢT — profile core (thiết kế đã chốt):
  0  Dữ liệu: danh sách (+ VAL 5% tách từ train), khử thiên lệch, mô phỏng 4 họ, cache crop, cache CLIP
  1  TUNE: tinh chỉnh siêu tham số trên VAL
  2  "Nhóm nào?": từng loại đặc trưng (RGB, wavelet, NPR, FFT, CLIP), dữ liệu gốc vs khử thiên lệch
  3  Phương pháp chính ConvNeXt + cổng V-REx (3 seed), ERM mọi nhóm, dòng ViT, baseline CNNSpot/UnivFD/Aligned
  4  Ablation: β, cổng không phạt, chọn ngẫu nhiên, IRM, GroupDRO, ổn định cổng
  5  Đánh giá TEST (tách bộ sinh đã/chưa mô phỏng), độ bền, baseline ngoài (ext_scores/), DeLong, hiệu năng,
     phân tích bất biến -> chuyển giao, bảng LaTeX, hình

TỐI ƯU (giữ chuẩn thực nghiệm): cache crop không mất dữ liệu cho train, bf16/channels_last, giai đoạn chọn cổng
trên 30% dữ liệu (như nhau cho mọi run select), độ bền đánh giá trên tập con cố định + "clean_sub" cùng ảnh,
DeLong nhanh theo hạng, lưu dự đoán để không chạy lại. Đánh giá luôn đọc ẢNH GỐC.
================================================================================
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PY = sys.executable
BETA, LAM = "10", "1e-3"


# =============================================================================
# 1. KIỂM TRA MÁY
# =============================================================================
def check(cfg) -> bool:
    ok = True
    print("\n=== KIỂM TRA MÔI TRƯỜNG ===")
    print(f"Python {sys.version.split()[0]}  ({PY})")
    for mod in ["torch", "torchvision", "timm", "open_clip", "diffusers", "transformers",
                "scipy", "numpy", "pandas", "PIL", "matplotlib", "yaml"]:
        try:
            m = importlib.import_module(mod)
            print(f"  [OK]    {mod} {getattr(m, '__version__', '')}")
        except Exception:
            print(f"  [THIẾU] {mod}  -> chạy: python run_all.py --install"); ok = False
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"  [OK]    GPU: {p.name}, {p.total_memory / 2**30:.1f} GB VRAM")
            if p.total_memory / 2**30 < 11:
                print("          Lưu ý: VRAM < 12 GB -> giảm batch_size; CLIP fine-tune có thể thiếu bộ nhớ")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("  [CẢNH BÁO] Chỉ có GPU Apple (MPS): chạy được nhưng chậm; nên train trên máy có NVIDIA")
        else:
            print("  [CẢNH BÁO] Không có GPU: chỉ nên chạy --smoke hoặc đặc trưng thủ công (E2)")
    except Exception:
        pass

    try:
        from src.prepare_data import find_7z
        z = find_7z()
        print(f"  [{'OK' if z else 'thiếu':6}] 7-Zip {z or '-> cần để giải nén GenImage zip nhiều phần: winget install 7zip.7zip'}")
    except Exception:
        pass
    loc = ROOT / "config.local.yaml"
    print(f"  [{'OK' if loc.exists() else 'thiếu':6}] config.local.yaml "
          f"{'(đường dẫn do --prepare-data ghi)' if loc.exists() else '-> chạy: python run_all.py --prepare-data'}")

    print("\n=== KIỂM TRA DỮ LIỆU (config.yaml + config.local.yaml) ===")
    data_root = Path(cfg["paths"]["data_root"])
    try:
        data_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(data_root).free / 2**30
        print(f"  [OK]    data_root {data_root} (ổ trống {free:.0f} GB)")
        if free < 300:
            print("          Lưu ý: còn dưới 300 GB — có thể không đủ cho GenImage + benchmark + mô phỏng")
    except Exception as e:
        print(f"  [THIẾU] data_root {data_root}: {e}"); ok = False

    g = cfg["genimage"]
    for name, sub in g["generators"].items():
        d = Path(g["root"]) / sub
        n_tr = (d / "train").exists()
        n_va = (d / "val").exists()
        tag = "OK" if (n_va and (n_tr or name != "sd14")) else "THIẾU"
        print(f"  [{tag:6}] GenImage {name:7} {d}  train:{'có' if n_tr else 'không'} val:{'có' if n_va else 'không'}")
        if name == "sd14" and not n_tr:
            ok = False
    for name, d in cfg["test_benchmarks"].items():
        print(f"  [{'OK' if Path(d).exists() else 'thiếu':6}] benchmark {name:12} {d}")
    for name, d in cfg["real_pool"].items():
        print(f"  [{'OK' if Path(d).exists() else 'thiếu':6}] kho ảnh thật {name:8} {d}")
    fs = Path(cfg["forensynths"]["root"])
    print(f"  [{'OK' if fs.exists() else 'thiếu':6}] ForenSynths ProGAN {fs}")
    print("\nMục [THIẾU] (chữ hoa) là bắt buộc; mục 'thiếu' sẽ được bỏ qua khi chạy.")
    print("Sửa đường dẫn trong config.yaml. Lưu ý kiểm tra tên thư mục từng bộ sinh GenImage sau khi giải nén.")
    return ok


def install():
    print("Cài thư viện từ requirements.txt (PyTorch có CUDA nên cài trước theo pytorch.org)...")
    subprocess.run([PY, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=False)


# =============================================================================
# 2. KẾ HOẠCH THỰC NGHIỆM
#    Mỗi bước: (đợt, mã, mô tả, danh sách tham số cho "python -m ...", điều kiện cần)
# =============================================================================
def plan_full(cfg, quick: bool):
    fams = cfg["sim"]["families"]
    bench = [f"test_{k}" for k in cfg["test_benchmarks"]]
    Q = ["--set", "train.epochs=1", "train.steps_per_epoch=100"] if quick else []
    lists = lambda *n: [("list", x) for x in n]      # điều kiện: file lists/<x>.csv tồn tại
    steps = []

    def add(stage, code, desc, args, needs=(), quick_ok=True):
        a = list(args)
        if quick and quick_ok and a[0] in ("src.train",):
            a = a + Q if "--set" not in a else a[:a.index("--set") + 1] + Q[1:] + a[a.index("--set") + 1:]
        steps.append(dict(stage=stage, code=code, desc=desc, args=a, needs=list(needs)))

    # ---------------- Đợt 0: chuẩn bị
    add(0, "D1", "Danh sách GenImage", ["src.data", "make-lists", "--source", "genimage"])
    add(0, "D2", "Danh sách benchmark test", ["src.data", "make-lists", "--source", "benchmarks"])
    add(0, "D3", "Danh sách kho ảnh thật", ["src.data", "make-lists", "--source", "realpool"])
    add(0, "D4", "Giao thức 2: danh sách ProGAN 4 lớp (+ VAL 5%)", ["src.data", "make-lists", "--source", "forensynths"],
        needs=[("path", cfg["forensynths"]["root"])])
    add(0, "D4", "Danh sách ProGAN 4 lớp", ["src.data", "make-lists", "--source", "forensynths"],
        needs=[("path", cfg["forensynths"]["root"])])
    add(0, "D5", "Thống kê kích thước/định dạng", ["src.data", "stats", "--list", "genimage_sd14_train"],
        needs=lists("genimage_sd14_train"))
    for l in ("genimage_sd14_train", "genimage_all_val"):
        add(0, f"D6_{l}", f"Khử thiên lệch {l}", ["src.data", "build-debiased", "--list", l],
            needs=lists(l) + [("missing_list", f"{l}_debiased")])
    add(0, "D8", "Cache crop không mất dữ liệu (tăng tốc train)",
        ["src.data", "cache-crops", "--lists", "genimage_sd14_train", "genimage_sd14_train_debiased", "progan4_train"],
        needs=lists("genimage_sd14_train"))
    add(0, "D7", "Cache CLIP", ["src.features", "cache-clip", "--lists", "genimage_sd14_train",
                                "genimage_sd14_train_debiased", "genimage_all_val", "genimage_all_val_debiased"],
        needs=lists("genimage_sd14_train", "genimage_all_val"))

    # ---------------- Đợt 1
    add(1, "E0", "Kiểm tra thiên lệch dữ liệu", ["src.evaluate", "bias-audit", "--list", "genimage_sd14_train"],
        needs=lists("genimage_sd14_train"))
    for f in ["rgb", "fft", "hh", "wpt", "npr", "clip"]:
        add(1, f"E1_{f}_raw", f"Đặc trưng {f} (dữ liệu gốc)",
            ["src.train", "--exp", f"E1_{f}_raw", "--features", f, "--data", "raw", "--seeds", "0",
             "--set", "train.test_lists=[genimage_all_val]"], needs=lists("genimage_sd14_train"))
        add(1, f"E3_{f}_deb", f"Đặc trưng {f} (khử thiên lệch)",
            ["src.train", "--exp", f"E1_{f}_deb", "--features", f, "--data", "debiased", "--seeds", "0",
             "--set", "train.test_lists=[genimage_all_val_debiased]"], needs=lists("genimage_sd14_train_debiased"))
    # Đợt 1b: mỗi họ đặc trưng trên NHIỀU thân mạng (E1_* ở trên dùng thân mặc định train.trunk = cnn nhỏ kiểu NPR).
    # Thêm ConvNeXt-Tiny, ResNet-50, ViT-S (đều pretrained); dữ liệu khử thiên lệch; 1 seed. Bảng: short_paper table1b.
    BACKBONES = {"convnext": "timm:convnext_tiny.fb_in22k", "resnet50": "timm:resnet50.a1_in1k", "vit": "vit"}
    for f in ["rgb", "fft", "hh", "wpt", "npr"]:
        for bname, bt in BACKBONES.items():
            add(1, f"FB_{f}_{bname}", f"Đặc trưng {f} trên thân {bname} (khử thiên lệch)",
                ["src.train", "--exp", f"FB_{f}_{bname}", "--features", f, "--data", "debiased", "--trunk", bt,
                 "--pretrained", "1", "--seeds", "0", "--set", "train.lr=1e-4",
                 "train.test_lists=[genimage_all_val_debiased]"], needs=lists("genimage_sd14_train_debiased"))
    add(1, "E0b", "Thiên lệch: NPR khi nén ảnh giả JPEG", ["src.evaluate", "bias-audit", "--list",
                                                          "genimage_all_val", "--run", "E1_npr_raw_s0"],
        needs=[("run", "E1_npr_raw_s0")])
    for f in ["fft", "hh", "wpt", "npr", "clip", "rgb,fft,hh,wpt,npr,clip"]:
        add(1, f"E2_{f}", f"Logistic Regression trên {f}",
            ["src.train_lr", "--exp", f"E2_lr_{f.replace(',', '-')}", "--features", f, "--n-train", "20000"],
            needs=lists("genimage_sd14_train"))
    add(1, "V1_npr", "ViT scratch trên NPR", ["src.train", "--exp", "V1_vit_npr", "--trunk", "vit", "--features", "npr", "--seeds", "0"],
        needs=lists("genimage_sd14_train"))
    add(1, "V1_hh", "ViT scratch trên HH", ["src.train", "--exp", "V1_vit_hh", "--trunk", "vit", "--features", "hh", "--seeds", "0"],
        needs=lists("genimage_sd14_train"))
    add(1, "V2", "ViT pretrained trên RGB", ["src.train", "--exp", "V2_vit_rgb", "--trunk", "vit_rgb", "--pretrained", "1",
                                              "--seeds", "0", "--set", "train.lr=1e-4"], needs=lists("genimage_sd14_train"))
    strong = [("S_resnet50", "resnet50", ["train.lr=1e-4"]),
              ("S_convnext", "convnext", ["train.lr=1e-4"]),
              ("S_dinov2_lp", "dinov2", ["train.freeze_backbone=true", "train.lr=1e-3"]),
              ("S_clip_lp", "clip_ft", ["train.clip_ft_blocks=0", "train.lr=1e-3"]),
              ("S_clip_ft", "clip_ft", ["train.clip_ft_blocks=2", "train.lr=2e-5", "train.batch_size=32"])]
    for exp, trunk, sets in strong:
        args = ["src.train", "--exp", exp, "--trunk", trunk, "--seeds", "0", "--set", *sets]
        if trunk != "clip_ft":
            args[5:5] = ["--pretrained", "1"]
        add(1, exp, f"Mô hình mạnh {trunk}", args, needs=lists("genimage_sd14_train"))

    # ---------------- Đợt 2: mô phỏng + N1
    for f in fams:
        add(2, f"SIM_{f}", f"Mô phỏng {f}", ["src.simulate", "--family", f],
            needs=lists("realpool") + [("missing_list", f"sim_{f}")])
        add(2, f"CROP_{f}", f"Cache crop sim_{f}", ["src.data", "cache-crops", "--lists", f"sim_{f}"], needs=lists(f"sim_{f}"))
        add(2, f"CLIP_{f}", f"Cache CLIP sim_{f}", ["src.features", "cache-clip", "--lists", f"sim_{f}"], needs=lists(f"sim_{f}"))
        add(2, f"N1_{f}", f"Ma trận chuyển giao: chỉ {f}", ["src.train", "--exp", f"N1_{f}", "--mode", "a", "--envs", f, "--seeds", "0"],
            needs=lists(f"sim_{f}"))

    # ---------------- Đợt 3: phương pháp chính
    sim_ok = [("any_sim", fams)]
    add(3, "N2_erm", "Chỉ mô phỏng, ERM", ["src.train", "--exp", "N2_erm", "--mode", "a", "--envs", "all", "--seeds", "0", "1", "2"], sim_ok)
    add(3, "N2_vrex", "Chỉ mô phỏng, chọn cổng V-REx", ["src.train", "--exp", "N2_vrex", "--mode", "a", "--envs", "all",
                                                       "--beta", BETA, "--lam", LAM, "--stage", "select"], sim_ok)
    add(3, "N2_final", "Chỉ mô phỏng, train gọn", ["src.train", "--exp", "N2_final", "--mode", "a", "--envs", "all", "--stage", "final",
                                                    "--keep-from", "N2_vrex", "--seeds", "0", "1", "2"], [("run", "N2_vrex")])
    add(3, "N4_erm", "Mô phỏng + ảnh sinh, ERM", ["src.train", "--exp", "N4_b_erm", "--mode", "b", "--envs", "all", "--seeds", "0", "1", "2"], sim_ok)
    add(3, "N4_vrex", "Mô phỏng + ảnh sinh, chọn cổng", ["src.train", "--exp", "N4_b_vrex", "--mode", "b", "--envs", "all",
                                                         "--beta", BETA, "--lam", LAM, "--stage", "select"], sim_ok)
    add(3, "N4_final", "Mô phỏng + ảnh sinh, train gọn", ["src.train", "--exp", "N4_b_final", "--mode", "b", "--envs", "all",
                                                          "--stage", "final", "--keep-from", "N4_b_vrex", "--seeds", "0", "1", "2"],
        [("run", "N4_b_vrex")])
    add(3, "V3_vrex", "Thân ViT pretrained + cổng", ["src.train", "--exp", "V3_vit_vrex", "--trunk", "vit", "--pretrained", "1",
                                                     "--mode", "b", "--envs", "all", "--beta", BETA, "--lam", LAM, "--stage", "select",
                                                     "--set", "train.lr=1e-4"], sim_ok)
    add(3, "V3_final", "Thân ViT, train gọn", ["src.train", "--exp", "V3_vit_final", "--trunk", "vit", "--pretrained", "1", "--mode", "b",
                                               "--envs", "all", "--stage", "final", "--keep-from", "V3_vit_vrex", "--seeds", "0",
                                               "--set", "train.lr=1e-4"], [("run", "V3_vit_vrex")])
    cvx = "timm:convnext_tiny.fb_in22k"
    add(3, "S2_vrex", "Thân ConvNeXt + cổng", ["src.train", "--exp", "S_gated_convnext_vrex", "--trunk", cvx, "--pretrained", "1",
                                               "--mode", "b", "--envs", "all", "--beta", BETA, "--lam", LAM, "--stage", "select",
                                               "--set", "train.lr=1e-4"], sim_ok)
    add(3, "S2_final", "Thân ConvNeXt, train gọn", ["src.train", "--exp", "S_gated_convnext_final", "--trunk", cvx, "--pretrained", "1",
                                                    "--mode", "b", "--envs", "all", "--stage", "final", "--keep-from",
                                                    "S_gated_convnext_vrex", "--seeds", "0", "1", "2", "--set", "train.lr=1e-4"],
        [("run", "S_gated_convnext_vrex")])
    # --- So sánh chuẩn với các phương pháp tổng quát hoá miền khác (cùng dữ liệu, cùng môi trường, cùng ngân sách)
    S3 = ["--seeds", "0", "1", "2"]
    for pen, b in (("irm", BETA), ("groupdro", "0")):
        tag = "irm" if pen == "irm" else "dro"
        add(3, f"DG_{tag}_plain", f"{pen} trên mọi nhóm (không cổng)",
            ["src.train", "--exp", f"DG_{tag}_plain", "--mode", "b", "--envs", "all", "--penalty", pen, "--beta", b,
             "--stage", "final", *S3], sim_ok)
        add(3, f"DG_{tag}_select", f"{pen} + cổng (chọn)",
            ["src.train", "--exp", f"DG_{tag}_select", "--mode", "b", "--envs", "all", "--penalty", pen, "--beta", b,
             "--lam", LAM, "--stage", "select"], sim_ok)
        add(3, f"DG_{tag}_final", f"{pen} + cổng (train gọn)",
            ["src.train", "--exp", f"DG_{tag}_final", "--mode", "b", "--envs", "all", "--stage", "final",
             "--keep-from", f"DG_{tag}_select", *S3], [("run", f"DG_{tag}_select")])
    add(3, "RAND_final", "Đối chứng: chọn NGẪU NHIÊN cùng số nhóm",
        ["src.train", "--exp", "RAND_final", "--mode", "b", "--envs", "all", "--stage", "final",
         "--keep-from", "N4_b_vrex", "--keep-random", *S3], [("run", "N4_b_vrex")])
    add(3, "ALIGNED", "Baseline Aligned Datasets (ResNet-50, ảnh thật vs tái tạo VAE SD)",
        ["src.train", "--exp", "ALIGNED", "--trunk", "resnet50", "--pretrained", "1", "--mode", "a", "--envs", "vae_sd",
         *S3, "--set", "train.lr=1e-4"], lists("sim_vae_sd"))
    add(3, "STAB", "Ổn định cổng: lặp lại N4 select với seed 1, 2",
        ["src.train", "--exp", "STAB_N4_vrex", "--mode", "b", "--envs", "all", "--beta", BETA, "--lam", LAM,
         "--stage", "select", "--seeds", "1", "2"], sim_ok)
    for r in ("N2_vrex", "N4_b_vrex", "S_gated_convnext_vrex"):
        add(3, f"PLOT_{r}", f"Hình bản đồ cổng {r}", ["src.plots", "gates", "--run", r], [("run", r)])

    # ---------------- Đợt 4: ablation, dữ liệu, ProGAN, N5
    for b in ("1", "100"):
        add(4, f"E4_beta{b}", f"Ablation beta={b}", ["src.train", "--exp", f"E4_beta{b}", "--mode", "b", "--envs", "all",
                                                     "--beta", b, "--lam", LAM, "--stage", "select"], sim_ok)
    add(4, "E4_nogate", "Ablation không phạt cổng", ["src.train", "--exp", "E4_nogate", "--mode", "b", "--envs", "all",
                                                     "--beta", BETA, "--lam", "0", "--stage", "select"], sim_ok)
    add(4, "E4_noaug", "Ablation không augmentation", ["src.train", "--exp", "E4_noaug", "--mode", "b", "--envs", "all", "--stage",
                                                       "final", "--keep-from", "N4_b_vrex", "--set", "train.aug_prob=0"],
        [("run", "N4_b_vrex")])
    for n in ("1000", "5000", "20000"):
        add(4, f"E5_n{n}", f"Hiệu quả dữ liệu {n} ảnh", ["src.train", "--exp", f"E5_n{n}", "--mode", "b", "--envs", "all", "--stage",
                                                        "final", "--keep-from", "N4_b_vrex", "--n-train", n, "--seeds", "0", "1", "2"],
            [("run", "N4_b_vrex")])
    add(4, "E6_progan", "Giao thức ProGAN 4 lớp", ["src.train", "--exp", "E6_progan", "--protocol", "progan4", "--mode", "b", "--envs",
                                                   "all", "--stage", "final", "--keep-from", "N4_b_vrex", "--seeds", "0", "1", "2"],
        [("run", "N4_b_vrex"), ("list", "progan4_train")])
    for k in range(1, len(fams) + 1):
        add(4, f"N5_k{k}", f"Dùng {k} họ mô phỏng", ["src.train", "--exp", f"N5_k{k}", "--mode", "a", "--envs", ",".join(fams[:k]),
                                                     "--seeds", "0"], [("list", f"sim_{x}") for x in fams[:k]])

    # ---------------- Đợt 5: đánh giá lớn
    eval_lists = ["genimage_all_val", "genimage_all_val_debiased", "genimage_hard4_val"] + bench
    main_runs = ["N2_erm_s*", "N2_final_s*", "N4_b_*_s*", "E1_*", "FB_*", "V*", "E6_*", "S_*", "DG_*_s*", "RAND_*", "ALIGNED_*",
                 "E4_noaug", "E5_*", "N1_*", "N5_*"]
    add(5, "EVAL_CLEAN", "Đánh giá sạch mọi run trên mọi benchmark (tách seen/unseen)",
        ["src.evaluate", "run", "--runs", *main_runs, "--lists", *eval_lists])
    # Độ bền cho MỌI phương pháp trong bảng chính (ảnh đã biến đổi), trên cả test gốc và test sạch
    robust_runs = ["N4_b_final_s*", "N4_b_erm_s0", "N2_final_s0", "N2_erm_s0", "S_gated_convnext_final_s0", "V3_vit_final_s0",
                   "RAND_final_s0", "DG_*_final_s0", "E1_npr_raw_s0", "E1_npr_deb_s0", "E1_hh_raw_s0", "E1_hh_deb_s0",
                   "E1_clip_raw_s0", "E1_clip_deb_s0", "E1_fft_deb_s0", "E1_wpt_deb_s0", "E1_rgb_deb_s0", "FB_*",
                   "S_clip_ft_s0", "S_clip_lp_s0", "S_convnext_s0", "S_resnet50_s0", "S_dinov2_lp_s0", "V2_vit_rgb_s0", "ALIGNED_s0"]
    add(5, "EVAL_ROBUST", "Độ bền (ảnh đã biến đổi: JPEG/resize/blur/noise...) cho mọi phương pháp, test gốc + sạch",
        ["src.evaluate", "run", "--runs", *robust_runs, "--lists", "genimage_all_val", "genimage_all_val_debiased",
         "test_chameleon", "--robust", "all"])
    add(5, "EXPORT", "Xuất danh sách ảnh test cho baseline chạy bằng code gốc",
        ["src.evaluate", "export-lists", "--lists", *eval_lists, "--out", "ext_lists"])
    add(5, "IMPORT", "Nhập điểm baseline ngoài từ ext_scores/<TÊN>/<danh sách>.csv",
        ["src.evaluate", "import-dir", "--dir", "ext_scores"], [("path", str(ROOT / "ext_scores"))])
    pairs = [("N4_b_final_s0", "N4_b_erm_s0", "cổng vs ERM cùng dữ liệu"),
             ("N4_b_final_s0", "ALIGNED_s0", "vs Aligned Datasets"),
             ("N4_b_final_s0", "E1_npr_raw_s0", "vs NPR"),
             ("N4_b_final_s0", "DG_irm_final_s0", "V-REx vs IRM"),
             ("N4_b_final_s0", "DG_dro_final_s0", "V-REx vs GroupDRO"),
             ("N4_b_final_s0", "RAND_final_s0", "cổng vs chọn ngẫu nhiên")]
    for k, (a_, b_, d) in enumerate(pairs, 1):
        for lst in ("genimage_all_val", "genimage_hard4_val"):  # hard4 = ADM, GLIDE, VQDM, BigGAN: CHƯA có trong mô phỏng
            add(5, f"DELONG{k}_{lst.split('_')[1]}", f"DeLong {d} ({lst})",
                ["src.evaluate", "compare", "--run", a_, "--run-b", b_, "--list", lst],
                [("run", a_), ("run", b_), ("list", lst)])
    add(5, "PROFILE", "Đo hiệu năng (tham số, FLOPs, ảnh/giây, VRAM)",
        ["src.evaluate", "profile", "--runs", "N4_b_final_s0", "N2_final_s0", "S_gated_convnext_final_s0", "S_*_s0",
         "E1_npr_raw_s0", "ALIGNED_s0", "V*_s0"])
    add(5, "ANA_STAB", "Phân tích ổn định cổng qua seed",
        ["src.analysis", "gate-stability", "--runs", "N4_b_vrex", "STAB_N4_vrex_s1", "STAB_N4_vrex_s2"],
        [("run", "N4_b_vrex"), ("run", "STAB_N4_vrex_s1")])
    add(5, "ANA_INV", "Phân tích: bất biến trên mô phỏng có dự đoán chuyển giao không",
        ["src.analysis", "invariance-transfer", "--gate-run", "N2_vrex", "--target", "genimage_all_val"],
        [("run", "N2_vrex"), ("list", "genimage_all_val")])
    add(5, "TABLES", "Xuất bảng CSV/LaTeX", ["src.evaluate", "tables", "--out", "paper/tables"])
    add(5, "FIG_TRANSFER", "Hình ma trận chuyển giao", ["src.plots", "transfer", "--runs", "N1_*", "--list", "genimage_all_val"])
    add(5, "FIG_ROBUST", "Hình độ bền", ["src.plots", "robust", "--runs", "N4_b_final_s0", "S_gated_convnext_final_s0",
                                         "E1_npr_raw_s0", "E1_hh_raw_s0", "S_clip_ft_s0", "S_convnext_s0", "--list", "genimage_all_val"])
    return steps


# =============================================================================
# 2b. KẾ HOẠCH CỐT LÕI (mặc định) — đúng thiết kế đã chốt cho bài báo
#     Câu hỏi: nhóm đặc trưng ảnh nào tổng quát hoá sang bộ sinh chưa thấy, và có tự động chọn được không?
#     Các giá trị {..} (siêu tham số) được lấy từ <runs>/tuned.json do bước TUNE chọn trên tập VAL.
# =============================================================================
def plan_core(cfg, quick: bool):
    fams = cfg["sim"]["families"]
    M = cfg.get("main", {})
    trunk, vit = M.get("trunk", "timm:convnext_tiny.fb_in22k"), M.get("vit_trunk", "vit")
    core_bench = [f"test_{k}" for k in cfg.get("core_benchmarks", [])]
    p2_bench = [f"test_{k}" for k in cfg.get("protocol2_benchmarks", [])]
    Q = ["train.epochs=1", "train.steps_per_epoch=100"] if quick else []
    lists = lambda *n: [("list", x) for x in n]
    steps = []

    def add(stage, code, desc, args, needs=()):
        a = list(args)
        if Q and a[0] == "src.train":
            a = (a[:a.index("--set") + 1] + Q + a[a.index("--set") + 1:]) if "--set" in a else a + ["--set", *Q]
        if Q and a[0] == "src.tune":
            a = a + ["--space", "quick", "--set", "tune.steps_per_epoch=50", "tune.epochs=1"]
        steps.append(dict(stage=stage, code=code, desc=desc, args=a, needs=list(needs)))

    S3 = ["--seeds", "0", "1", "2"]
    PT = "1" if M.get("pretrained", True) else "0"
    BT = M.get("baseline_trunk", "resnet50")
    MD = M.get("data", "raw")  # raw | debiased (dữ liệu train chính; debiased = đã khử thiên lệch theo Grommelt)
    MAINP = ["--trunk", trunk, "--pretrained", PT, "--mode", M.get("mode", "b"), "--envs", "all"]  # giao thức 2
    MAIN = MAINP + ["--data", MD]
    TR = lists("genimage_sd14_train")
    TRD = lists("genimage_sd14_train" + ("_debiased" if MD == "debiased" else ""))

    # ---------------- Đợt 0: dữ liệu (danh sách, VAL tách từ train, khử thiên lệch, mô phỏng, cache)
    add(0, "D1", "Danh sách GenImage (+ VAL 5% tách từ train)", ["src.data", "make-lists", "--source", "genimage"])
    add(0, "D2", "Danh sách benchmark test", ["src.data", "make-lists", "--source", "benchmarks"])
    add(0, "D3", "Danh sách kho ảnh thật", ["src.data", "make-lists", "--source", "realpool"])
    add(0, "D4", "Giao thức 2: danh sách ProGAN 4 lớp (+ VAL 5%)", ["src.data", "make-lists", "--source", "forensynths"],
        needs=[("path", cfg["forensynths"]["root"])])
    add(0, "D5", "Thống kê kích thước/định dạng", ["src.data", "stats", "--list", "genimage_sd14_train"], TR)
    add(0, "D6_train", "Khử thiên lệch tập train (Grommelt: giả -> JPEG q96; thật JPEG q96, cạnh 450-550)",
        ["src.data", "build-debiased", "--list", "genimage_sd14_train"],
        lists("genimage_sd14_train") + [("missing_list", "genimage_sd14_train_debiased")])
    add(0, "D6_test", "Bản TEST sạch: nén ảnh giả về JPEG q96, giữ mọi ảnh thật (như DDA)",
        ["src.data", "build-debiased", "--list", "genimage_all_val", "--fakes-only"],
        lists("genimage_all_val") + [("missing_list", "genimage_all_val_debiased")])
    for f in fams:  # mô phỏng làm TRƯỚC mọi run train vì VAL holdout cần họ mô phỏng giữ lại
        add(0, f"SIM_{f}", f"Mô phỏng {f}", ["src.simulate", "--family", f],
            lists("realpool") + [("missing_list", f"sim_{f}")])
    add(0, "D8", "Cache crop không mất dữ liệu (tăng tốc train)",
        ["src.data", "cache-crops", "--lists", "genimage_sd14_train", "progan4_train"], TR)  # ảnh mô phỏng đã nhỏ (256px)
    add(0, "D7", "Cache CLIP", ["src.features", "cache-clip", "--lists", "genimage_sd14_train", "genimage_sd14_train_debiased",
                                "genimage_sd14_trainval", "genimage_all_val", "genimage_all_val_debiased", "genimage_hard4_val",
                                *[f"sim_{f}" for f in fams], *core_bench, "progan4_train", "progan4_trainval", *p2_bench], TR)

    # ---------------- Đợt 1: tinh chỉnh siêu tham số trên VAL
    add(1, "TUNE", "Tinh chỉnh siêu tham số (chỉ dùng VAL)", ["src.tune"], TR)

    # ---------------- Đợt 2: "Nhóm nào?" — khảo sát từng loại đặc trưng (cùng thân, cùng lr)
    add(2, "E0", "Kiểm tra thiên lệch dữ liệu", ["src.evaluate", "bias-audit", "--list", "genimage_sd14_train"], TR)
    for f in ["rgb", "wpt", "hh", "npr", "fft", "clip"]:
        for data in ("raw", "debiased"):
            tl = "genimage_all_val" + ("_debiased" if data == "debiased" else "")
            add(2, f"F_{f}_{data[:3]}", f"Chỉ đặc trưng {f} ({'gốc' if data == 'raw' else 'khử thiên lệch'})",
                ["src.train", "--exp", f"F_{f}_{data[:3]}", "--features", f, "--data", data, "--trunk", trunk,
                 "--pretrained", PT, "--mode", "b", "--envs", "none", "--stage", "final", "--seeds", "0",
                 "--set", "train.lr={main_lr}", "train.beta=0", f"train.test_lists=[{tl}]"],
                lists("genimage_sd14_train" + ("_debiased" if data == "debiased" else "")))

    # ---------------- Đợt 2b: MỖI họ đặc trưng trên NHIỀU thân mạng (kiểm tra kết luận không phụ thuộc thân).
    # Thân chính (ConvNeXt-Tiny) đã có ở F_*_deb; thêm ResNet-50 pretrained, ViT-S pretrained, CNN nhỏ kiểu NPR (scratch).
    # Dữ liệu khử thiên lệch, 1 seed, cùng lr. Kết quả gom ở bảng paper/tables/all_results.csv (exp = FB_<họ>_<thân>).
    BACKBONES = {"resnet50": ("timm:resnet50.a1_in1k", PT), "vit": ("vit", PT), "cnn": ("cnn", "0")}
    for f in ["rgb", "wpt", "hh", "npr", "fft"]:
        for bname, (bt, bpt) in BACKBONES.items():
            add(2, f"FB_{f}_{bname}", f"Đặc trưng {f} trên thân {bname} (khử thiên lệch)",
                ["src.train", "--exp", f"FB_{f}_{bname}", "--features", f, "--data", "debiased", "--trunk", bt,
                 "--pretrained", bpt, "--mode", "b", "--envs", "none", "--stage", "final", "--seeds", "0",
                 "--set", "train.lr={main_lr}", "train.beta=0", "train.test_lists=[genimage_all_val_debiased]"],
                lists("genimage_sd14_train_debiased"))

    # ---------------- Đợt 3: phương pháp chính + baseline train lại
    add(3, "M_select", "Phương pháp chính: chọn cổng (V-REx)",
        ["src.train", "--exp", "M_vrex_select", *MAIN, "--stage", "select", "--penalty", "vrex",
         "--beta", "{vrex.beta}", "--lam", "{vrex.lam}", "--set", "train.lr={main_lr}"], TRD)
    add(3, "M_final", "Phương pháp chính: train gọn (3 seed)",
        ["src.train", "--exp", "M_final", *MAIN, "--stage", "final", "--keep-from", "M_vrex_select", *S3,
         "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}"], [("run", "M_vrex_select")])
    add(3, "M_erm", "Đối chứng: mọi nhóm, không cổng (ERM)",
        ["src.train", "--exp", "M_erm", *MAIN, "--stage", "final", "--beta", "0", *S3, "--set", "train.lr={main_lr}"], TRD)
    if MD == "debiased":  # thêm bản train trên dữ liệu GỐC để so với số đã công bố (các bài khác train trên dữ liệu gốc)
        add(3, "M_final_raw", "Phương pháp chính train trên dữ liệu GỐC (để so với số đã công bố)",
            ["src.train", "--exp", "M_final_raw", *MAINP, "--data", "raw", "--stage", "final", "--keep-from", "M_vrex_select",
             *S3, "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}"], [("run", "M_vrex_select")] + TR)
        add(3, "M_erm_raw", "ERM mọi nhóm trên dữ liệu GỐC",
            ["src.train", "--exp", "M_erm_raw", *MAINP, "--data", "raw", "--stage", "final", "--beta", "0", *S3,
             "--set", "train.lr={main_lr}"], TR)
    add(3, "V_select", "Thân ViT: chọn cổng",
        ["src.train", "--exp", "V_vrex_select", "--trunk", vit, "--pretrained", PT, "--mode", "b", "--envs", "all", "--data", MD,
         "--stage", "select", "--beta", "{vrex.beta}", "--lam", "{vrex.lam}", "--set", "train.lr=1e-4"], TR)
    add(3, "V_final", "Thân ViT: train gọn (3 seed)",
        ["src.train", "--exp", "V_final", "--trunk", vit, "--pretrained", PT, "--mode", "b", "--envs", "all", "--data", MD,
         "--stage", "final", "--keep-from", "V_vrex_select", *S3, "--set", "train.lr=1e-4", "train.gate_threshold={vrex.thr}"],
        [("run", "V_vrex_select")])
    add(3, "B_cnnspot", "Baseline CNNSpot (ResNet-50 + blur/JPEG, train lại trên SD1.4)",
        ["src.train", "--exp", "B_cnnspot", "--trunk", BT, "--pretrained", PT, "--mode", "b", "--envs", "none", "--data", MD,
         "--stage", "final", "--beta", "0", *S3, "--set", "train.lr={lr.cnnspot}", "train.aug_prob=0.1"], TR)
    add(3, "B_univfd", "Baseline UnivFD (CLIP ViT-L/14 linear probe, train lại trên SD1.4)",
        ["src.train", "--exp", "B_univfd", "--trunk", "clip_ft", "--mode", "b", "--envs", "none", "--data", MD, "--stage", "final",
         "--beta", "0", *S3, "--set", "train.lr={lr.univfd}", "train.clip_ft_blocks=0"], TR)
    add(3, "B_aligned", "Baseline Aligned (ResNet-50, ảnh thật vs tái tạo VAE SD)",
        ["src.train", "--exp", "B_aligned", "--trunk", BT, "--pretrained", PT, "--mode", "a", "--envs", "vae_sd",
         "--stage", "final", "--beta", "0", *S3, "--set", "train.lr={lr.aligned}"], lists("sim_vae_sd"))

    # ---------------- Giao thức 2 (ProGAN 4 lớp) — để so trực tiếp với NPR, FreqNet, SAFE, FatFormer, C2P-CLIP, Effort, AIDE
    #                 Dùng lại siêu tham số đã tinh chỉnh ở giao thức 1 (ghi rõ trong bài).
    PG = lists("progan4_train")
    P2SET = ["train.val_lists=[progan4_trainval]", "train.lr={main_lr}"]
    add(3, "P_select", "Giao thức 2: chọn cổng (train ProGAN)",
        ["src.train", "--exp", "P_vrex_select", *MAINP, "--protocol", "progan4", "--stage", "select", "--penalty", "vrex",
         "--beta", "{vrex.beta}", "--lam", "{vrex.lam}", "--set", *P2SET], PG)
    add(3, "P_final", "Giao thức 2: train gọn (3 seed)",
        ["src.train", "--exp", "P_final", *MAINP, "--protocol", "progan4", "--stage", "final", "--keep-from", "P_vrex_select",
         *S3, "--set", *P2SET, "train.gate_threshold={vrex.thr}"], [("run", "P_vrex_select")])
    add(3, "P_erm", "Giao thức 2: ERM mọi nhóm (3 seed)",
        ["src.train", "--exp", "P_erm", *MAINP, "--protocol", "progan4", "--stage", "final", "--beta", "0", *S3,
         "--set", *P2SET], PG)

    # ---------------- Đợt 4: ablation — chứng minh "cổng chọn đúng"
    for b in ("1", "100"):
        add(4, f"A_beta{b}_sel", f"Ablation beta={b} (chọn)",
            ["src.train", "--exp", f"A_beta{b}_select", *MAIN, "--stage", "select", "--beta", b, "--lam", "{vrex.lam}",
             "--set", "train.lr={main_lr}"], TRD)
        add(4, f"A_beta{b}_fin", f"Ablation beta={b} (train gọn)",
            ["src.train", "--exp", f"A_beta{b}_final", *MAIN, "--stage", "final", "--keep-from", f"A_beta{b}_select",
             "--seeds", "0", "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}"], [("run", f"A_beta{b}_select")])
    add(4, "A_nopen_sel", "Ablation cổng KHÔNG phạt bất biến (beta=0)",
        ["src.train", "--exp", "A_nopen_select", *MAIN, "--stage", "select", "--beta", "0", "--lam", "{vrex.lam}",
         "--set", "train.lr={main_lr}"], TRD)
    add(4, "A_nopen_fin", "Ablation cổng không phạt (train gọn)",
        ["src.train", "--exp", "A_nopen_final", *MAIN, "--stage", "final", "--keep-from", "A_nopen_select", "--seeds", "0",
         "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}"], [("run", "A_nopen_select")])
    add(4, "RAND", "Đối chứng: chọn NGẪU NHIÊN cùng số nhóm (3 seed)",
        ["src.train", "--exp", "RAND_final", *MAIN, "--stage", "final", "--keep-from", "M_vrex_select", "--keep-random", *S3,
         "--set", "train.lr={main_lr}", "train.gate_threshold={vrex.thr}"], [("run", "M_vrex_select")])
    add(4, "IRM_sel", "IRM + cổng (chọn)",
        ["src.train", "--exp", "DG_irm_select", *MAIN, "--stage", "select", "--penalty", "irm", "--beta", "{irm.beta}",
         "--lam", "{vrex.lam}", "--set", "train.lr={main_lr}"], TRD)
    add(4, "IRM_fin", "IRM + cổng (train gọn, 3 seed)",
        ["src.train", "--exp", "DG_irm_final", *MAIN, "--stage", "final", "--keep-from", "DG_irm_select", *S3,
         "--set", "train.lr={main_lr}", "train.gate_threshold={irm.thr}"], [("run", "DG_irm_select")])
    add(4, "IRM_plain", "IRM trên mọi nhóm, không cổng (3 seed)",
        ["src.train", "--exp", "DG_irm_plain", *MAIN, "--stage", "final", "--penalty", "irm", "--beta", "{irm_plain.beta}",
         *S3, "--set", "train.lr={main_lr}"], TRD)
    add(4, "DRO_sel", "GroupDRO + cổng (chọn)",
        ["src.train", "--exp", "DG_dro_select", *MAIN, "--stage", "select", "--penalty", "groupdro", "--beta", "0",
         "--lam", "{vrex.lam}", "--set", "train.lr={main_lr}", "train.dro_eta={dro.eta}"], TRD)
    add(4, "DRO_fin", "GroupDRO + cổng (train gọn, 3 seed)",
        ["src.train", "--exp", "DG_dro_final", *MAIN, "--stage", "final", "--keep-from", "DG_dro_select", *S3,
         "--set", "train.lr={main_lr}", "train.gate_threshold={dro.thr}"], [("run", "DG_dro_select")])
    add(4, "DRO_plain", "GroupDRO trên mọi nhóm, không cổng (3 seed)",
        ["src.train", "--exp", "DG_dro_plain", *MAIN, "--stage", "final", "--penalty", "groupdro", "--beta", "0", *S3,
         "--set", "train.lr={main_lr}", "train.dro_eta={dro_plain.eta}"], TRD)
    add(4, "STAB", "Ổn định cổng: lặp lại bước chọn với seed 1, 2",
        ["src.train", "--exp", "STAB_vrex_select", *MAIN, "--stage", "select", "--penalty", "vrex", "--beta", "{vrex.beta}",
         "--lam", "{vrex.lam}", "--seeds", "1", "2", "--set", "train.lr={main_lr}"], TRD)

    # ---------------- Đợt 5: đánh giá, baseline ngoài, kiểm định, phân tích, bảng, hình
    test_lists = ["genimage_all_val", "genimage_all_val_debiased", "genimage_hard4_val"] + core_bench
    runs_all = ["M_final_s*", "M_erm_s*", "M_final_raw_s*", "M_erm_raw_s*", "M_vrex_select", "V_final_s*", "B_*_s*", "F_*", "FB_*", "A_*_final_s0", "RAND_final_s*",
                "DG_*_s*"]
    add(5, "EVAL_CLEAN", "Đánh giá TEST (một lần) mọi run, tách bộ sinh đã/chưa mô phỏng",
        ["src.evaluate", "run", "--runs", *runs_all, "--lists", *test_lists])
    robust_runs = ["M_final_s*", "M_erm_s0", "V_final_s0", "B_cnnspot_s0", "B_univfd_s0", "B_aligned_s0", "F_npr_raw_s0"]
    add(5, "EVAL_ROBUST", "Độ bền JPEG/resize/... (tập con cố định + clean_sub)",
        ["src.evaluate", "run", "--runs", *robust_runs, "--lists", "genimage_all_val", *core_bench[:1], "--robust", "all"])
    add(5, "EVAL_P2", "Giao thức 2: đánh giá TEST (ForenSynths, UnivFD, AIGCDetect)",
        ["src.evaluate", "run", "--runs", "P_final_s*", "P_erm_s*", "P_vrex_select", "--lists", *p2_bench],
        [("run", "P_vrex_select")])
    add(5, "EXPORT", "Xuất danh sách ảnh test cho baseline chạy bằng code gốc (ext_lists/)",
        ["src.evaluate", "export-lists", "--lists", *test_lists, *p2_bench, "--out", "ext_lists"])
    add(5, "IMPORT", "Nhập điểm baseline ngoài từ ext_scores/<TÊN>/<danh sách>.csv",
        ["src.evaluate", "import-dir", "--dir", "ext_scores"], [("path", str(ROOT / "ext_scores"))])
    rivals = [("M_erm_s0", "mọi nhóm, không cổng"), ("RAND_final_s0", "chọn ngẫu nhiên"), ("DG_irm_final_s0", "IRM"),
              ("DG_dro_final_s0", "GroupDRO"), ("B_aligned_s0", "Aligned"), ("B_univfd_s0", "UnivFD"),
              ("B_cnnspot_s0", "CNNSpot"), ("EXT_NPR", "NPR (checkpoint gốc)"), ("EXT_C2P-CLIP", "C2P-CLIP"),
              ("EXT_DRCT", "DRCT"), ("EXT_AIDE", "AIDE")]
    for k, (rb, d) in enumerate(rivals, 1):
        for lst in ("genimage_all_val", "genimage_hard4_val"):
            need = [("run", "M_final_s0"), ("list", lst)]
            need.append(("path", str(Path(cfg["paths"]["runs"]) / rb / f"preds_clean_{lst}.npz")) if rb.startswith("EXT_")
                        else ("run", rb))
            add(5, f"DL{k}_{lst.split('_')[1]}", f"DeLong: phương pháp chính vs {d} ({lst})",
                ["src.evaluate", "compare", "--run", "M_final_s0", "--run-b", rb, "--list", lst], need)
    add(5, "PROFILE", "Hiệu năng (tham số, FLOPs, ảnh/giây, VRAM)",
        ["src.evaluate", "profile", "--runs", "M_final_s0", "M_erm_s0", "V_final_s0", "B_*_s0", "F_npr_raw_s0"])
    add(5, "ANA_STAB", "Phân tích: cổng có ổn định qua seed",
        ["src.analysis", "gate-stability", "--runs", "M_vrex_select", "STAB_vrex_select_s1", "STAB_vrex_select_s2"],
        [("run", "M_vrex_select"), ("run", "STAB_vrex_select_s1")])
    add(5, "ANA_INV", "Phân tích: bất biến trên mô phỏng có dự đoán tổng quát hoá",
        ["src.analysis", "invariance-transfer", "--gate-run", "M_vrex_select", "--target", "genimage_all_val"],
        [("run", "M_vrex_select"), ("list", "genimage_all_val")])
    add(5, "FIG_GATES", "Hình bản đồ cổng", ["src.plots", "gates", "--run", "M_vrex_select"], [("run", "M_vrex_select")])
    add(5, "FIG_ROBUST", "Hình độ bền", ["src.plots", "robust", "--runs", "M_final_s0", "M_erm_s0", "V_final_s0",
                                         "B_cnnspot_s0", "B_univfd_s0", "B_aligned_s0", "--list", "genimage_all_val"])
    add(5, "TABLES", "Xuất bảng CSV/LaTeX", ["src.evaluate", "tables", "--out", "paper/tables"])
    add(5, "COMPARE", "Bảng so sánh với các bài báo (số chạy thật + số đã công bố ‡/†), Acc và AP",
        ["src.compare", "--out", "paper/tables"])
    add(5, "DROP", "Bảng: mỗi mô hình sụt bao nhiêu khi bỏ đường tắt JPEG (test gốc vs test sạch)",
        ["src.compare", "--drop", "--out", "paper/tables"])
    return steps


# Profile "conf": bản RÚT GỌN cho hội nghị hạng B (~35 bước, 6-10 giờ GPU). Giữ: dữ liệu, TUNE, khảo sát 5 họ đặc trưng
# (gốc vs sạch), phương pháp chính + ERM + bản train dữ liệu gốc (để so số đã công bố), 2 baseline train lại (CNNSpot,
# UnivFD), ablation cổng-không-phạt + chọn ngẫu nhiên + ổn định cổng, đánh giá sạch + độ bền, DeLong, bảng, hình.
# Bỏ: ViT, Aligned, giao thức 2, quét beta, IRM, GroupDRO, PROFILE, phân tích bất biến->chuyển giao (để dành bản tạp chí).
CONF_CODES = {
    "D1", "D2", "D3", "D5", "D6_train", "D6_test", "D8", "D7", "TUNE", "E0",
    "M_select", "M_final", "M_erm", "M_final_raw", "B_cnnspot", "B_univfd",
    "A_nopen_sel", "A_nopen_fin", "RAND", "STAB",
    "EVAL_CLEAN", "EVAL_ROBUST", "EXPORT", "IMPORT", "ANA_STAB", "FIG_GATES", "FIG_ROBUST", "TABLES", "COMPARE", "DROP",
}
CONF_PREFIX = ("SIM_", "F_", "DL1_", "DL2_", "DL6_", "DL7_")  # mô phỏng, 10 run đặc trưng, DeLong vs ERM / ngẫu nhiên / UnivFD / CNNSpot


# --may-yeu: GPU 4 GB (GTX 1650...). Giữ ĐỦ mọi hướng thực nghiệm, chỉ đổi ngân sách: cache crop, 3 epoch, tinh chỉnh
# lưới nhỏ, không đánh giá test trong lúc train, 3 seed chỉ cho các dòng chính (còn lại 1 seed), bootstrap 300,
# cộng các cài đặt tăng độ chính xác khi ít epoch (EMA, lr head x5, weight decay 0.05, ngưỡng Acc chọn trên VAL).
MAY_YEU_SET = ["train.epochs=3", "cache.use=true", "train.test_lists=[]",
               "train.ema=0.999", "train.head_lr_mult=5", "train.weight_decay=0.05"]
KEEP_3_SEEDS = {"M_final", "M_erm", "V_final", "P_final", "P_erm"}


def apply_may_yeu(steps, fams):
    out = []
    for s in steps:
        a = list(s["args"]); c = s["code"]
        if a[0] == "src.train":
            if c not in KEEP_3_SEEDS and c != "STAB":
                a = [x for i, x in enumerate(a) if not (x in ("1", "2") and i >= 2 and a[i - 1] in ("0", "1") and "--seeds" in a[:i])]
            a = a + MAY_YEU_SET if "--set" in a else a + ["--set", *MAY_YEU_SET]
        elif a[0] == "src.tune":
            a = a + ["--space", "quick", "--set", "cache.use=true", *MAY_YEU_SET[3:]]
        elif a[:2] == ["src.evaluate", "run"]:
            a = a + ["--set", "eval.bootstrap=300"]
        elif c == "D8":
            a = a + ["genimage_sd14_train_debiased"]  # ảnh mô phỏng đã nhỏ (256px), không cần cache
        out.append({**s, "args": a})
    return out


def plan_vit(cfg, quick: bool):
    """Profile VIT — ba giai đoạn trên CÙNG thân ViT-S pretrained (ImageNet-21k), cùng lr, 1 seed:
      1. ViT TRƯỚC khi kết hợp đặc trưng: chỉ ảnh RGB
      2. ViT SAU khi kết hợp TỪNG đặc trưng: RGB + (wavelet | HH | Fourier | NPR | CLIP), mỗi lần một họ
      3. ViT + TẤT CẢ đặc trưng: ERM; + môi trường mô phỏng; + cổng + phạt V-REx; (đối chứng RAND, IRM, GroupDRO)
    Mỗi mô hình ở giai đoạn 1-2 train 2 lần (dữ liệu sạch / gốc) để tính DROP. Giai đoạn 3 train trên dữ liệu sạch.
    Dữ liệu, tune, đánh giá dùng lại các bước của profile core. Bảng tổng hợp: src.vit_report -> paper/vit/.
    """
    core = plan_core(cfg, quick)
    steps = [s for s in core if s["stage"] == 0 or s["code"] in ("TUNE", "E0")]
    Q = ["train.epochs=1", "train.steps_per_epoch=100"] if quick else []
    # profile VIT chỉ dùng GenImage + môi trường mô phỏng -> chỉ cache CLIP các danh sách này (bỏ benchmark ngoài,
    # ProGAN; hard4 là tập con của all_val nên dùng chung cache). Tiết kiệm nhiều giờ trên GPU 4 GB.
    fams = cfg["sim"]["families"]
    for s in steps:
        if s["code"] == "D7":
            s["args"] = ["src.features", "cache-clip", "--batch", "32", "--lists", "genimage_sd14_train",
                         "genimage_sd14_train_debiased", "genimage_sd14_trainval", "genimage_sd14_trainval_debiased",
                         "genimage_all_val", "genimage_all_val_debiased", *[f"sim_{f}" for f in fams]]
            s["desc"] = "Cache CLIP (chỉ GenImage + môi trường mô phỏng)"

    def lists(*names):
        return [("list", n) for n in names]

    def add(stage, code, desc, args, needs=()):
        a = list(args)
        if Q and a[0] == "src.train":
            a = (a[:a.index("--set") + 1] + Q + a[a.index("--set") + 1:]) if "--set" in a else a + ["--set", *Q]
        steps.append(dict(stage=stage, code=code, desc=desc, args=a, needs=list(needs)))

    VIT = ["--trunk", "vit", "--pretrained", "1", "--seeds", "0"]
    ALL = "rgb,wpt,hh,npr,fft,clip"
    TRD, TR = lists("genimage_sd14_train_debiased"), lists("genimage_sd14_train")

    def single(code, desc, feats, data, stage):
        tl = "genimage_all_val" + ("_debiased" if data == "debiased" else "")
        add(stage, code, desc, ["src.train", "--exp", code, "--features", feats, "--data", data, *VIT, "--mode", "b",
                                "--envs", "none", "--stage", "final", "--beta", "0",
                                "--set", "train.lr=1e-4", f"train.test_lists=[{tl}]"], TRD if data == "debiased" else TR)

    # ---- Giai đoạn 1: ViT trước khi kết hợp đặc trưng (chỉ RGB)
    single("VIT1_rgb_deb", "GĐ1 ViT chỉ RGB (dữ liệu sạch)", "rgb", "debiased", 1)
    single("VIT1_rgb_raw", "GĐ1 ViT chỉ RGB (dữ liệu gốc, để tính DROP)", "rgb", "raw", 1)
    add(1, "VIT1_rgb_env", "GĐ1 ViT chỉ RGB + môi trường mô phỏng (mốc so cho GĐ3 có môi trường)",
        ["src.train", "--exp", "VIT1_rgb_env", "--features", "rgb", "--data", "debiased", *VIT, "--mode", "b", "--envs", "all",
         "--stage", "final", "--beta", "0", "--set", "train.lr=1e-4", "train.test_lists=[genimage_all_val_debiased]"], TRD)
    # ---- Giai đoạn 2: ViT (ảnh RGB) KẾT HỢP từng đặc trưng
    # Luôn giữ nhóm RGB: so được trực tiếp với GĐ1 (ViT chỉ RGB) -> phần chênh là đóng góp của đặc trưng thêm vào.
    # (Trước đây chỉ đưa riêng đặc trưng vào: với fft/clip là đặc trưng vector nên mô hình KHÔNG có thân ViT.)
    for f, name in [("wpt", "wavelet 16 dải"), ("hh", "HH"), ("fft", "phổ Fourier 8 vành"), ("npr", "NPR"), ("clip", "CLIP")]:
        single(f"VIT2_{f}_deb", f"GĐ2 ViT RGB + {name} (dữ liệu sạch)", f"rgb,{f}", "debiased", 2)
        single(f"VIT2_{f}_raw", f"GĐ2 ViT RGB + {name} (dữ liệu gốc, DROP)", f"rgb,{f}", "raw", 2)
    # ---- Giai đoạn 3: ViT + tất cả đặc trưng
    single("VIT3_all_erm", "GĐ3 ViT + 27 nhóm + CLIP, dạy thường (ERM), không môi trường", ALL, "debiased", 3)
    ENV = ["src.train", "--features", ALL, "--data", "debiased", *VIT, "--mode", "b", "--envs", "all"]
    add(3, "VIT3_all_erm_env", "GĐ3 ViT + tất cả, ERM + môi trường mô phỏng",
        [*ENV, "--exp", "VIT3_all_erm_env", "--stage", "final", "--beta", "0",
         "--set", "train.lr=1e-4", "train.test_lists=[genimage_all_val_debiased]"], TRD)
    ENV_NS = [x for i, x in enumerate(ENV) if not (x == "--seeds" or (i > 0 and ENV[i - 1] == "--seeds"))]  # select: không hậu tố _s0
    add(3, "VIT3_vrex_sel", "GĐ3 ViT + tất cả + cổng + phạt V-REx (chọn cổng)",
        [*ENV_NS, "--exp", "VIT3_all_vrex_select", "--stage", "select", "--penalty", "vrex", "--beta", "{vrex.beta}",
         "--lam", "{vrex.lam}", "--set", "train.lr=1e-4"], TRD)
    add(3, "VIT3_vrex_fin", "GĐ3 ViT + tất cả + cổng + V-REx (train gọn với nhóm được giữ)",
        [*ENV, "--exp", "VIT3_all_vrex_final", "--stage", "final", "--keep-from", "VIT3_all_vrex_select",
         "--set", "train.lr=1e-4", "train.gate_threshold={vrex.thr}", "train.test_lists=[genimage_all_val_debiased]"],
        [("run", "VIT3_all_vrex_select")])
    add(3, "VIT3_rand", "GĐ3 đối chứng: chọn ngẫu nhiên cùng số nhóm",
        [*ENV, "--exp", "VIT3_all_rand", "--stage", "final", "--keep-from", "VIT3_all_vrex_select", "--keep-random",
         "--set", "train.lr=1e-4", "train.gate_threshold={vrex.thr}", "train.test_lists=[genimage_all_val_debiased]"],
        [("run", "VIT3_all_vrex_select")])
    add(4, "VIT3_irm", "GĐ3 đối chứng: phạt IRM, mọi nhóm",
        [*ENV, "--exp", "VIT3_all_irm", "--stage", "final", "--penalty", "irm", "--beta", "{irm_plain.beta}",
         "--set", "train.lr=1e-4", "train.test_lists=[genimage_all_val_debiased]"], TRD)
    add(4, "VIT3_dro", "GĐ3 đối chứng: GroupDRO, mọi nhóm",
        [*ENV, "--exp", "VIT3_all_dro", "--stage", "final", "--penalty", "groupdro", "--beta", "0",
         "--set", "train.lr=1e-4", "train.dro_eta={dro_plain.eta}", "train.test_lists=[genimage_all_val_debiased]"], TRD)
    # ---- Đánh giá: test gốc + sạch, từng generator; độ bền; bảng
    add(5, "VIT_EVAL", "Đánh giá mọi run ViT trên test gốc và sạch (tách seen/unseen, từng generator)",
        ["src.evaluate", "run", "--runs", "VIT*", "--lists", "genimage_all_val", "genimage_all_val_debiased"])
    add(5, "VIT_ROBUST", "Độ bền (ảnh đã biến đổi) cho mọi run ViT, test gốc + sạch",
        ["src.evaluate", "run", "--runs", "VIT*", "--lists", "genimage_all_val", "genimage_all_val_debiased", "--robust", "all"])
    add(5, "TABLES", "Xuất bảng CSV/LaTeX", ["src.evaluate", "tables", "--out", "paper/tables"])
    add(5, "VIT_REPORT", "Bảng ba giai đoạn ViT + theo generator + top 3 (paper/vit/)",
        ["src.vit_report", "--out", "paper/vit"])
    return steps


def plan_vitnhanh(cfg, quick: bool):
    """Profile VITNHANH — bản rút gọn của VIT để xong trong ~6-8 giờ trên GTX 1650 (cùng câu hỏi, ít run hơn):
      GĐ1: ViT chỉ RGB (sạch + gốc để có DROP)   GĐ2: ViT + từng đặc trưng (sạch)
      GĐ3: ViT + tất cả (ERM) và ViT + tất cả + cổng + V-REx (select -> final)
    Rút gọn: test 600 ảnh mỗi (generator, nhãn); môi trường mô phỏng 4000 ảnh mỗi họ; không TUNE (dùng tuned.json nếu
    đã chép từ máy khác, không thì giá trị mặc định); không độ bền, không RAND/IRM/GroupDRO, không bản gốc của GĐ2.
    Muốn đủ thì chạy tiếp --profile vit sau (run đã xong được bỏ qua nếu trùng tên)."""
    full = plan_vit(cfg, quick)
    fams = [f for f in cfg["sim"]["families"]]
    N_TEST, N_ENV = (20, 20) if quick else (600, 4000)
    keep0 = {"D1", "D3", "D5", "D6_train", "D6_test", "D8"}  # D3: kho ảnh thật cho mô phỏng (tạo lại lists/sim_*)
    steps = [s for s in full if s["stage"] == 0 and (s["code"] in keep0 or s["code"].startswith("SIM_"))]

    def add(stage, code, desc, args, needs=()):
        steps.append(dict(stage=stage, code=code, desc=desc, args=list(args), needs=list(needs)))

    T_RAW, T_CL = f"genimage_all_val_s{N_TEST}", f"genimage_all_val_debiased_s{N_TEST}"
    add(0, "CUT_TEST", f"Test rút gọn: {N_TEST} ảnh mỗi (generator, nhãn), gốc + sạch",
        ["src.data", "cut-list", "--list", "genimage_all_val", "--n", str(N_TEST), "--out", T_RAW])
    add(0, "CUT_TEST_CL", "Test sạch rút gọn",
        ["src.data", "cut-list", "--list", "genimage_all_val_debiased", "--n", str(N_TEST), "--out", T_CL])
    for f in fams:
        add(0, f"CUT_SIM_{f}", f"Môi trường {f} rút gọn ({N_ENV} ảnh mỗi nhãn)",
            ["src.data", "cut-list", "--list", f"sim_{f}", "--n", str(N_ENV), "--out", f"sim_{f}_s{N_ENV}"])
    add(0, "D7", "Cache CLIP (chỉ danh sách rút gọn)",
        ["src.features", "cache-clip", "--batch", "32", "--lists", "genimage_sd14_train_debiased",
         "genimage_sd14_trainval_debiased", "genimage_sd14_trainval", T_RAW, T_CL, *[f"sim_{f}_s{N_ENV}" for f in fams]])
    SET = [f"train.env_suffix=_s{N_ENV}", "train.val_max_per_source=300"]
    want = {"VIT1_rgb_deb", "VIT1_rgb_raw", "VIT2_wpt_deb", "VIT2_hh_deb", "VIT2_fft_deb", "VIT2_npr_deb",
            "VIT2_clip_deb", "VIT3_all_erm", "VIT3_vrex_sel", "VIT3_vrex_fin"}
    for s in full:
        if s["code"] in want:
            a = list(s["args"])
            a = [x.replace("genimage_all_val_debiased]", f"{T_CL}]").replace("genimage_all_val]", f"{T_RAW}]") for x in a]
            a = a[:a.index("--set") + 1] + SET + a[a.index("--set") + 1:] if "--set" in a else a + ["--set", *SET]
            steps.append({**s, "args": a})
    add(5, "VIT_EVAL", "Đánh giá các run ViT trên test gốc + sạch rút gọn (từng generator, 4 độ đo)",
        ["src.evaluate", "run", "--runs", "VIT*", "--lists", T_RAW, T_CL])
    add(5, "TABLES", "Xuất bảng CSV/LaTeX", ["src.evaluate", "tables", "--out", "paper/tables"])
    add(5, "VIT_REPORT", "Bảng ba giai đoạn ViT + theo generator + top 3 (paper/vit/)",
        ["src.vit_report", "--out", "paper/vit", "--raw-list", T_RAW, "--clean-list", T_CL])
    return steps


# Profile VITTOIUU — vitnhanh tối ưu thời gian, chỉ giữ đúng các run cho câu hỏi
#   "ViT trước vs sau khi kết hợp từng đặc trưng / tất cả đặc trưng + phạt V-REx":
#   - bỏ mô phỏng vae_flux (cần đăng nhập Hugging Face, đang lỗi; chỉ dùng làm VAL holdout -> VAL tự lùi về indomain)
#   - bỏ VIT1_rgb_raw (chỉ để tính cột DROP)
#   - luôn bật chế độ --may-yeu (cache crop, 3 epoch, không test trong lúc train, EMA, bootstrap 300)
VITTOIUU_DROP = {"SIM_vae_flux", "CUT_SIM_vae_flux", "VIT1_rgb_raw"}


def plan_vittoiuu(cfg, quick: bool):
    steps = [s for s in plan_vitnhanh(cfg, quick) if s["code"] not in VITTOIUU_DROP]
    for s in steps:
        if s["code"] == "D7":
            s["args"] = [x for x in s["args"] if not x.startswith("sim_vae_flux")]
    return steps


def plan(cfg, quick: bool, profile: str = "core", may_yeu: bool = False):
    if profile == "full":
        steps = plan_full(cfg, quick)
    elif profile == "vit":
        steps = plan_vit(cfg, quick)
    elif profile == "vitnhanh":
        steps = plan_vitnhanh(cfg, quick)
    elif profile == "vittoiuu":
        steps, may_yeu = plan_vittoiuu(cfg, quick), True
    else:
        steps = plan_core(cfg, quick)
    if profile == "conf":
        steps = [s for s in steps if s["code"] in CONF_CODES or s["code"].startswith(CONF_PREFIX)]
        steps.append(dict(stage=5, code="SHORT", desc="Gom bảng/hình cho bài hội nghị (paper/short/)",
                          args=["src.short_paper", "--out", "paper/short"], needs=[]))
    if may_yeu:
        steps = apply_may_yeu(steps, cfg["sim"]["families"])
    return steps


_TOK = __import__("re").compile(r"\{([a-z_]+(?:\.[a-z_]+)*)\}")


def resolve_args(args, tuned):
    """Thay {vrex.beta}, {main_lr}... bằng giá trị đã tinh chỉnh (tuned.json) tại thời điểm chạy."""
    def look(m):
        v = tuned
        for k in m.group(1).split("."):
            v = v[k]
        return f"{v:g}" if isinstance(v, float) else str(v)
    return [_TOK.sub(look, x) for x in args]


# =============================================================================
# 3. CHẠY
# =============================================================================
def needs_ok(cfg, needs):
    from src.config import lists_dir
    runs = Path(cfg["paths"]["runs"])
    for kind, val in needs:
        if kind == "list" and not (lists_dir(cfg) / f"{val}.csv").exists():
            return False, f"chưa có lists/{val}.csv"
        if kind == "missing_list" and (lists_dir(cfg) / f"{val}.csv").exists():
            return False, "đã làm xong trước đó"
        if kind == "path" and not Path(val).exists():
            return False, f"chưa có {val}"
        if kind == "run" and not (runs / val / "result.json").exists():
            return False, f"chưa có run {val}"
        if kind == "any_sim" and not any((lists_dir(cfg) / f"sim_{f}.csv").exists() for f in val):
            return False, "chưa có dữ liệu mô phỏng (đợt 2)"
    return True, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--only", nargs="*", help="chỉ chạy các bước có mã này, ví dụ --only E1_npr_raw N2_vrex")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--profile", choices=["conf", "core", "full", "vit", "vitnhanh", "vittoiuu"], default="core",
                    help="conf: ~35 bước rút gọn cho hội nghị hạng B | core (mặc định): ~87 bước bản tạp chí | full: ~110 bước luận văn")
    ap.add_argument("--may-yeu", action="store_true", help="GPU 4 GB: giữ đủ mọi hướng, giảm ngân sách (xem MAY_YEU_SET)")
    ap.add_argument("--prepare-data", action="store_true", help="tải + giải nén + kiểm tra dữ liệu (src.prepare_data)")
    ap.add_argument("--data-plan", default="core", help="fit75 (ổ ~75 GB) | lite | lite_p2 | core | core_p2 | full | minimal (dùng với --prepare-data)")
    a = ap.parse_args()

    if a.prepare_data:
        sys.exit(subprocess.run([PY, "-m", "src.prepare_data", "--plan", a.data_plan, "--config", a.config], cwd=ROOT).returncode)

    if a.install:
        install()
    if a.smoke:
        sys.exit(subprocess.run([PY, str(ROOT / "tests" / "smoke_test.py")], cwd=ROOT).returncode)

    from src.config import load_config
    cfg = load_config(a.config)
    if a.check or a.install:
        check(cfg)
        return
    if a.quick:
        # Chạy thử KHÔNG được ghi vào thư mục kết quả thật (nếu không, lần chạy thật sẽ tưởng các run đã xong và bỏ qua)
        import yaml
        qr = Path(str(cfg["paths"]["runs"]).rstrip("/\\") + "_quick")
        qr.mkdir(parents=True, exist_ok=True)
        cfg["paths"]["runs"] = str(qr.as_posix())
        qcfg = qr / "config_quick.yaml"
        qcfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        a.config = str(qcfg)
        print(f"[--quick] kết quả chạy thử ghi vào {qr} (tách khỏi kết quả thật)")

    from src.tune import load_tuned
    steps = [s for s in plan(cfg, a.quick, a.profile, a.may_yeu) if s["stage"] in a.stages and (not a.only or s["code"] in a.only)]
    if a.list:
        tuned = load_tuned(cfg)
        print(f"Siêu tham số: {tuned['_source']}")
        for s in steps:
            print(f"[đợt {s['stage']}] {s['code']:24} {s['desc']}\n      python -m {' '.join(resolve_args(s['args'], tuned))}")
        print(f"\nTổng {len(steps)} bước (profile {a.profile}).")
        return

    if not check(cfg) and 0 in a.stages:
        print("\nCòn mục [THIẾU] bắt buộc — sửa config.yaml / cài thư viện rồi chạy lại. (Thử quy trình: python run_all.py --smoke)")
        sys.exit(1)

    runs = Path(cfg["paths"]["runs"]); runs.mkdir(parents=True, exist_ok=True)
    log_path = runs / "run_all.log"
    summary = []
    t_all = time.time()
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | đợt {a.stages} | quick={a.quick} =====\n")
        for i, s in enumerate(steps, 1):
            ok, why = needs_ok(cfg, s["needs"])
            head = f"[{i}/{len(steps)}] đợt {s['stage']} | {s['code']} | {s['desc']}"
            if not ok:
                print(f"{head}\n    -> BỎ QUA: {why}")
                summary.append((s["code"], "bỏ qua", why, 0)); logf.write(f"{head} -> bỏ qua: {why}\n")
                continue
            args = resolve_args(s["args"], load_tuned(cfg))  # đọc lại tuned.json: bước TUNE có thể vừa ghi
            cmd = [PY, "-m", *args, "--config", a.config]
            print(f"\n{'=' * 80}\n{head}\n    python -m {' '.join(args)}\n{'=' * 80}", flush=True)
            logf.write(f"{head}\n  {' '.join(cmd)}\n"); logf.flush()
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            dt = time.time() - t0
            status = "xong" if rc == 0 else f"LỖI (mã {rc})"
            summary.append((s["code"], status, "", dt)); logf.write(f"  -> {status} sau {dt / 60:.1f} phút\n"); logf.flush()
            if rc != 0 and a.stop_on_error:
                break

    print(f"\n{'=' * 80}\nTỔNG KẾT ({(time.time() - t_all) / 3600:.2f} giờ) — log: {log_path}")
    for code, st, why, dt in summary:
        print(f"  {code:26} {st:12} {why if why else f'{dt / 60:.1f} phút'}")
    n_err = sum(1 for _, st, _, _ in summary if st.startswith("LỖI"))
    print(f"\n{n_err} bước lỗi. Chạy lại cùng lệnh: bước đã xong được bỏ qua, bước lỗi được thử lại.")
    print("Kết quả: bảng paper/tables, hình paper/figures, chi tiết từng run trong", runs)


if __name__ == "__main__":
    main()
