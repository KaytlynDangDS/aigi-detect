"""Kiểm tra nhanh toàn bộ quy trình trên dữ liệu giả lập nhỏ (chạy được trên CPU, ~vài phút).

  python tests/smoke_test.py            # không cần tải gì
  python tests/smoke_test.py --clip     # thêm nhóm CLIP (tải CLIP ViT-B-32 ~350MB)
  python tests/smoke_test.py --vae      # thêm họ mô phỏng vae_sd (tải VAE ~330MB)

Tạo thư mục tạm .smoke/ trong project: ảnh "thật" (JPEG, kích thước ngẫu nhiên) và ảnh "giả"
(PNG, có dấu vết upsampling) theo cấu trúc GenImage, rồi chạy: make-lists -> khử thiên lệch -> mô phỏng
-> train select/final (CNN + ViT) -> LR -> đánh giá + độ bền -> kiểm tra thiên lệch -> bảng -> profile.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".smoke"


def smooth_image(rng, h, w):
    """Ảnh 'tự nhiên' giả lập: nhiễu tần số thấp + gradient."""
    base = rng.random((h // 16 + 2, w // 16 + 2, 3))
    img = Image.fromarray((base * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(img).astype(np.float32) + rng.normal(0, 6, (h, w, 3))  # nhiễu cảm biến
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def fake_image(rng, size, mode):
    """Ảnh 'sinh' giả lập: tạo ở 1/2 kích thước rồi upsample (để lại dấu vết lưới)."""
    small = smooth_image(rng, size // 2, size // 2)
    return small.resize((size, size), Image.NEAREST if mode == 0 else Image.BILINEAR)


def make_data(n=60):
    rng = np.random.default_rng(0)
    gens = {"sd14": (512, 0), "adm": (256, 1), "biggan": (256, 0)}
    for g, (size, mode) in gens.items():
        for split, k in (("train", n), ("val", n // 3)):
            if g != "sd14" and split == "train":
                continue
            d = TMP / "raw" / "genimage" / g
            (d / split / "ai").mkdir(parents=True, exist_ok=True)
            (d / split / "nature").mkdir(parents=True, exist_ok=True)
            for i in range(k):
                fake_image(rng, size, mode).save(d / split / "ai" / f"{i}.png")
                h, w = rng.integers(300, 560, 2)
                smooth_image(rng, int(h), int(w)).save(d / split / "nature" / f"{i}.JPEG", "JPEG", quality=96)
    # benchmark kiểu thư mục: 2 tập con chỉ có ảnh giả + ảnh thật chung
    b = TMP / "raw" / "test" / "toybench"
    for sub, mode in (("genA", 0), ("genB", 1)):
        (b / sub / "fake").mkdir(parents=True, exist_ok=True)
        for i in range(15):
            fake_image(rng, 384, mode).save(b / sub / "fake" / f"{i}.png")
    (b / "shared" / "real").mkdir(parents=True, exist_ok=True)
    for i in range(20):
        smooth_image(rng, 400, 400).save(b / "shared" / "real" / f"{i}.jpg", "JPEG", quality=95)
    # giao thức 2: ProGAN 4 lớp (train) + 3 benchmark test đúng cấu trúc thật
    def pair(d, k=8, size=256, mode=0, real="0_real", fake="1_fake"):
        (d / real).mkdir(parents=True, exist_ok=True); (d / fake).mkdir(parents=True, exist_ok=True)
        for i in range(k):
            fake_image(rng, size, mode).save(d / fake / f"{i}.png")
            smooth_image(rng, size, size).save(d / real / f"{i}.png")
    for c in ("car", "cat", "chair", "horse"):
        pair(TMP / "raw" / "forensynths" / "train" / c, k=10)
    for g in ("progan", "stylegan/bedroom", "stylegan/car", "biggan", "deepfake"):
        pair(TMP / "raw" / "test" / "forensynths" / g, mode=1)
    for g in ("guided", "ldm_200", "glide_100_27", "dalle"):
        pair(TMP / "raw" / "test" / "univfd" / g, real="real", fake="fake")
    for g in ("progan", "ADM", "Midjourney", "stable_diffusion_v_1_4"):
        pair(TMP / "raw" / "test" / "aigcdetect" / g)


def write_config(use_clip):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"] = dict(data_root=str(TMP), lists=str(TMP / "lists"), cache=str(TMP / "cache"), runs=str(TMP / "runs"))
    cfg["genimage"]["root"] = str(TMP / "raw" / "genimage")
    cfg["genimage"]["generators"] = {"sd14": "sd14", "adm": "adm", "biggan": "biggan"}
    cfg["genimage"]["hard4"] = ["adm", "biggan"]
    cfg["test_benchmarks"] = {"toybench": str(TMP / "raw" / "test" / "toybench"),
                              **{k: str(TMP / "raw" / "test" / k) for k in ("forensynths", "univfd", "aigcdetect")}}
    cfg["forensynths"]["root"] = str(TMP / "raw" / "forensynths")
    cfg["real_pool"] = {"imagenet": str(TMP / "raw" / "genimage" / "sd14" / "train" / "nature")}
    cfg["debias"].update(real_min_side=350, real_max_side=600, workers=2)
    cfg["sim"].update(n_per_family=40, crop=128)
    cfg["features"] = ["rgb", "hh", "wpt", "npr", "fft"] + (["clip"] if use_clip else [])
    cfg["clip"] = dict(arch="ViT-B-32", pretrained=None)  # None: trọng số ngẫu nhiên, chỉ để kiểm tra code (không cần tải)
    cfg["train"].update(test_lists=["genimage_all_val", "test_toybench"], crop=128, epochs=2, batch_size=16,
                        num_workers=0, steps_per_epoch=4, amp=False)
    cfg["train"].update(val_holdout_env="vae_flux", val_max_per_source=20, img_size=128)
    cfg["main"].update(trunk="timm:convnext_atto", pretrained=False, baseline_trunk="rgb:resnet18")
    cfg["tune"].update(epochs=1, steps_per_epoch=2)
    cfg["core_benchmarks"] = ["toybench"]
    cfg["eval"].update(batch_size=16, crop=128, bootstrap=50,
                       robust=dict(jpeg=[50], resize=[0.5], blur=[1], noise=[0.03], social=[True]))
    p = TMP / "config_smoke.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def run(*args):
    cmd = [sys.executable, "-m", *args]
    print("\n>>>", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--vae", action="store_true")
    ap.add_argument("--keep", action="store_true", help="giữ thư mục .smoke sau khi chạy")
    a = ap.parse_args()
    shutil.rmtree(TMP, ignore_errors=True)
    make_data()
    c = ["--config", str(write_config(a.clip))]
    fams = "upsample" + (",vae_sd" if a.vae else "")

    run("src.data", "make-lists", "--source", "genimage", *c)
    run("src.data", "make-lists", "--source", "benchmarks", *c)
    run("src.data", "make-lists", "--source", "realpool", *c)
    run("src.data", "stats", "--list", "genimage_sd14_train", *c)
    run("src.data", "build-debiased", "--list", "genimage_sd14_train", *c)
    for f in fams.split(","):
        run("src.simulate", "--family", f, "--batch", "8", *c)
    if not a.vae:  # họ mô phỏng thứ 2 giả (chỉ để kiểm tra code nhiều môi trường khi không tải được VAE)
        lst = TMP / "lists"
        for fake_fam in ("sim_vae_sd.csv", "sim_vae_flux.csv"):
            (lst / fake_fam).write_text((lst / "sim_upsample.csv").read_text(encoding="utf-8"), encoding="utf-8")
        fams = "upsample,vae_sd"
    if a.clip:
        run("src.features", "cache-clip", "--lists", "all", "--batch", "16", "--workers", "0", *c)
    run("src.data", "cache-crops", "--lists", "genimage_sd14_train", "sim_upsample", *c)            # tối ưu: cache crop

    run("src.evaluate", "bias-audit", "--list", "genimage_sd14_train", *c)                          # E0
    run("src.train", "--exp", "E1_npr_raw", "--features", "npr", *c)                                # E1
    run("src.train", "--exp", "E1_npr_deb", "--features", "npr", "--data", "debiased", *c)          # E3
    run("src.train_lr", "--exp", "E2_lr", "--features", "fft,hh,npr" + (",clip" if a.clip else ""),
        "--n-train", "40", *c)                                                                       # E2
    run("src.train", "--exp", "N1_upsample", "--mode", "a", "--envs", "upsample", *c)               # N1
    run("src.train", "--exp", "N2_vrex", "--mode", "b", "--envs", fams, "--beta", "10", "--lam", "1e-3",
        "--stage", "select", *c)                                                                     # N2 chọn
    run("src.train", "--exp", "N2_final", "--mode", "b", "--envs", fams, "--stage", "final",
        "--keep-from", "N2_vrex", "--seeds", "0", "1", "--set", "train.gate_threshold=0.3", *c)    # N2 gọn
    # so sánh chuẩn: IRM / GroupDRO / chọn ngẫu nhiên / ổn định cổng
    run("src.train", "--exp", "DG_irm_select", "--mode", "b", "--envs", fams, "--penalty", "irm", "--beta", "10",
        "--lam", "1e-3", "--stage", "select", *c)
    run("src.train", "--exp", "DG_dro_plain", "--mode", "b", "--envs", fams, "--penalty", "groupdro",
        "--stage", "final", *c)
    run("src.train", "--exp", "RAND_final", "--mode", "b", "--envs", fams, "--stage", "final", "--keep-from", "N2_vrex",
        "--keep-random", "--set", "train.gate_threshold=0.3", *c)
    run("src.train", "--exp", "STAB_N2_vrex", "--mode", "b", "--envs", fams, "--beta", "10", "--lam", "1e-3",
        "--stage", "select", "--seeds", "1", *c)
    run("src.train", "--exp", "V1_vit_npr", "--trunk", "vit", "--features", "npr", *c)              # V1
    # mô hình mạnh từ khảo sát (trọng số ngẫu nhiên, chỉ kiểm tra code)
    run("src.train", "--exp", "S_rgb_convnext", "--trunk", "rgb:convnext_atto", "--pretrained", "0",
        "--set", "train.img_size=128", *c)
    run("src.train", "--exp", "S_rgb_lp", "--trunk", "rgb:resnet18", "--pretrained", "0",
        "--set", "train.img_size=128", "train.freeze_backbone=true", *c)
    run("src.train", "--exp", "S_gated_resnet", "--trunk", "timm:resnet18", "--pretrained", "0", "--mode", "b",
        "--envs", fams, "--beta", "10", "--lam", "1e-3", "--stage", "select", *c)
    if a.clip:
        run("src.train", "--exp", "S_clip_ft", "--trunk", "clip_ft", "--set", "train.clip_ft_blocks=1", *c)
    run("src.evaluate", "run", "--runs", "N2_final_s0", "--lists", "genimage_all_val", "test_toybench",
        "--robust", "all", *c)                                                                       # E7/E8
    run("src.evaluate", "bias-audit", "--list", "genimage_sd14_val", "--run", "E1_npr_raw", *c)
    # giao thức 2 + bảng so sánh với số đã công bố
    run("src.data", "make-lists", "--source", "forensynths", *c)
    run("src.train", "--exp", "P_final", "--protocol", "progan4", "--mode", "b", "--envs", fams, "--stage", "final",
        "--seeds", "0", "--set", "train.val_lists=[progan4_trainval]", *c)
    run("src.train", "--exp", "M_final", "--mode", "b", "--envs", fams, "--stage", "final", "--seeds", "0", *c)
    run("src.evaluate", "run", "--runs", "P_final_s0", "--lists", "test_forensynths", "test_univfd", "test_aigcdetect", *c)
    run("src.evaluate", "run", "--runs", "M_final_s0", "--lists", "genimage_all_val", *c)
    run("src.compare", "--out", str(TMP / "tables"), "--min-cols", "0.1", *c)
    run("src.evaluate", "tables", "--out", str(TMP / "tables"), *c)
    run("src.evaluate", "profile", "--run", "N2_final_s0", *c)                                      # E11
    run("src.evaluate", "run", "--runs", "E1_npr_raw", "RAND_final", "DG_dro_plain", "--lists", "genimage_all_val", *c)
    run("src.evaluate", "compare", "--run", "N2_final_s0", "--run-b", "E1_npr_raw", "--list", "genimage_all_val", *c)
    # baseline ngoài: xuất danh sách -> (giả lập code tác giả) -> nhập điểm
    run("src.evaluate", "export-lists", "--lists", "genimage_all_val", "--out", str(TMP / "ext_lists"), *c)
    import csv, random as _r
    ext = TMP / "ext_scores" / "FAKEBASE"; ext.mkdir(parents=True, exist_ok=True)
    with open(ext / "genimage_all_val.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "score"])
        for pth in (TMP / "ext_lists" / "genimage_all_val.txt").read_text(encoding="utf-8").splitlines():
            w.writerow([pth, _r.random()])
    run("src.evaluate", "import-dir", "--dir", str(TMP / "ext_scores"), *c)
    run("src.evaluate", "compare", "--run", "N2_final_s0", "--run-b", "EXT_FAKEBASE", "--list", "genimage_all_val", *c)
    run("src.analysis", "gate-stability", "--runs", "N2_vrex", "STAB_N2_vrex_s1", *c)
    run("src.analysis", "invariance-transfer", "--gate-run", "N2_vrex", "--n-per", "20", "--n-target", "10", *c)
    run("src.evaluate", "tables", "--out", str(TMP / "tables"), *c)
    run("src.short_paper", "--out", str(TMP / "short"), "--tables", str(TMP / "tables"), "--figures", str(TMP / "figures"), *c)
    assert (TMP / "short" / "table2_main.csv").exists() and (TMP / "short" / "README.md").exists()
    print("\nSMOKE TEST OK")
    if a.keep:
        print("Kết quả giữ lại ở", TMP)
    else:
        shutil.rmtree(TMP, ignore_errors=True)
        print("Đã xoá thư mục tạm (dùng --keep để giữ lại)")


if __name__ == "__main__":
    main()
