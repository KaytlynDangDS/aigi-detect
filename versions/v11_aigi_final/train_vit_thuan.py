"""Run bổ sung: ViT THUẦN trên ảnh RGB — KHÔNG đặc trưng thủ công (wpt/hh/npr/fft), KHÔNG CLIP, KHÔNG cổng, KHÔNG MIL.

Mô hình: timm vit_small_patch16_224.augreg_in21k (ViT-S/16 pretrained ImageNet-21k), lớp phân loại 1 logit (train.trunk = vit_rgb).
Train : cùng dữ liệu + cấu hình với VIT1_rgb_deb_s0 (debiased, 3 epoch, batch 32, lr 1e-4, EMA, aug), không cache:
        mỗi bước lấy 1 vùng 256x256 NGẪU NHIÊN trên toàn ảnh -> resize 224 (chuẩn ViT) -> logit.
Test  : chấm TOÀN ẢNH — mọi mảnh 256x256 phủ kín ảnh, gộp trung bình logit (eval.mode = tiles), trên 2 bộ test rút gọn
        giống các run _full -> runs/VIT0_vit_thuan_s0/eval_tiles_clean.json
  python train_vit_thuan.py            # train + test
  python train_vit_thuan.py --dry-run  # xem kế hoạch
  python train_vit_thuan.py --eval-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import deepcopy, load_config
from src.evaluate import cmd_run

TEMPLATE = "VIT1_rgb_deb_s0"      # lấy đúng cấu hình train (dữ liệu, epoch, batch, lr...) của run ViT chỉ RGB đã có
NAME = "VIT0_vit_thuan_s0"
TEST_LISTS = ["genimage_all_val_s600", "genimage_all_val_debiased_s600"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", default="vit_rgb", help="vit_rgb = rgb:vit_small_patch16_224.augreg_in21k (xem src/models.py)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cur = load_config(None, [])
    runs_dir = Path(cur["paths"]["runs"])
    f = runs_dir / TEMPLATE / "config.json"
    if not f.exists():
        raise SystemExit(f"Không có {f}")
    c = json.loads(f.read_text(encoding="utf-8"))
    c["paths"], c["eval"] = deepcopy(cur["paths"]), deepcopy(cur["eval"])
    c.setdefault("cache", {})["use"] = False
    t = c["train"]
    t.update(trunk=a.trunk, pretrained=True, img_size=224, freeze_backbone=False, stage="final", keep_from=None,
             full_image_crop=True, test_lists=[])
    t["mil"] = {"enable": False}
    print(f"[{'đánh giá' if a.eval_only else 'train'}] {NAME} | thân {t['trunk']} (pretrained, resize 224) | "
          f"dữ liệu {c.get('data_variant')} | {t['epochs']} epoch, batch {t['batch_size']}, lr {t['lr']} | "
          f"không đặc trưng thủ công / CLIP / cổng / MIL | test toàn ảnh (tiles) trên {TEST_LISTS}")
    if a.dry_run:
        return
    if not a.eval_only:
        from src.train import train_one
        train_one(c, NAME, force=a.force)
    ev = deepcopy(cur); ev["eval"]["mode"] = "tiles"
    if (runs_dir / NAME / "final.pt").exists():
        cmd_run(ev, [NAME], TEST_LISTS, False)  # -> runs/VIT0_vit_thuan_s0/eval_tiles_clean.json
    print("Xong ViT thuần. Bảng tổng hợp: python -m src.evaluate tables --out paper/tables")


if __name__ == "__main__":
    main()
