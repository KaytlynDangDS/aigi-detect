"""Train + đánh giá mô hình GỘP 4 ĐẶC TRƯNG cục bộ: RGB, WPT (16 dải), HH, NPR — bỏ FFT và CLIP.

Chạy trong thư mục code bản cuối (bản đã train các run *_full_s0, có src/train.py và src/evaluate.py),
trên máy có GPU và dữ liệu GenImage (đường dẫn trong config.yaml / config.local.yaml).

Cách làm: lấy ĐÚNG cấu hình đã lưu của Fusion · ERM (runs/VIT3_all_erm_full_s0/config.json), chỉ đổi
danh sách đặc trưng thành [rgb, wpt, hh, npr]. Mọi thứ khác giữ nguyên (ViT-S/4 pretrained, cửa sổ 256 px,
attention-MIL, lr 1e-4, batch 32, 3 epoch, dữ liệu train đã debias SD1.4, chọn checkpoint trên VAL, ERM) -> so
sánh công bằng với từng đặc trưng riêng lẻ và với ViT thuần.
Sau khi train: đánh giá toàn ảnh trên test gốc + test sạch (600 ảnh mỗi bộ sinh mỗi nhãn) -> eval_tiles_clean.json.

  python train_4_dac_trung.py --dry-run          # in cấu hình, không chạy
  python train_4_dac_trung.py                    # train + đánh giá  (GTX 1650: khoảng 2-3 giờ)
  python train_4_dac_trung.py --eval-only        # chỉ đánh giá lại run đã train
  python train_4_dac_trung.py --base-config duong/dan/config.json   # nếu runs/ không có VIT3_all_erm_full_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import deepcopy, load_config

FEATURES = ["rgb", "wpt", "hh", "npr"]
NAME = "VIT3_local4_erm_full_s0"
BASE = "VIT3_all_erm_full_s0"
TEST_LISTS = ["genimage_all_val_s600", "genimage_all_val_debiased_s600"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", help=f"config.json gốc (mặc định runs/{BASE}/config.json)")
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="train lại dù đã có result.json")
    a = ap.parse_args()

    cur = load_config(None, [])
    runs_dir = Path(cur["paths"]["runs"])
    base = Path(a.base_config) if a.base_config else runs_dir / BASE / "config.json"
    if not base.exists():
        raise SystemExit(f"Không thấy {base}. Chỉ đường dẫn bằng --base-config (có thể lấy từ "
                         f"AIGI_Demo_Final/models/{BASE}/config.json).")
    c = json.loads(base.read_text(encoding="utf-8"))
    c["paths"], c["eval"] = deepcopy(cur["paths"]), deepcopy(cur["eval"])
    c["features"] = list(FEATURES)
    t = c["train"]
    t["test_lists"] = []          # đánh giá riêng ở dưới, đúng như các run *_full
    t.pop("keep_from", None)      # không chọn nhóm: dùng đủ 19 nhóm của 4 đặc trưng

    print(f"Run mới : {a.name}")
    print(f"Cấu hình gốc: {base}")
    print(f"Đặc trưng: {c['features']}  (rgb 1 nhóm + wpt 16 nhóm + hh 1 nhóm + npr 1 nhóm = 19 nhóm)")
    print(f"Dữ liệu : {c.get('data_variant')} | trunk {t.get('trunk')} | lr {t.get('lr')} | batch {t.get('batch_size')} | "
          f"epoch {t.get('epochs')} | mil {t.get('mil')} | full_image_crop {t.get('full_image_crop')}")
    if a.dry_run:
        return

    if not a.eval_only:
        from src.train import train_one
        train_one(c, a.name, force=a.force)

    from src.evaluate import cmd_run
    ev = deepcopy(cur)
    ev["eval"]["mode"] = "tiles"
    if not (runs_dir / a.name / "final.pt").exists():
        raise SystemExit(f"Chưa có {runs_dir / a.name / 'final.pt'} — train chưa xong.")
    cmd_run(ev, [a.name], TEST_LISTS, False)
    print(f"\nXong. Kết quả: {runs_dir / a.name}/eval_tiles_clean.json và result.json")
    print("Gửi cả thư mục run này (trừ preds_*.npz nếu nặng) để cập nhật slide và demo.")


if __name__ == "__main__":
    main()
