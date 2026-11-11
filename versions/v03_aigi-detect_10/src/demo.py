"""Demo: đưa ảnh vào -> mô hình đã train nói THẬT hay AI, kèm xác suất và mức mở cổng từng nhóm đặc trưng.

  python -m src.demo --images anh1.jpg thu_muc_anh/            # tự chọn run tốt nhất đang có
  python -m src.demo --run VIT3_all_vrex_final --images ...     # chỉ định run
  python -m src.demo --images ... --html demo.html              # thêm trang HTML có ảnh + thanh xác suất để trình chiếu
  python -m src.demo --list-runs                                # xem các run có checkpoint

Không cần dữ liệu GenImage, không cần cache: CLIP (nếu run dùng) được tính trực tiếp. Chạy được trên CPU (chậm hơn).
Ngưỡng quyết định: ngưỡng chọn trên VAL lúc train (nếu run có), không thì 0,5.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

import numpy as np
from PIL import Image

from .config import load_config
from .evaluate import load_run, predict
from .utils import get_logger

log = get_logger("demo")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# thứ tự ưu tiên khi không chỉ định --run: ViT gộp + phạt -> ConvNeXt gộp + phạt -> ViT gộp (core) -> bất kỳ
PREFER = ["VIT3_all_vrex_final", "VIT3_all_erm_env", "VIT3_all_erm", "M_final", "N4_b_final", "V_final", "V_final_s0"]

GROUP_VI = {"rgb": "RGB", "hh": "HH (chi tiết chéo)", "hh1": "HH (chi tiết chéo)", "npr": "NPR (láng giềng)", "clip": "CLIP"}


def collect_images(items):
    out = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            out.append(p)
        else:
            log.warning(f"Bỏ qua (không phải ảnh): {p}")
    return out


def pick_run(cfg, run):
    runs_dir = Path(cfg["paths"]["runs"])
    have = sorted(p.name for p in runs_dir.iterdir() if (p / "final.pt").exists()) if runs_dir.exists() else []
    if run:
        if run not in have:
            raise SystemExit(f"Không thấy {runs_dir / run / 'final.pt'}. Run đang có: {have}")
        return run, have
    for r in PREFER:  # chấp nhận cả tên có hậu tố seed (M_final_s0)
        for h in have:
            if h == r or (h.startswith(r + "_s") and h[len(r) + 2:].isdigit()):
                return h, have
    if have:
        return have[0], have
    raise SystemExit(f"Chưa có run nào trong {runs_dir} (cần final.pt). Train trước hoặc chỉ đường dẫn runs bằng --set paths.runs=...")


def group_label(name):
    if name in GROUP_VI:
        return GROUP_VI[name]
    if name.startswith("fft_b"):
        return f"Fourier vành {name[5:]}"
    return f"wavelet {name}"


def thumb_b64(path, size=224):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def write_html(out, run, thr, rows, gates):
    css = ("body{font-family:Segoe UI,Arial;margin:24px;background:#fafafa;color:#222}"
           ".g{display:flex;flex-wrap:wrap;gap:16px}.c{width:240px;background:#fff;border-radius:10px;padding:10px;"
           "box-shadow:0 1px 4px #0002}.c img{width:100%;height:180px;object-fit:cover;border-radius:6px}"
           ".bar{height:10px;background:#ddd;border-radius:5px;margin:6px 0}.bar i{display:block;height:100%;border-radius:5px}"
           ".ai{color:#c0392b;font-weight:700}.real{color:#27ae60;font-weight:700}.n{font-size:12px;color:#666;word-break:break-all}"
           "table{border-collapse:collapse;margin-top:18px}td,th{border:1px solid #ddd;padding:4px 10px;font-size:14px}")
    h = [f"<!doctype html><meta charset='utf-8'><title>Demo {html.escape(run)}</title><style>{css}</style>",
         f"<h2>Phát hiện ảnh AI — run <code>{html.escape(run)}</code> (ngưỡng {thr:.2f})</h2><div class='g'>"]
    for r in rows:
        p = r["prob"]; ai = p >= thr
        col = "#c0392b" if ai else "#27ae60"
        h.append(f"<div class='c'><img src='data:image/jpeg;base64,{r['b64']}'>"
                 f"<div class='{'ai' if ai else 'real'}'>{'ẢNH AI' if ai else 'ẢNH THẬT'} — {p*100:.1f}%</div>"
                 f"<div class='bar'><i style='width:{p*100:.0f}%;background:{col}'></i></div>"
                 f"<div class='n'>{html.escape(r['name'])}</div></div>")
    h.append("</div>")
    if gates:
        h.append("<h3>Mức mở cổng từng nhóm đặc trưng (học được khi train)</h3><table><tr><th>Nhóm</th><th>Cổng</th></tr>")
        for k, v in sorted(gates.items(), key=lambda kv: -kv[1]):
            h.append(f"<tr><td>{html.escape(group_label(k))}</td><td>{v:.2f}</td></tr>")
        h.append("</table>")
    Path(out).write_text("\n".join(h), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=[], help="file ảnh hoặc thư mục (đệ quy)")
    ap.add_argument("--run", help="tên run trong paths.runs (mặc định: tự chọn)")
    ap.add_argument("--html", help="ghi trang HTML kết quả để trình chiếu")
    ap.add_argument("--csv", help="ghi bảng kết quả CSV")
    ap.add_argument("--list-runs", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    run, have = pick_run(cfg, a.run)
    if a.list_runs:
        print("\n".join(have)); return
    paths = collect_images(a.images)
    if not paths:
        raise SystemExit("Chưa có ảnh: --images anh.jpg thu_muc/")
    model, rcfg = load_run(cfg, run)
    rcfg["paths"], rcfg["eval"] = cfg["paths"], dict(cfg["eval"], batch_size=min(cfg["eval"]["batch_size"], 8))
    rcfg["train"]["num_workers"] = 0
    thr = rcfg.get("_val_threshold") or 0.5
    log.info(f"Run {run} | thân {rcfg['train']['trunk']} | nhóm {[g.name for g in getattr(model, 'spec', [])]} | ngưỡng {thr:.3f}")
    rows = [dict(path=str(p), label=0, source="demo", env=0) for p in paths]
    probs = predict(model, rcfg, rows, clip_lists=[])
    gates = model.gate_dict() if hasattr(model, "gate_dict") else {}
    if not gates:  # run final (cổng cố định) -> lấy mức mở cổng từ run select mà nó kế thừa (keep_from)
        kf = rcfg["train"].get("keep_from")
        rj = Path(cfg["paths"]["runs"]) / str(kf) / "result.json" if kf else None
        if rj is not None and rj.exists():
            import json
            gates = {k: v for k, v in json.loads(rj.read_text(encoding="utf-8")).get("gates", {}).items()
                     if any(g.name == k for g in getattr(model, "spec", []))}
    out = []
    print(f"\n{'Ảnh':60s} {'P(AI)':>7s}  Kết luận")
    for p, pr in zip(paths, probs):
        pr = float(pr)
        print(f"{str(p)[-60:]:60s} {pr*100:6.1f}%  {'ẢNH AI' if pr >= thr else 'ảnh thật'}")
        out.append(dict(name=str(p), prob=pr, verdict="ai" if pr >= thr else "real"))
    if a.csv:
        import pandas as pd
        pd.DataFrame(out).to_csv(a.csv, index=False); log.info(f"Đã ghi {a.csv}")
    if a.html:
        for r, p in zip(out, paths):
            r["b64"] = thumb_b64(p)
        write_html(a.html, run, thr, out, gates); log.info(f"Đã ghi {a.html} — mở bằng trình duyệt")
    if gates:
        top = sorted(gates.items(), key=lambda kv: -kv[1])[:5]
        print("\nCổng mở nhất:", ", ".join(f"{group_label(k)} {v:.2f}" for k, v in top))


if __name__ == "__main__":
    main()
