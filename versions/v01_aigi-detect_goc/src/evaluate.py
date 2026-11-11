"""Đánh giá (mục 9): AUROC/AP/Acc theo từng bộ sinh, độ bền, kiểm tra thiên lệch, xuất bảng, đo hiệu năng.

Lệnh:
  python -m src.evaluate run --runs N2_final_s0 N2_final_s1 --lists genimage_all_val test_chameleon --robust all
  python -m src.evaluate run --runs "E1_*" --lists genimage_all_val genimage_all_val_debiased
  python -m src.evaluate bias-audit --list genimage_sd14_val [--run E1_npr_raw]      # E0
  python -m src.evaluate tables --out paper/tables
  python -m src.evaluate profile --run N2_final_s0                                   # E11
  python -m src.evaluate compare --run N4_b_final_s0 --run-b E1_npr_raw_s0 --list genimage_all_val   # DeLong
  # Baseline chạy bằng code gốc của tác giả (AIDE, C2P-CLIP, DRCT, B-Free...): xuất danh sách ảnh -> chạy code tác giả
  # -> file CSV (path,score) -> nhập vào để tính CÙNG độ đo trên CÙNG ảnh:
  python -m src.evaluate export-lists --lists genimage_all_val test_chameleon --out ext_lists
  python -m src.evaluate import-scores --name AIDE --csv aide_chameleon.csv --list test_chameleon
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import re
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from .skfallback import (LogisticRegression, average_precision_score, roc_auc_score, roc_curve,
                         cross_val_predict)
from torch.utils.data import DataLoader

from .config import lists_dir, load_config
from .data import ImageListDataset
from .features import Group
from .table_utils import write_csv, write_latex
from .utils import fp16_is_fast, get_device, get_logger, load_json, read_list, save_json

log = get_logger("evaluate")


# ---------------------------------------------------------------- độ đo
def metrics(y: np.ndarray, p: np.ndarray, n_boot: int = 0, val_thr: float | None = None) -> dict:
    """thr: ngưỡng chọn trên VAL của run (nếu có) -> acc_vt = Acc tại ngưỡng đó (hợp lệ, không nhìn test)."""
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        out = dict(n=len(y), acc05=float(((p >= 0.5) == y).mean()))
        if val_thr is not None:
            out["acc_vt"] = float(((p >= val_thr) == y).mean())
        return out
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    t_best = thr[j]
    out = dict(n=int(len(y)), auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
               acc05=float(((p >= 0.5) == y).mean()), acc_best=float(((p >= t_best) == y).mean()),
               real_acc05=float((p[y == 0] < 0.5).mean()), fake_acc05=float((p[y == 1] >= 0.5).mean()))
    if val_thr is not None:
        out["acc_vt"] = float(((p >= val_thr) == y).mean()); out["thr_val"] = float(val_thr)
    if n_boot:
        rng, s = np.random.default_rng(0), []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                s.append(roc_auc_score(y[i], p[i]))
        out["auroc_ci95"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    return out


def overlap_group(src: str, overlap: dict | None):
    """'seen' nếu bộ sinh dùng autoencoder có trong ngân hàng mô phỏng, 'unseen' nếu không, None nếu chưa xếp."""
    if not overlap:
        return None
    norm = lambda z: re.sub(r"[^a-z0-9]", "", str(z).lower())
    key = norm(src.split("/")[-1])
    for exact in (True, False):
        for grp in ("seen", "unseen"):
            for tok in overlap.get(grp, []):
                t = norm(tok)
                if (key == t) if exact else (t and key.startswith(t)):
                    return grp
    return None


def per_source(rows, probs, n_boot=0, overlap: dict | None = None, thr: float | None = None) -> dict:
    """Mỗi tập con (source): ảnh giả của nó + ảnh thật của nó (nếu không có thì dùng mọi ảnh thật của danh sách).
    Thêm mean_seen / mean_unseen: trung bình trên bộ sinh đã / chưa có trong ngân hàng mô phỏng."""
    y = np.array([r["label"] for r in rows]); src = np.array([r["source"] for r in rows])
    res = {}
    all_real = y == 0
    for s in sorted(set(src)):
        m = src == s
        if not (y[m] == 1).any():
            continue
        if not (y[m] == 0).any():
            m = m | all_real
        res[s] = metrics(y[m], probs[m], n_boot, thr)
    keys = ["auroc", "ap", "acc05", "acc_best"] + (["acc_vt"] if thr is not None else [])
    vals = [v for v in res.values() if "auroc" in v]
    if vals:
        res["mean"] = {k: float(np.mean([v[k] for v in vals])) for k in keys}
    if overlap:
        grp = {s: overlap_group(s, overlap) for s in res if s != "mean"}
        res["overlap"] = grp
        for g in ("seen", "unseen"):
            gv = [res[s] for s, gg in grp.items() if gg == g and "auroc" in res[s]]
            if gv:
                res[f"mean_{g}"] = {k: float(np.mean([v[k] for v in gv])) for k in keys} | {"n_sources": len(gv)}
    res["all"] = metrics(y, probs, n_boot, thr)
    return res


# ---------------------------------------------------------------- biến đổi kiểm tra độ bền
def _jpeg(img, q):
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(q))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class Perturb:
    """Biến đổi PIL dùng khi test (lớp thay cho lambda để chạy được với DataLoader nhiều worker trên Windows/macOS)."""

    def __init__(self, kind: str, level):
        if kind not in ("jpeg", "resize", "blur", "noise", "social", "fakejpeg"):
            raise ValueError(kind)
        self.kind, self.level = kind, level

    def __call__(self, img, r):
        k, lv = self.kind, self.level
        if k == "jpeg":
            return _jpeg(img, lv)
        if k == "resize":
            return img.resize((max(1, int(img.width * lv)), max(1, int(img.height * lv))), Image.BICUBIC)
        if k == "blur":
            return img.filter(ImageFilter.GaussianBlur(lv))
        if k == "noise":
            a = np.asarray(img).astype(np.float32) / 255 + np.random.default_rng(0).normal(0, lv, (img.height, img.width, 3))
            return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))
        if k == "social":
            s = 1080 / max(img.size)
            if s < 1:
                img = img.resize((int(img.width * s), int(img.height * s)), Image.BICUBIC)
            return _jpeg(img, 75)
        # fakejpeg (E0): chỉ nén ảnh giả về JPEG -> mô hình dựa vào định dạng sẽ sụt mạnh
        return _jpeg(img, lv) if r["label"] == 1 else img


def make_perturb(kind: str, level):
    return Perturb(kind, level)


def perturb_list(cfg) -> list[tuple[str, object]]:
    out = []
    for kind, levels in cfg["eval"]["robust"].items():
        for lv in levels:
            out.append((f"{kind}{lv}" if kind != "social" else "social", (kind, lv)))
    return out


# ---------------------------------------------------------------- suy luận
from contextlib import nullcontext as _nullctx


@torch.no_grad()
def predict(model, cfg, rows, clip_lists=(), pre_transform=None, clip_cache_tag=None):
    from .train import ClipProvider
    from .features import ClipPerturbCache, ClipStore, ClipBaseFromFinetune
    from .models import ClipFinetune
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else get_device()
    if device.type == "cuda":
        torch.cuda.empty_cache()  # trả khối đã tràn sang RAM (WDDM) để cấp lại vào VRAM cho danh sách/biến thể mới
    ds = ImageListDataset(rows, crop=cfg["eval"]["crop"], train=False, pre_transform=pre_transform)
    # Tập nhỏ (VAL mỗi epoch): đọc trong tiến trình chính; spawn 8 worker trên Windows mất ~30 s, lâu hơn tự đọc.
    nw = cfg["train"]["num_workers"] if len(rows) > int(cfg.get("eval", {}).get("workers_min_rows", 4000)) else 0
    bs = int(cfg["eval"]["batch_size"])
    if device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 6 * 2 ** 30:
        bs = min(bs, 32)  # GPU 4 GB: ViT-L fp32 lô 64 tràn VRAM sang RAM (chậm 5-10 lần); lô 32 cho kết quả y hệt
    dl = DataLoader(ds, batch_size=bs, num_workers=nw, pin_memory=device.type == "cuda")
    # Suy luận fp16 autocast trên GPU (như lúc train; eval.amp=false để tắt). Mô hình có tham số fp16 bắt buộc bật.
    use_amp = device.type == "cuda" and ((bool(cfg.get("eval", {}).get("amp", True)) and fp16_is_fast())
                                         or any(p.dtype == torch.float16 for p in model.parameters()))
    # khi ảnh bị biến đổi, embedding CLIP trong cache không còn đúng -> tính lại trực tiếp
    needs_clip = getattr(model, "needs_clip", False)
    # ảnh biến đổi (độ bền): biến đổi xác định -> embedding CLIP tính một lần, các run cổng khác dùng lại
    pcache = ClipPerturbCache(cfg, clip_cache_tag) if (needs_clip and pre_transform is not None and clip_cache_tag) else None
    clip = ClipProvider(cfg, list(clip_lists) if pre_transform is None else [], device, needs_clip, pcache=pcache)
    model.eval()
    # CLIP linear probe (thân đóng băng y hệt CLIP gốc): embedding = cache CLIP ảnh sạch -> chỉ chạy đầu tuyến tính
    lp_store = None
    if isinstance(model, ClipFinetune) and model.n_blocks == 0 and pre_transform is None and clip_lists:
        lp_store = ClipStore(cfg, list(clip_lists))
        if lp_store.emb is None:
            lp_store = None
        else:
            log.info(f"[clip_lp] dùng cache CLIP ảnh sạch cho {list(clip_lists)} (thân đóng băng, chỉ chạy đầu tuyến tính)")
    # CLIP fine-tune n khối cuối trên ảnh biến đổi: tiện thể ghi embedding CLIP GỐC vào cache cho các run cổng
    piggy = None
    if isinstance(model, ClipFinetune) and model.n_blocks > 0 and pre_transform is not None and clip_cache_tag and not use_amp:
        try:
            pcache = ClipPerturbCache(cfg, clip_cache_tag)
            piggy = ClipBaseFromFinetune(model, cfg["clip"]["arch"], cfg["clip"]["pretrained"], device)
            log.info(f"[{clip_cache_tag}] S_clip_ft: ghi thêm cache CLIP gốc của ảnh biến đổi cho các run cổng")
        except Exception as e:
            log.warning(f"Không ghi cache CLIP từ ClipFinetune: {e}")
            piggy, pcache = None, None
    out = []
    small_gpu = device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 6 * 2 ** 30
    for bi, (x, y, env, idx) in enumerate(dl):
        if small_gpu and bi % 100 == 99:
            torch.cuda.empty_cache()  # GPU 4 GB: khối bị đẩy sang RAM (app khác chiếm VRAM) được cấp lại vào VRAM
        x = x.to(device, non_blocking=True)
        paths_b = [rows[i]["path"] for i in idx.tolist()]
        emb = clip(x, paths_b)
        if lp_store is not None:
            emb_c, mask = lp_store.lookup(paths_b)
            if emb_c is not None and bool(mask.all()):
                with torch.no_grad():
                    out.append(torch.sigmoid(model.head_from_emb(emb_c.to(device)).float()).cpu().numpy())
                continue
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp) if use_amp else _nullctx():
            logit = model(x, emb)
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
        if piggy is not None:
            _, mask = pcache.lookup(paths_b)
            if not bool(mask.all()):
                e = piggy(x).half().cpu().numpy()
                pcache.add([p for p, m in zip(paths_b, mask.tolist()) if not m], e[~mask.numpy()])
            else:
                piggy.captured = None
    if pcache is not None:
        pcache.save()
    return np.concatenate(out)


def sample_rows(rows, n_per, seed=0):
    """Lấy tối đa n_per ảnh cho mỗi (nguồn, nhãn), cố định seed -> mọi run dùng đúng cùng tập con."""
    if not n_per:
        return rows
    rng = np.random.default_rng(seed)
    out, groups = [], {}
    for i, r in enumerate(rows):
        groups.setdefault((r["source"], r["label"]), []).append(i)
    for k in sorted(groups):
        idx = groups[k]
        out += idx if len(idx) <= n_per else sorted(rng.choice(idx, n_per, replace=False).tolist())
    return [rows[i] for i in sorted(out)]


def _saved_preds(d) -> dict:
    """Gom dự đoán SẠCH đã lưu của một run (preds_clean_*.npz) theo đường dẫn ảnh."""
    m = {}
    if d is not None:
        for f in sorted(Path(d).glob("preds_clean_*.npz")):
            z = np.load(f, allow_pickle=False)
            m.update(zip(z["path"].tolist(), z["prob"].tolist()))
    return m


def evaluate_lists(model, cfg, list_names, clip_lists=None, log=log, pre_transform=None, n_boot=0,
                   max_per_source=None, save_dir=None, tag="clean", thr=None, reuse_dir=None):
    """reuse_dir: thư mục run có preds_clean_*.npz -> ảnh gốc đã có dự đoán (cùng mô hình, không biến đổi) thì dùng lại
    thay vì chạy lại mô hình (hard4 nằm trong all_val, ảnh thật của bản khử thiên lệch, clean_sub nằm trong clean)."""
    res = {}
    for name in list_names:
        p = lists_dir(cfg) / f"{name}.csv"
        if not p.exists():
            log.warning(f"Thiếu {p.name}, bỏ qua")
            continue
        rows = sample_rows(read_list(p), max_per_source)
        known = _saved_preds(reuse_dir) if (reuse_dir is not None and pre_transform is None) else {}
        todo = [i for i, r in enumerate(rows) if r["path"] not in known]
        probs = np.array([known.get(r["path"], 0.0) for r in rows], dtype=np.float32)
        if todo:
            sub = [rows[i] for i in todo]
            probs[todo] = predict(model, cfg, sub, clip_lists=[name] if clip_lists is not None else [], pre_transform=pre_transform,
                                  clip_cache_tag=f"{name}_{tag}" if pre_transform is not None else None)
        if len(todo) < len(rows):
            log.info(f"[{name}] dùng lại {len(rows) - len(todo)}/{len(rows)} dự đoán đã lưu, chạy mô hình cho {len(todo)} ảnh")
        if save_dir is not None:  # lưu dự đoán: dùng lại cho DeLong / phân tích, không phải chạy lại mô hình
            np.savez_compressed(Path(save_dir) / f"preds_{tag}_{name}.npz", path=np.array([r["path"] for r in rows]),
                                prob=probs, label=np.array([r["label"] for r in rows]),
                                source=np.array([r["source"] for r in rows]))
        res[name] = per_source(rows, probs, n_boot, cfg.get("eval", {}).get("sim_overlap"), thr)
        m = res[name].get("mean", res[name]["all"])
        log.info(f"[{name}] AUROC TB {m.get('auroc', float('nan')):.4f} | AP {m.get('ap', float('nan')):.4f} | "
                 f"Acc@0.5 {m.get('acc05', float('nan')):.4f}")
    return res


def load_run(cfg, run: str):
    from .models import build_model
    s = torch.load(Path(cfg["paths"]["runs"]) / run / "final.pt", map_location="cpu", weights_only=False)
    rcfg = s["cfg"]
    spec = [Group(**g) for g in s["spec"]]
    model = build_model(rcfg["train"], spec, s["use_gates"], rcfg.get("clip"))
    model.load_state_dict(s["model"], strict=not s.get("partial", False))
    rcfg["_val_threshold"] = s.get("val_threshold")  # ngưỡng chọn trên VAL lúc train (nếu có)
    return model.to(get_device()).eval(), rcfg


def _match_runs(cfg, patterns):
    runs = sorted(p.name for p in Path(cfg["paths"]["runs"]).iterdir() if (p / "final.pt").exists())
    return [r for r in runs if any(fnmatch.fnmatch(r, pat) for pat in patterns)]


def cmd_run(cfg, patterns, lists, robust):
    runs = _match_runs(cfg, patterns)
    if robust:  # S_clip_ft chạy trước để vừa đánh giá vừa ghi cache CLIP ảnh biến đổi cho các run cổng (thứ tự không đổi kết quả)
        runs.sort(key=lambda r: not r.startswith("S_clip_ft"))
    for run in runs:
        model, rcfg = load_run(cfg, run)
        rcfg["paths"], rcfg["eval"] = cfg["paths"], cfg["eval"]
        rd = Path(cfg["paths"]["runs"]) / run
        # clean: toàn bộ ảnh. Độ bền: lấy mẫu cố định max_per_source_robust ảnh/nguồn/nhãn, và chạy thêm
        # "clean_sub" trên ĐÚNG tập con đó để so độ sụt giảm công bằng (cùng ảnh, chỉ khác biến đổi).
        n_sub = cfg["eval"].get("max_per_source_robust")
        variants = [("clean", None, None)]
        if robust:
            variants += [("clean_sub", None, n_sub)] + [(tag, pt, n_sub) for tag, pt in perturb_list(cfg)]
        for tag, pt, nmax in variants:
            out = rd / f"eval_{tag}.json"
            done = load_json(out) if out.exists() else {}
            todo = [l for l in lists if l not in done]
            if not todo:
                continue
            log.info(f"[{run}] {tag}: {todo}")
            fn = make_perturb(*pt) if pt else None
            done.update(evaluate_lists(model, rcfg, todo, clip_lists=[], pre_transform=fn,
                                       n_boot=cfg["eval"]["bootstrap"], max_per_source=nmax,
                                       save_dir=rd if tag == "clean" else None, tag=tag,
                                       thr=rcfg.get("_val_threshold"), reuse_dir=rd if fn is None else None))
            save_json(done, out)


# ---------------------------------------------------------------- E0: kiểm tra thiên lệch
def cmd_bias_audit(cfg, list_name, run=None):
    rows = read_list(lists_dir(cfg) / f"{list_name}.csv")
    X, y = [], []
    for r in rows:
        try:
            im = Image.open(r["path"])
            w, h = im.size
            X.append([w, h, w * h, int(im.format == "JPEG"), Path(r["path"]).stat().st_size / (w * h)])
            y.append(r["label"])
        except Exception:
            pass
    X, y = np.array(X, float), np.array(y)
    names = ["width", "height", "pixels", "is_jpeg", "bytes_per_pixel"]
    res = {}
    for cols, tag in [([0, 1, 2], "chỉ kích thước"), ([3], "chỉ định dạng"), ([0, 1, 2, 3, 4], "kích thước + định dạng + dung lượng")]:
        Xs = (X[:, cols] - X[:, cols].mean(0)) / (X[:, cols].std(0) + 1e-8)
        p = cross_val_predict(LogisticRegression(max_iter=1000), Xs, y, cv=5, method="predict_proba")[:, 1]
        res[tag] = metrics(y, p)
        log.info(f"Phân loại chỉ bằng {tag} ({[names[c] for c in cols]}): AUROC {res[tag].get('auroc', float('nan')):.4f}")
    if run:
        model, rcfg = load_run(cfg, run)
        rcfg["paths"], rcfg["eval"] = cfg["paths"], cfg["eval"]
        clean = evaluate_lists(model, rcfg, [list_name], clip_lists=[])[list_name]
        fj = evaluate_lists(model, rcfg, [list_name], clip_lists=[], pre_transform=make_perturb("fakejpeg", 96))[list_name]
        res["model_clean"], res["model_fake_jpeg96"] = clean, fj
        a, b = clean.get("mean", clean["all"]), fj.get("mean", fj["all"])
        log.info(f"[{run}] AUROC sạch {a.get('auroc'):.4f} -> khi nén ảnh giả JPEG q96: {b.get('auroc'):.4f} "
                 f"(sụt {a.get('auroc') - b.get('auroc'):+.4f})")
    out = Path(cfg["paths"]["runs"]) / f"bias_audit_{list_name}{'_' + run if run else ''}.json"
    save_json(res, out)
    log.info(f"Lưu {out}")


# ---------------------------------------------------------------- xuất bảng
def cmd_tables(cfg, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for rd in sorted(Path(cfg["paths"]["runs"]).iterdir()):
        files = [("train", rd / "result.json")] + [(f.stem[5:], f) for f in rd.glob("eval_*.json")]
        for tag, f in files:
            if not f.exists():
                continue
            d = load_json(f)
            d = d.get("test", d) if tag == "train" else d
            for lst, per in d.items():
                if not isinstance(per, dict):
                    continue
                for src, m in per.items():
                    if isinstance(m, dict) and "auroc" in m:
                        recs.append(dict(exp=rd.name, variant="clean" if tag == "train" else tag, list=lst, source=src,
                                         **{k: m[k] for k in ("auroc", "ap", "acc05", "acc_best", "acc_vt") if k in m}))
    if not recs:
        log.warning("Chưa có kết quả nào"); return
    unique = {}
    for row in recs:
        unique[(row["exp"], row["variant"], row["list"], row["source"])] = row
    records = list(unique.values())
    write_csv(out_dir / "all_results.csv", records)
    clean = [dict(row, exp_base=re.sub(r"_s\d+$", "", row["exp"]))
             for row in records if row["variant"] == "clean"]
    for lst in sorted({row["list"] for row in clean}):
        part = [row for row in clean if row["list"] == lst]
        experiments = sorted({row["exp_base"] for row in part})
        sources = sorted({row["source"] for row in part})
        columns = ["exp_base", *sources, "mean_std"]
        pivot = []
        for exp in experiments:
            row = {"exp_base": exp}
            for source in sources:
                values = [float(item["auroc"]) for item in part
                          if item["exp_base"] == exp and item["source"] == source]
                row[source] = sum(values) / len(values) if values else None
            values = [float(item["auroc"]) for item in part
                      if item["exp_base"] == exp and item["source"] == "mean"]
            row["mean_std"] = statistics.stdev(values) if len(values) > 1 else None
            pivot.append(row)
        write_csv(out_dir / f"auroc_{lst}.csv", pivot, columns)
        tex_rows = [[row["exp_base"], *[
            "-" if row[source] is None else f"{row[source] * 100:.1f}"
            for source in sources
        ], "-" if row["mean_std"] is None else f"{row['mean_std'] * 100:.1f}"] for row in pivot]
        write_latex(out_dir / f"auroc_{lst}.tex", columns, tex_rows)
    gen = [row for row in clean if row["source"] in ("mean", "mean_seen", "mean_unseen")]
    if gen:
        grouped = {}
        for row in gen:
            key = (row["exp_base"], row["list"], row["source"])
            grouped.setdefault(key, []).append(float(row["auroc"]))
        summary = []
        for (exp, lst, source), values in sorted(grouped.items()):
            summary.append({"exp_base": exp, "list": lst, "source": source,
                            "mean": sum(values) / len(values),
                            "std": statistics.stdev(values) if len(values) > 1 else None,
                            "count": len(values)})
        write_csv(out_dir / "generalization_seen_unseen.csv", summary)
        experiments = sorted({row["exp_base"] for row in gen})
        cols = sorted({(row["list"], row["source"]) for row in gen})
        column_names = ["exp_base", *[f"{lst}|{source}" for lst, source in cols]]
        pivot = []
        for exp in experiments:
            row = {"exp_base": exp}
            for lst, source in cols:
                values = [float(item["auroc"]) for item in gen
                          if item["exp_base"] == exp and item["list"] == lst and item["source"] == source]
                row[f"{lst}|{source}"] = sum(values) / len(values) * 100 if values else None
            pivot.append(row)
        tex_rows = [[row["exp_base"], *[
            "-" if row[column] is None else f"{row[column]:.1f}" for column in column_names[1:]
        ]] for row in pivot]
        write_latex(out_dir / "generalization_seen_unseen.tex", column_names, tex_rows)
    # Bảng hiệu năng (độ chính xác đặt cạnh chi phí)
    prof = []
    for rd in sorted(Path(cfg["paths"]["runs"]).iterdir()):
        if (rd / "profile.json").exists():
            prof.append(dict(exp=rd.name, **load_json(rd / "profile.json")))
    if prof:
        write_csv(out_dir / "efficiency.csv", prof)
    robust = [row for row in records if row["source"] == "mean"]
    if robust:
        variants = sorted({row["variant"] for row in robust})
        keys = sorted({(re.sub(r"_s\d+$", "", row["exp"]), row["list"]) for row in robust})
        pivot = []
        for exp, lst in keys:
            row = {"exp_base": exp, "list": lst}
            for variant in variants:
                values = [float(item["auroc"]) for item in robust
                          if re.sub(r"_s\d+$", "", item["exp"]) == exp
                          and item["list"] == lst and item["variant"] == variant]
                row[variant] = sum(values) / len(values) if values else None
            pivot.append(row)
        write_csv(out_dir / "robustness_auroc.csv", pivot, ["exp_base", "list", *variants])
    log.info(f"Xuất bảng vào {out_dir}")


# ---------------------------------------------------------------- kiểm định DeLong (so 2 run trên cùng danh sách)
def _delong_cov(y, preds):
    """DeLong nhanh (Sun & Xu 2014) dùng hạng: O(N log N) bộ nhớ O(N) — chạy được với hàng trăm nghìn ảnh."""
    from .skfallback import rankdata
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.stack([rankdata(p) for p in pos]); ty = np.stack([rankdata(q) for q in neg])
    tz = np.stack([rankdata(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    auc = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    return auc, np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n


def _run_preds(cfg, run, list_name, rows):
    """Lấy dự đoán đã lưu (preds_clean_<list>.npz) nếu có; không thì chạy mô hình. Căn theo đường dẫn ảnh."""
    f = Path(cfg["paths"]["runs"]) / run / f"preds_clean_{list_name}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=False)
        m = dict(zip(d["path"].tolist(), d["prob"].tolist()))
        if all(r["path"] in m for r in rows):
            return np.array([m[r["path"]] for r in rows])
    if not (Path(cfg["paths"]["runs"]) / run / "final.pt").exists():
        raise SystemExit(f"{run}: không có final.pt và chưa có preds_clean_{list_name}.npz đủ ảnh")
    model, rcfg = load_run(cfg, run)
    rcfg["paths"], rcfg["eval"] = cfg["paths"], cfg["eval"]
    return predict(model, rcfg, rows, clip_lists=[list_name])


def cmd_compare(cfg, run_a, run_b, list_name):
    """DeLong: AUROC của run A và B trên cùng danh sách có khác nhau có ý nghĩa thống kê không."""
    from .skfallback import norm_cdf
    rows = read_list(lists_dir(cfg) / f"{list_name}.csv")
    probs = [_run_preds(cfg, r, list_name, rows) for r in (run_a, run_b)]
    y = np.array([r["label"] for r in rows])
    auc, cov = _delong_cov(y, np.stack(probs))
    z = (auc[0] - auc[1]) / np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    p = 2 * (1 - norm_cdf(abs(z)))
    res = dict(list=list_name, run_a=run_a, run_b=run_b, auroc_a=float(auc[0]), auroc_b=float(auc[1]), z=float(z), p_value=float(p))
    save_json(res, Path(cfg["paths"]["runs"]) / f"delong_{run_a}_vs_{run_b}_{list_name}.json")
    log.info(f"{run_a} AUROC {auc[0]:.4f} vs {run_b} {auc[1]:.4f} | z={z:.2f} p={p:.4g} "
             f"({'khác biệt có ý nghĩa' if p < 0.05 else 'chưa đủ ý nghĩa'} ở mức 0,05)")


# ---------------------------------------------------------------- baseline ngoài (code gốc của tác giả)
def cmd_export_lists(cfg, lists, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for n in lists:
        p = lists_dir(cfg) / f"{n}.csv"
        if p.exists():
            rows = read_list(p)
            (out_dir / f"{n}.txt").write_text("\n".join(r["path"] for r in rows), encoding="utf-8")
            log.info(f"{n}: {len(rows)} đường dẫn -> {out_dir / (n + '.txt')}")
    log.info("Chạy code gốc của baseline trên các danh sách này, ghi CSV 2 cột path,score (score = xác suất ẢNH GIẢ), "
             "rồi dùng import-scores.")


def cmd_import_scores(cfg, name, csv_path, list_name):
    """Nhập điểm do code gốc của baseline tạo ra -> tính CÙNG độ đo, CÙNG ảnh, CÙNG cách chia nguồn như mọi run."""
    import csv
    rows = read_list(lists_dir(cfg) / f"{list_name}.csv")
    scores = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            scores[r["path"]] = float(r["score"])
    by_tail = {"/".join(Path(k).parts[-2:]): v for k, v in scores.items()}  # dự phòng khi khác ổ đĩa/thư mục gốc
    keep, probs = [], []
    for r in rows:
        v = scores.get(r["path"], by_tail.get("/".join(Path(r["path"]).parts[-2:])))
        if v is not None:
            keep.append(r); probs.append(v)
    cover = len(keep) / max(1, len(rows))
    if cover < 0.99:
        log.warning(f"{name}/{list_name}: chỉ khớp {len(keep)}/{len(rows)} ảnh ({cover:.1%}) — kết quả KHÔNG so được "
                    f"trực tiếp với các run khác nếu thiếu nhiều")
    probs = np.array(probs, dtype=float)
    if probs.min() < 0 or probs.max() > 1:  # điểm dạng logit -> đưa về xác suất
        probs = 1 / (1 + np.exp(-probs))
    rd = Path(cfg["paths"]["runs"]) / f"EXT_{name}"; rd.mkdir(parents=True, exist_ok=True)
    out = rd / "eval_clean.json"
    done = load_json(out) if out.exists() else {}
    done[list_name] = per_source(keep, probs, cfg["eval"]["bootstrap"], cfg["eval"].get("sim_overlap"))
    done[list_name]["coverage"] = cover
    save_json(done, out)
    np.savez_compressed(rd / f"preds_clean_{list_name}.npz", path=np.array([r["path"] for r in keep]), prob=probs,
                        label=np.array([r["label"] for r in keep]), source=np.array([r["source"] for r in keep]))
    save_json(dict(external=True, name=name, source_csv=str(csv_path)), rd / "external.json")
    m = done[list_name].get("mean", done[list_name]["all"])
    log.info(f"EXT_{name} [{list_name}] AUROC TB {m.get('auroc', float('nan')):.4f} | phủ {cover:.1%}")


def cmd_import_dir(cfg, d):
    """Quy ước thư mục: <d>/<TÊN_BASELINE>/<tên danh sách>.csv (cột path,score)."""
    d = Path(d)
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        for f in sorted(sub.glob("*.csv")):
            if (lists_dir(cfg) / f"{f.stem}.csv").exists():
                cmd_import_scores(cfg, sub.name, f, f.stem)
            else:
                log.warning(f"{f}: không có lists/{f.stem}.csv tương ứng -> bỏ qua")


# ---------------------------------------------------------------- E11: hiệu năng
@torch.no_grad()
def cmd_profile(cfg, run):
    from torch.utils.flop_counter import FlopCounterMode
    model, rcfg = load_run(cfg, run)
    dev = get_device()
    x = torch.rand(1, 3, rcfg["train"]["crop"], rcfg["train"]["crop"], device=dev)
    clip_dim = next((g.dim for g in getattr(model, "spec", []) if g.name == "clip"), 0)
    emb = torch.zeros(1, clip_dim, device=dev) if clip_dim else None
    with FlopCounterMode(display=False) as fc:
        model(x, emb)
    gflops = fc.get_total_flops() / 1e9
    clip_gflops, clip_params = 0.0, 0.0
    if clip_dim:  # nhóm CLIP cần chạy bộ mã hoá CLIP khi suy luận -> cộng chi phí vào cho công bằng
        try:
            from .features import ClipEncoder
            enc = ClipEncoder(rcfg["clip"]["arch"], rcfg["clip"]["pretrained"], dev)
            with FlopCounterMode(display=False) as fc2:
                enc(x)
            clip_gflops = fc2.get_total_flops() / 1e9
            clip_params = sum(p.numel() for p in enc.parameters()) / 1e6
        except Exception as e:
            log.warning(f"Không đo được CLIP: {e}")
    bs = 32
    xb = x.repeat(bs, 1, 1, 1); eb = emb.repeat(bs, 1) if emb is not None else None
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3): model(xb, eb)
    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10): model(xb, eb)
    if dev.type == "cuda": torch.cuda.synchronize()
    dt = (time.time() - t0) / (10 * bs)
    rj = Path(cfg["paths"]["runs"]) / run / "result.json"
    tr = load_json(rj) if rj.exists() else {}
    res = dict(params_M=sum(p.numel() for p in model.parameters()) / 1e6 + clip_params,
               gflops=gflops + clip_gflops, gflops_without_clip=gflops,
               ms_per_image=dt * 1000, images_per_s=1 / dt,
               peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None,
               train_time_h=tr.get("train_time_s", 0) / 3600, train_peak_vram_gb=tr.get("peak_mem_gb"),
               device=str(dev), batch=bs, note="ms/ảnh đo không tính đọc ảnh; CLIP (nếu dùng) đã cộng vào FLOPs/tham số")
    save_json(res, Path(cfg["paths"]["runs"]) / run / "profile.json")
    log.info(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "bias-audit", "tables", "profile", "compare", "export-lists", "import-scores", "import-dir"])
    ap.add_argument("--dir", default="ext_scores")
    ap.add_argument("--name")
    ap.add_argument("--csv")
    ap.add_argument("--run-b")
    ap.add_argument("--runs", nargs="*", default=["*"])
    ap.add_argument("--run")
    ap.add_argument("--lists", nargs="*", default=["genimage_all_val"])
    ap.add_argument("--list")
    ap.add_argument("--robust", choices=["none", "all"], default="none")
    ap.add_argument("--out", default="paper/tables")
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.cmd == "run":
        cmd_run(cfg, a.runs, a.lists, a.robust == "all")
    elif a.cmd == "bias-audit":
        cmd_bias_audit(cfg, a.list, a.run)
    elif a.cmd == "tables":
        cmd_tables(cfg, a.out)
    elif a.cmd == "profile":
        for r in ([a.run] if a.run else _match_runs(cfg, a.runs)):
            cmd_profile(cfg, r)
    elif a.cmd == "export-lists":
        cmd_export_lists(cfg, a.lists, a.out if a.out != "paper/tables" else "ext_lists")
    elif a.cmd == "import-dir":
        cmd_import_dir(cfg, a.dir)
    elif a.cmd == "import-scores":
        cmd_import_scores(cfg, a.name, a.csv, a.list)
    elif a.cmd == "compare":
        cmd_compare(cfg, a.run, a.run_b, a.list)


if __name__ == "__main__":
    main()
