"""Tách đặc trưng (mục 7): RGB, wavelet (HH và wavelet packet 16 dải), NPR, phổ FFT, CLIP.

Mỗi đặc trưng được chia thành các NHÓM; mỗi nhóm có một cổng ở mô hình (mục 8).
Với crop 256, mọi nhóm không gian có kích thước 64x64.

Lệnh:
  python -m src.features cache-clip --lists genimage_sd14_train genimage_all_val sim_upsample ...
  python -m src.features cache-clip --lists all          # mọi file trong lists/
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import lists_dir, load_config
from .utils import fp16_is_fast, get_device, get_logger, read_list

log = get_logger("features")

BAND_NAMES = ["LL", "LH", "HL", "HH"]
CLIP_DIMS = {"ViT-L-14": 768, "ViT-B-16": 512, "ViT-B-32": 512, "ViT-H-14": 1024}


# ---------------------------------------------------------------- phép biến đổi
def haar_dwt(x: torch.Tensor):
    """[B,C,H,W] -> [LL, LH, HL, HH], mỗi cái [B,C,H/2,W/2] (Haar trực chuẩn)."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return [(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2]


def wpt2(x: torch.Tensor):
    """Wavelet packet 2 tầng: 16 dải, thứ tự [LL-LL, LL-LH, ..., HH-HH], mỗi dải [B,3,H/4,W/4]."""
    return [s2 for s1 in haar_dwt(x) for s2 in haar_dwt(s1)]


def npr(x: torch.Tensor):
    """Neighboring Pixel Relationships (Tan et al., CVPR 2024): x - up(down(x)) bằng nearest."""
    up = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="nearest"), scale_factor=2, mode="nearest")
    return x - up


def fft_radial(x: torch.Tensor, n_bins: int = 128):
    """Phổ biên độ log trung bình theo vòng tròn: [B,n_bins]."""
    g = x.mean(1)
    mag = torch.log1p(torch.fft.fftshift(torch.fft.fft2(g), dim=(-2, -1)).abs())
    H, W = g.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device) - H // 2,
                            torch.arange(W, device=x.device) - W // 2, indexing="ij")
    r = (torch.sqrt((yy ** 2 + xx ** 2).float()) / (min(H, W) / 2) * (n_bins - 1)).long().clamp(max=n_bins - 1).flatten()
    s = torch.zeros(g.shape[0], n_bins, device=x.device).index_add_(1, r, mag.flatten(1))
    return s / torch.bincount(r, minlength=n_bins).clamp(min=1)


# ---------------------------------------------------------------- nhóm đặc trưng
@dataclass
class Group:
    name: str
    kind: str  # "sp" (không gian) | "vec" (vector)
    dim: int   # số kênh (sp) hoặc số chiều (vec)


def group_spec(features: list[str], clip_arch: str = "ViT-L-14") -> list[Group]:
    sp, vec = [], []
    if "rgb" in features:
        sp.append(Group("rgb", "sp", 48))
    if "hh" in features:
        sp.append(Group("hh1", "sp", 12))
    if "wpt" in features:
        sp += [Group(f"wpt_{a}-{b}", "sp", 3) for a in BAND_NAMES for b in BAND_NAMES]
    if "npr" in features:
        sp.append(Group("npr", "sp", 48))
    if "fft" in features:
        vec += [Group(f"fft_b{i}", "vec", 16) for i in range(8)]
    if "clip" in features:
        vec.append(Group("clip", "vec", CLIP_DIMS.get(clip_arch, 768)))
    return sp + vec


def compute_groups(x: torch.Tensor, spec: list[Group], clip_emb: torch.Tensor | None = None):
    """x: [B,3,256,256] trong [0,1]. Trả về (list tensor không gian [B,c,64,64], list vector [B,d])."""
    names = {g.name for g in spec}
    sp, vec = [], []
    cache = {}
    for g in spec:
        if g.name == "rgb":
            sp.append(F.pixel_unshuffle(x, 4))
        elif g.name == "hh1":
            sp.append(F.pixel_unshuffle(haar_dwt(x)[3], 2))
        elif g.name.startswith("wpt_"):
            if "wpt" not in cache:
                cache["wpt"] = wpt2(x)
            a, b = g.name[4:].split("-")
            sp.append(cache["wpt"][BAND_NAMES.index(a) * 4 + BAND_NAMES.index(b)])
        elif g.name == "npr":
            sp.append(F.pixel_unshuffle(npr(x), 4))
        elif g.name.startswith("fft_b"):
            if "fft" not in cache:
                cache["fft"] = fft_radial(x).split(16, dim=1)
            vec.append(cache["fft"][int(g.name[5:])])
        elif g.name == "clip":
            if clip_emb is None:
                raise ValueError("Cần embedding CLIP (cache hoặc ClipEncoder)")
            vec.append(clip_emb.float())
    assert len(sp) + len(vec) == len(names)
    return sp, vec


# ---------------------------------------------------------------- CLIP
class ClipEncoder(torch.nn.Module):
    """CLIP đóng băng; nhận tensor [B,3,H,W] trong [0,1], tự resize 224 + chuẩn hoá."""
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, arch="ViT-L-14", pretrained="openai", device=None):
        super().__init__()
        import open_clip
        self.device = device or get_device()
        self.model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.use_half = self.device.type == "cuda" and fp16_is_fast()  # GTX 16xx: fp16 chậm hơn fp32 -> giữ fp32
        if self.use_half:
            self.model = self.model.half()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1))
        self.to(self.device)

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x.to(self.device).float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        if self.use_half:
            x = x.half()
        e = self.model.encode_image(x).float()
        return e / e.norm(dim=-1, keepdim=True)


class ClipBaseFromFinetune:
    """Lấy embedding CLIP GỐC (như ClipEncoder) của đúng lô ảnh vừa đi qua một ClipFinetune (fine-tune n khối cuối)
    mà KHÔNG chạy lại 24-n khối đầu: phần đầu đóng băng nên y hệt CLIP gốc -> gắn hook lấy đầu ra khối (24-n-1),
    rồi chỉ chạy n khối cuối + ln_post + proj của CLIP gốc. Toán học y hệt ClipEncoder (cùng trọng số, cùng phép
    tính, fp32); kiểm tra trọng số phần đầu trùng khớp khi khởi tạo. Dùng để S_clip_ft vừa đánh giá độ bền vừa
    ghi cache CLIP ảnh biến đổi cho các run cổng (tiết kiệm một lượt ViT-L trên toàn bộ ảnh)."""

    class _Skip(torch.nn.Module):
        def __init__(self, owner, last):
            super().__init__()
            self.owner, self.last = owner, last

        def forward(self, x, attn_mask=None):
            return self.owner.captured if self.last else x

    def __init__(self, ft, arch="ViT-L-14", pretrained="openai", device=None):
        import open_clip
        self.device = device or get_device()
        self.captured = None
        base = open_clip.create_model_and_transforms(arch, pretrained=pretrained)[0].visual.eval()
        blocks_ft, blocks_b = ft.visual.transformer.resblocks, base.transformer.resblocks
        k = len(blocks_ft) - int(ft.n_blocks)
        assert 0 < k < len(blocks_ft), k
        # phần đầu (conv1, pos, ln_pre, khối 0..k-1) phải y hệt CLIP gốc
        for a, b in [(ft.visual.conv1, base.conv1), (ft.visual.ln_pre, base.ln_pre)] + [(blocks_ft[i], blocks_b[i]) for i in range(k)]:
            sa, sb = a.state_dict(), b.state_dict()
            assert sa.keys() == sb.keys() and all(torch.equal(sa[n].cpu(), sb[n].cpu()) for n in sa), "phần đóng băng khác CLIP gốc"
        assert torch.equal(ft.visual.class_embedding.cpu(), base.class_embedding.cpu())
        assert torch.equal(ft.visual.positional_embedding.cpu(), base.positional_embedding.cpu())
        for i in range(k):
            blocks_b[i] = self._Skip(self, last=(i == k - 1))
        blocks_ft[k - 1].register_forward_hook(lambda m, inp, out: setattr(self, "captured", out))
        for p in base.parameters():
            p.requires_grad_(False)
        self.base = base.to(self.device)
        self.mean = torch.tensor(ClipEncoder.MEAN).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(ClipEncoder.STD).view(1, 3, 1, 1).to(self.device)

    @torch.no_grad()
    def __call__(self, x):
        """Gọi NGAY SAU ft(x) với cùng x (lô ảnh [0,1]); trả embedding CLIP gốc đã chuẩn hoá L2 (fp32)."""
        assert self.captured is not None and self.captured.dtype == torch.float32
        x = F.interpolate(x.to(self.device).float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        e = self.base((x - self.mean) / self.std).float()  # phần nhúng ảnh chạy lại (rẻ) nhưng bị _Skip thay bằng captured
        self.captured = None
        return e / e.norm(dim=-1, keepdim=True)


def clip_cache_path(cfg, list_name: str) -> Path:
    return Path(cfg["paths"]["cache"]) / f"clip_{cfg['clip']['arch']}_{list_name}.npz"


def cache_clip(cfg, list_name: str, batch: int = 64, workers: int = 4):
    """Tính embedding CLIP cho cả danh sách. Ghi tạm .part.npy mỗi 50 lô -> bị ngắt thì chạy lại tiếp từ chỗ dở."""
    from .data import ImageListDataset
    out = clip_cache_path(cfg, list_name)
    if out.exists():
        log.info(f"Đã có {out.name}, bỏ qua")
        return
    rows = read_list(lists_dir(cfg) / f"{list_name}.csv")
    part = out.with_suffix(".part.npy")
    embs, done = [], 0
    if part.exists():
        try:
            prev = np.load(part)
            if prev.ndim == 2 and 0 < prev.shape[0] <= len(rows):
                embs, done = [prev], int(prev.shape[0])
                log.info(f"[{list_name}] tiếp tục từ {done}/{len(rows)} (file tạm)")
        except Exception:
            pass
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 6 * 2 ** 30:
        batch = min(batch, 32)  # GPU 4 GB: ViT-L fp32 lô 64 chiếm quá nhiều VRAM
    ds = ImageListDataset(rows[done:], crop=cfg["train"]["crop"], train=False)
    dl = DataLoader(ds, batch_size=batch, num_workers=workers)
    enc = ClipEncoder(cfg["clip"]["arch"], cfg["clip"]["pretrained"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".tmp.npy")
    since = 0
    for i, (x, *_rest) in enumerate(dl):
        embs.append(enc(x).cpu().numpy().astype(np.float16))
        since += 1
        if i % 100 == 0:
            log.info(f"[{list_name}] {done + i * batch}/{len(rows)}")
        if since >= 50:
            np.save(tmp, np.concatenate(embs)); tmp.replace(part); since = 0
    emb = np.concatenate(embs)
    assert emb.shape[0] == len(rows), (emb.shape, len(rows))
    np.savez(out, paths=np.array([r["path"] for r in rows]), emb=emb)
    part.unlink(missing_ok=True)
    log.info(f"Lưu {out}")


class ClipStore:
    """Tra embedding CLIP theo đường dẫn ảnh từ các file cache; thiếu thì trả mask False."""

    def __init__(self, cfg, list_names: list[str]):
        self.index, chunks, n = {}, [], 0
        for name in list_names:
            p = clip_cache_path(cfg, name)
            if not p.exists():
                log.warning(f"Chưa có cache CLIP cho {name} -> sẽ tính trực tiếp (chậm). Chạy: python -m src.features cache-clip --lists {name}")
                continue
            z = np.load(p, allow_pickle=False)
            for j, path in enumerate(z["paths"]):
                self.index.setdefault(str(path), n + j)
            chunks.append(z["emb"])
            n += len(z["emb"])
        self.emb = torch.from_numpy(np.concatenate(chunks)).float() if chunks else None

    def lookup(self, paths: list[str]):
        idx = [self.index.get(p, -1) for p in paths]
        mask = torch.tensor([i >= 0 for i in idx])
        if self.emb is None or not mask.any():
            return None, mask
        out = torch.zeros(len(paths), self.emb.shape[1])
        out[mask] = self.emb[[i for i in idx if i >= 0]]
        return out, mask


class ClipPerturbCache:
    """Embedding CLIP của ảnh ĐÃ biến đổi (đánh giá độ bền). Biến đổi là xác định (nhiễu seed 0, crop giữa khi test)
    nên cùng (ảnh, biến đổi, crop) cho cùng tensor vào CLIP -> tính MỘT lần, mọi run cổng dùng lại (giống cache ảnh sạch).
    Lưu fp16 như cache sạch; run tính lần đầu cũng dùng giá trị đã làm tròn fp16 để mọi run thấy đúng cùng embedding.
    File: <cache>/clip_<arch>_perturb_<tag>_c<crop>.npz ; lỗi đọc/ghi thì bỏ qua, tính trực tiếp như cũ."""

    def __init__(self, cfg, tag: str):
        arch = cfg["clip"]["arch"].replace("/", "-")
        self.path = Path(cfg["paths"]["cache"]) / f"clip_{arch}_perturb_{tag}_c{cfg['eval']['crop']}.npz"
        self.index, self.chunks, self.new_paths, self.new_embs, n = {}, [], [], [], 0
        try:
            if self.path.exists():
                z = np.load(self.path, allow_pickle=False)
                for j, path in enumerate(z["paths"]):
                    self.index.setdefault(str(path), n + j)
                self.chunks.append(z["emb"]); n += len(z["emb"])
                log.info(f"[{tag}] cache CLIP ảnh biến đổi: {n} ảnh ({self.path.name})")
        except Exception as e:
            log.warning(f"Không đọc được {self.path.name}: {e} -> tính trực tiếp")
            self.index, self.chunks, n = {}, [], 0
        self.emb = torch.from_numpy(np.concatenate(self.chunks)).float() if self.chunks else None

    def lookup(self, paths: list[str]):
        idx = [self.index.get(p, -1) for p in paths]
        mask = torch.tensor([i >= 0 for i in idx])
        if self.emb is None or not mask.any():
            return None, mask
        out = torch.zeros(len(paths), self.emb.shape[1])
        out[mask] = self.emb[[i for i in idx if i >= 0]]
        return out, mask

    def add(self, paths: list[str], emb_fp16: np.ndarray):
        self.new_paths += list(paths); self.new_embs.append(emb_fp16)

    def save(self):
        if not self.new_paths:
            return
        try:
            old_paths = [None] * sum(len(c) for c in self.chunks)
            for p, i in self.index.items():
                old_paths[i] = p
            paths = [p for p in old_paths if p is not None] + self.new_paths
            emb = np.concatenate(self.chunks + self.new_embs).astype(np.float16)
            assert len(paths) == len(emb), (len(paths), len(emb))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, paths=np.array(paths), emb=emb)
            tmp.replace(self.path)
            log.info(f"Lưu cache CLIP ảnh biến đổi: +{len(self.new_paths)} -> {len(paths)} ảnh ({self.path.name})")
        except Exception as e:
            log.warning(f"Không ghi được {self.path.name}: {e}")
        self.new_paths, self.new_embs = [], []


# ---------------------------------------------------------------- đặc trưng thủ công cho Logistic Regression (E2)
@torch.no_grad()
def handcrafted(x: torch.Tensor, features: list[str]) -> torch.Tensor:
    """Vector đặc trưng thủ công [B,D] từ ảnh [B,3,H,W]."""
    out = []
    if "rgb" in features:
        g = x.mean(1, keepdim=True)
        out += [x.mean((2, 3)), x.std((2, 3)), F.adaptive_avg_pool2d(g, 8).flatten(1)]
    if "fft" in features:
        out.append(fft_radial(x))
    if "hh" in features:
        hh = haar_dwt(x)[3]
        out += [hh.abs().mean((2, 3)), hh.std((2, 3)), fft_radial(hh, 64)]
    if "wpt" in features:
        bands = wpt2(x)
        out += [torch.cat([b.abs().mean((2, 3)) for b in bands], 1), torch.cat([b.std((2, 3)) for b in bands], 1)]
    if "npr" in features:
        n = npr(x)
        out += [n.abs().mean((2, 3)), n.std((2, 3)), fft_radial(n, 64)]
    return torch.cat(out, 1) if out else torch.zeros(x.shape[0], 0, device=x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache-clip"])
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    names = [p.stem for p in sorted(lists_dir(cfg).glob("*.csv"))] if a.lists == ["all"] else a.lists
    for n in names:
        if not (lists_dir(cfg) / f"{n}.csv").exists():
            print(f"[cache-clip] bỏ qua {n}: chưa có lists/{n}.csv")
            continue
        cache_clip(cfg, n, a.batch, a.workers)


if __name__ == "__main__":
    main()
