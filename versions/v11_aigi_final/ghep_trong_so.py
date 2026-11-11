"""Ghép trọng số mô hình đã tách nhỏ: runs/<run>/final.pt.part00, part01, ... -> runs/<run>/final.pt

GitHub giới hạn kích thước file khi tải lên qua trình duyệt, nên mỗi final.pt (~87 MB) được tách thành các phần ~9,5 MB.
Chạy MỘT lần sau khi tải repo về (cần trước khi chạy demo hoặc đánh giá lại):

  python ghep_trong_so.py            # ghép mọi run, kiểm tra SHA-256 với TRONG_SO_SHA256.txt
  python ghep_trong_so.py --xoa      # ghép xong thì xoá các file .part cho gọn
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xoa", action="store_true", help="xoá các file .part sau khi ghép đúng")
    a = ap.parse_args()
    ref = {}
    f = ROOT / "TRONG_SO_SHA256.txt"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, name = line.split(maxsplit=1)
                ref[name.strip()] = h
    ok = bad = 0
    for run in sorted((ROOT / "runs").iterdir()):
        parts = sorted(run.glob("final.pt.part*"))
        out = run / "final.pt"
        if parts:
            with open(out, "wb") as w:
                for p in parts:
                    w.write(p.read_bytes())
        if not out.exists():
            continue
        key = f"{run.name}/final.pt"
        h = sha256(out)
        good = key not in ref or ref[key] == h
        print(f"{'OK ' if good else 'LỖI'} {key}  {out.stat().st_size / 1e6:.1f} MB")
        if good:
            ok += 1
            if parts and a.xoa:
                for p in parts:
                    p.unlink()
        else:
            bad += 1
    print(f"Xong: {ok} đúng, {bad} sai SHA-256." + (" Tải lại các phần của run bị LỖI." if bad else ""))


if __name__ == "__main__":
    main()
