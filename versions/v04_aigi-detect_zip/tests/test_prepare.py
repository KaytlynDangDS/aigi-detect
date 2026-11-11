"""Kiểm tra logic src/prepare_data.py KHÔNG cần mạng: shard arrow giả (đúng lược đồ nebula/GenImage-arrow),
tải HTTP có tiếp tục qua server cục bộ, giải nén + sắp xếp Synthbuster, ghi config.local.yaml.
  python tests/test_prepare.py
"""
from __future__ import annotations

import functools
import http.server
import io
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import prepare_data as P  # noqa: E402
from src.config import load_config  # noqa: E402


def img_bytes(fmt, seed):
    a = np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    b = io.BytesIO(); Image.fromarray(a).save(b, fmt); return b.getvalue()


def make_shard(path: Path, n_real, n_fake, gen_id):
    rows = dict(image_path=[], image=[], label=[], generator=[])
    for i in range(n_real):
        rows["image_path"].append(f"x/nature/ILSVRC2012_val_{gen_id}{i:05d}.JPEG"); rows["image"].append(img_bytes("JPEG", i))
        rows["label"].append(0); rows["generator"].append(gen_id)
    for i in range(n_fake):
        rows["image_path"].append(f"x/ai/{gen_id}_fake_{i}.PNG"); rows["image"].append(img_bytes("PNG", 1000 + i))
        rows["label"].append(1); rows["generator"].append(gen_id)
    t = pa.table(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.ipc.new_stream(str(path), t.schema) as w:   # save_to_disk dùng định dạng stream
        w.write_table(t)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="prep_"))
    try:
        cfg = load_config()
        prep = P.Prep(cfg, tmp / "data", keep_archives=False, genimage_test="arrow", mini_train=8)
        # ---- 1. GenImage arrow: giả lập repo bằng thư mục cục bộ
        repo = tmp / "repo"
        for g, gid in [("ADM", 0), ("stable_diffusion_v_1_4", 4)]:
            for k in range(2):
                make_shard(repo / f"data/test/{g}/data-0000{k}-of-00002.arrow", 3, 3, gid)
                make_shard(repo / f"data/train/{g}/data-0000{k}-of-00002.arrow", 5, 5, gid)
        files = [str(p.relative_to(repo).as_posix()) for p in repo.rglob("*.arrow")]

        def fake_dl(repo_id, filename, repo_type, local_dir):
            dst = Path(local_dir) / filename; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo / filename, dst); return str(dst)
        with mock.patch("huggingface_hub.HfApi.list_repo_files", return_value=files), \
             mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_dl):
            c1 = prep._arrow_split("test", "val", "adm", None)
            c2 = prep._arrow_split("train", "train", "sd14", 4)
            files2 = list(files)
            for k in range(2, 9):  # thêm shard để thử chọn 1/3 shard chia đều
                make_shard(repo / f"data/train/stable_diffusion_v_1_4/data-0000{k}-of-00009.arrow", 5, 5, 4)
            files2 = [str(p.relative_to(repo).as_posix()) for p in repo.rglob("*.arrow")]
        with mock.patch("huggingface_hub.HfApi.list_repo_files", return_value=files2), \
             mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_dl):
            prep2 = P.Prep(cfg, tmp / "data2", genimage_test="arrow", train_frac=0.34)
            c3 = prep2._arrow_split("train", "train", "sd14", None, frac=0.34)
        n_shards = len([f for f in files2 if "/train/stable_diffusion_v_1_4/" in f])
        assert c3[0] + c3[1] == round(n_shards * 0.34) * 10, (c3, n_shards)
        print(f"1b. lite: {round(n_shards * 0.34)}/{n_shards} shard -> {c3}")
        out = tmp / "data/raw/genimage/_arrow"
        assert c1 == {0: 6, 1: 6}, c1
        assert c2[0] >= 4 and c2[1] >= 4, c2
        assert (out / "adm/val/nature").exists() and next((out / "adm/val/ai").iterdir()).suffix == ".png"
        assert next((out / "adm/val/nature").iterdir()).suffix == ".jpg", "phải giữ JPEG gốc"
        print("1. arrow -> ảnh gốc OK", c1, c2)

        # ---- 1c. fit75: lọc Grommelt + nén ngay khi tải, bản gốc + bản sạch
        def jpeg_bytes(w, h, q, seed):
            a = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
            bb = io.BytesIO(); Image.fromarray(a).save(bb, "JPEG", quality=q); return bb.getvalue()
        repo3 = tmp / "repo3"
        for k in range(4):
            rows = dict(image_path=[], image=[], label=[], generator=[])
            for i in range(6):  # 2 đạt chuẩn (500x500 q96), 2 sai kích thước, 2 sai chất lượng
                w, h, q = [(500, 500, 96), (500, 375, 96), (500, 500, 90)][i % 3]
                rows["image_path"].append(f"x/nature/r{k}_{i}.JPEG"); rows["image"].append(jpeg_bytes(w, h, q, i))
                rows["label"].append(0); rows["generator"].append(4)
            for i in range(6):
                rows["image_path"].append(f"x/ai/f{k}_{i}.PNG"); rows["image"].append(img_bytes("PNG", 50 + i))
                rows["label"].append(1); rows["generator"].append(4)
            pth = repo3 / f"data/train/stable_diffusion_v_1_4/data-0000{k}-of-00004.arrow"
            pth.parent.mkdir(parents=True, exist_ok=True)
            t = pa.table(rows)
            with pa.ipc.new_stream(str(pth), t.schema) as w_:
                w_.write_table(t)
        files3 = [str(p.relative_to(repo3).as_posix()) for p in repo3.rglob("*.arrow")]

        def fake_dl3(repo_id, filename, repo_type, local_dir):
            dst = Path(local_dir) / filename; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo3 / filename, dst); return str(dst)
        with mock.patch("huggingface_hub.HfApi.list_repo_files", return_value=files3), \
             mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_dl3):
            prep3 = P.Prep(cfg, tmp / "data3", fit_n_raw=10, fit_n_clean=6)
            c4 = prep3.item_genimage_sd14_fit()
        cln = tmp / "data3/raw/genimage/_clean/sd14/train"
        assert c4["clean_real"] == 6 and c4["raw_real"] == 10 and c4["raw_fake"] == 10, c4
        assert all(p.suffix == ".jpg" for p in (cln / "ai").iterdir()), "ảnh giả bản sạch phải là JPEG"
        from src.data import estimate_jpeg_quality
        assert all(estimate_jpeg_quality(Image.open(p)) == 96 for p in (cln / "nature").iterdir())
        assert all(Image.open(p).size == (500, 500) for p in (cln / "nature").iterdir())
        print("1c. fit75 lọc Grommelt + nén khi tải OK", c4)

        # ---- 2. HTTP tải có tiếp tục + md5 + giải nén + sắp xếp kiểu Synthbuster
        srv_dir = tmp / "srv"; srv_dir.mkdir()
        zpath = srv_dir / "synthbuster.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            for gname in ("dalle2", "stable-diffusion-1-3"):
                for i in range(3):
                    z.writestr(f"synthbuster/{gname}/{i}.png", img_bytes("PNG", i))
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_address[1]}/synthbuster.zip"
        md5 = P.md5sum(zpath)
        dst = P.http_download(url, tmp / "dl/synthbuster.zip", md5=md5)
        assert P.md5sum(dst) == md5
        real_http = P.http_download
        with mock.patch.object(P, "http_download",
                               side_effect=lambda u, d, md5=None: real_http(url if "zenodo" in u else u + "x", d, md5=None)):
            info = prep.item_synthbuster()   # RAISE sẽ lỗi (404) -> phải chỉ cảnh báo, không dừng
        sb = tmp / "data/raw/test/synthbuster"
        assert P.count_images(sb / "dalle2/fake") == 3 and P.count_images(sb / "stable-diffusion-1-3/fake") == 3, info
        httpd.shutdown()
        print("2. tải HTTP + md5 + sắp xếp Synthbuster OK", info)

        # ---- 3. ghi config.local.yaml và load_config đọc được
        cfg_copy = tmp / "config.yaml"; shutil.copy(ROOT / "config.yaml", cfg_copy)
        p = prep.write_local_config(cfg_copy)
        loc = yaml.safe_load(p.read_text(encoding="utf-8"))
        c = load_config(cfg_copy)
        assert c["genimage"]["generators"]["adm"] == "_arrow/adm" and c["genimage"]["generators"]["sd14"] == "_arrow/sd14"
        assert c["test_benchmarks"]["synthbuster"].endswith("synthbuster")
        assert c["paths"]["data_root"] == loc["paths"]["data_root"]
        print("3. config.local.yaml OK:", c["genimage"]["generators"])

        # ---- 4. danh sách GenImage từ dữ liệu arrow (có VAL tách từ train)
        c["paths"]["lists"] = str(tmp / "lists")
        c["genimage"]["generators"] = {"sd14": "_arrow/sd14", "adm": "_arrow/adm"}
        from src.data import lists_genimage
        from src.utils import read_list
        lists_genimage(c)
        tr = read_list(tmp / "lists/genimage_sd14_train.csv"); tv = read_list(tmp / "lists/genimage_sd14_trainval.csv")
        assert not ({r["path"] for r in tr} & {r["path"] for r in tv}), "VAL trùng TRAIN!"
        print(f"4. danh sách OK: train {len(tr)}, val {len(tv)}, test {len(read_list(tmp / 'lists/genimage_all_val.csv'))}")
        print("\nTEST PREPARE OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
