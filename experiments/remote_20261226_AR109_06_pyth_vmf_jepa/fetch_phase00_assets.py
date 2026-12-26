"""Resumable, CRC32-verified selective asset fetcher for AR109-06 Phase-0.0.

Runs strictly on remote compute host CPU (0 GPUh):
1. Extracts bit-exact encoder + target_encoder + predictor (skipping unused AdamW opt
   state) from official Meta PyTorch ZIP checkpoints via HTTP Range requests, verifying
   every single tensor's ZIP CRC32 against Meta's official Central Directory:
   - I-JEPA ViT-H/14: https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar
   - V-JEPA 2 ViT-L/16: https://hf-mirror.com/facebook/vjepa2-vitl-fpc64-256/resolve/main/original/model.pth
     (identical 5,127,726,842-byte archive to https://dl.fbaipublicfiles.com/vjepa2/vitl.pt)
2. Downloads compact Phase-0.0 public datasets:
   - facebook/IntPhys2 Debug/ (60 videos + metadata.csv, 34.2 MB)
   - mrm8488/ImageNet1K-val shard 0 (real ImageNet-1k val images)
   - djghosh/wds_vtab-dtd_test (DTD textures OOD)
   - MVTec-AD carpet & wood (with pixel-level anomaly masks)
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import json
import os
import pickle
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch


BASE_DIR = Path(os.environ.get("AR109_06_REMOTE_DIR", "/root/qll/ar-exp/AR109-06"))
CKPT_DIR = BASE_DIR / "ckpts"
DATA_DIR = BASE_DIR / "data"


class RemoteRangeFile:
    """Seekable read-only file over HTTP Range requests with retries."""

    def __init__(self, url: str, timeout: int = 30, retries: int = 5):
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.size = self._head_size()
        self.pos = 0

    def _head_size(self) -> int:
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, method="HEAD")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return int(r.headers["Content-Length"])
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        if self.pos > end:
            return b""
        data = fetch_range(self.url, self.pos, end, timeout=self.timeout, retries=self.retries)
        self.pos += len(data)
        return data


def fetch_range(url: str, start: int, end: int, timeout: int = 45, retries: int = 6) -> bytes:
    expected = end - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "Python-AR109-06"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                chunks = []
                got = 0
                while got < expected:
                    buf = r.read(min(1048576, expected - got))
                    if not buf:
                        break
                    chunks.append(buf)
                    got += len(buf)
                data = b"".join(chunks)
                if len(data) == expected:
                    return data
                raise IOError(f"Short read {len(data)} != {expected}")
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Range {start}-{end} failed after {retries} tries: {e}") from e
            time.sleep(min(10.0, 1.0 * (attempt + 1)))
    raise RuntimeError("unreachable")


class _InspectUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        stype = pid[1].__name__ if hasattr(pid[1], "__name__") else str(pid[1])
        return ("STORAGE", stype, str(pid[2]), int(pid[4]))

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, req, hooks: ("TENSOR", storage, size)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch":
            return type(name, (), {})
        return lambda *a, **kw: ("OBJ", module, name)


def _collect_keys(obj: Any, out: Dict[str, Tuple[str, int]]) -> None:
    if isinstance(obj, tuple) and obj and obj[0] == "TENSOR":
        _, stype, key, numel = obj[1]
        out[key] = (stype, numel)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_keys(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_keys(v, out)


_STORAGE_MAP = {
    "FloatStorage": (torch.float32, 4),
    "HalfStorage": (torch.float16, 2),
    "BFloat16Storage": (torch.bfloat16, 2),
    "DoubleStorage": (torch.float64, 8),
    "LongStorage": (torch.int64, 8),
    "IntStorage": (torch.int32, 4),
    "ByteStorage": (torch.uint8, 1),
    "BoolStorage": (torch.bool, 1),
}


def extract_selective_checkpoint(
    name: str,
    url: str,
    keep_top_keys: Tuple[str, ...] = ("encoder", "target_encoder", "predictor"),
    workers: int = 12,
) -> Path:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = CKPT_DIR / f"{name}_native_weights.pt"
    if out_pt.exists() and out_pt.stat().st_size > 100_000_000:
        print(f"[{name}] Already extracted: {out_pt} ({out_pt.stat().st_size/1e9:.3f} GB)", flush=True)
        return out_pt

    parts_dir = CKPT_DIR / f"{name}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{name}] Reading remote ZIP central directory from {url} ...", flush=True)
    rf = RemoteRangeFile(url)
    with zipfile.ZipFile(rf, "r") as zf:
        infos = {i.filename: i for i in zf.infolist()}
        pkl_name = [k for k in infos if k.endswith("data.pkl")][0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)

    inspected = _InspectUnpickler(io.BytesIO(pkl_bytes)).load()
    needed: Dict[str, Tuple[str, int]] = {}
    for top_k in keep_top_keys:
        if top_k not in inspected:
            raise KeyError(f"[{name}] Required key {top_k!r} missing from checkpoint! Keys={list(inspected.keys())}")
        _collect_keys(inspected[top_k], needed)

    total_bytes = sum(infos[prefix + "data/" + k].compress_size for k in needed)
    print(
        f"[{name}] Found {len(needed)} needed weight tensors for {keep_top_keys} "
        f"({total_bytes/1e9:.3f} GB vs full archive {rf.size/1e9:.3f} GB)",
        flush=True,
    )

    # Sort largest first for better parallel utilization
    sorted_keys = sorted(
        needed.keys(),
        key=lambda k: infos[prefix + "data/" + k].compress_size,
        reverse=True,
    )

    done_bytes = 0
    done_count = 0
    t0 = time.time()

    def download_one(key: str) -> Tuple[str, int]:
        zinfo = infos[prefix + "data/" + key]
        dst = parts_dir / f"{key}.bin"
        if dst.exists() and dst.stat().st_size == zinfo.file_size:
            # Verify CRC32
            if (zlib.crc32(dst.read_bytes()) & 0xFFFFFFFF) == zinfo.CRC:
                return key, zinfo.compress_size

        # Parse 30-byte local file header to find exact payload offset
        lh_raw = fetch_range(url, zinfo.header_offset, zinfo.header_offset + 29)
        sig, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack("<IHHHHHIIIHH", lh_raw)
        if sig != 0x04034B50:
            raise RuntimeError(f"Bad local ZIP header sig {hex(sig)} for {key}")
        data_start = zinfo.header_offset + 30 + fn_len + ex_len
        data_end = data_start + zinfo.compress_size - 1

        # Fetch in 4 MiB chunks if large so retries are granular
        chunk_sz = 4 * 1048576
        if zinfo.compress_size <= chunk_sz:
            comp = fetch_range(url, data_start, data_end)
        else:
            bufs = []
            cur = data_start
            while cur <= data_end:
                nxt = min(data_end, cur + chunk_sz - 1)
                bufs.append(fetch_range(url, cur, nxt))
                cur = nxt + 1
            comp = b"".join(bufs)

        if zinfo.compress_type == zipfile.ZIP_STORED:
            raw = comp
        elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(comp, -zlib.MAX_WBITS)
        else:
            raise RuntimeError(f"Unsupported ZIP compression {zinfo.compress_type}")

        if len(raw) != zinfo.file_size:
            raise RuntimeError(f"Size mismatch for {key}: {len(raw)} != {zinfo.file_size}")
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        if crc != zinfo.CRC:
            raise RuntimeError(f"CRC32 mismatch for {key}: {hex(crc)} != {hex(zinfo.CRC)}")

        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, dst)
        return key, zinfo.compress_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_one, k) for k in sorted_keys]
        for fut in concurrent.futures.as_completed(futs):
            _, nbytes = fut.result()
            done_bytes += nbytes
            done_count += 1
            if done_count % 40 == 0 or done_count == len(sorted_keys):
                dt = max(time.time() - t0, 1e-6)
                rate = done_bytes / dt / 1e6
                print(
                    f"[{name}] {done_count}/{len(sorted_keys)} tensors "
                    f"({done_bytes/1e9:.3f}/{total_bytes/1e9:.3f} GB, {rate:.2f} MB/s)",
                    flush=True,
                )

    # Reassemble clean state dicts using exact verified tensor buffers
    print(f"[{name}] Assembling verified checkpoint {out_pt} ...", flush=True)
    needed_set = set(needed.keys())

    class _AssembleUnpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            # pid = ('storage', storage_cls, key, location, numel)
            storage_cls = pid[1]
            key = str(pid[2])
            numel = int(pid[4])
            if key in needed_set:
                raw = (parts_dir / f"{key}.bin").read_bytes()
                ut = torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8)
                return torch.storage.TypedStorage(wrap_storage=ut, dtype=storage_cls.dtype, _internal=True)
            # Unused opt/scaler storage -> 0-byte dummy typed storage
            ut = torch.UntypedStorage(0)
            return torch.storage.TypedStorage(wrap_storage=ut, dtype=storage_cls.dtype, _internal=True)

        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                def _rebuild(storage, storage_offset, size, stride, requires_grad, backward_hooks):
                    if storage.nbytes() == 0:
                        return None
                    t = torch.empty(0, dtype=storage.dtype)
                    t.set_(storage.untyped(), storage_offset, size, stride)
                    return t.clone()
                return _rebuild
            return super().find_class(module, name)

    full_obj = _AssembleUnpickler(io.BytesIO(pkl_bytes)).load()
    clean = {k: full_obj[k] for k in keep_top_keys}
    clean["_meta"] = {
        "source_url": url,
        "remote_archive_size_bytes": rf.size,
        "epoch": full_obj.get("epoch", None),
        "crc32_verified_tensors": len(needed_set),
    }
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(clean, tmp_pt)
    os.replace(tmp_pt, out_pt)
    print(f"[{name}] DONE -> {out_pt} ({out_pt.stat().st_size/1e9:.3f} GB)", flush=True)
    return out_pt


def download_datasets() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    endpoint = "https://hf-mirror.com"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. IntPhys 2 Debug (60 videos + metadata.csv, 34.2 MB)
    intphys_dir = DATA_DIR / "intphys2"
    print("[data] Downloading facebook/IntPhys2 Debug/ ...", flush=True)
    snapshot_download(
        repo_id="facebook/IntPhys2",
        repo_type="dataset",
        allow_patterns=["Debug/*"],
        local_dir=str(intphys_dir),
        endpoint=endpoint,
    )
    print(f"[data] IntPhys2 Debug ready at {intphys_dir}", flush=True)

    # 2. ImageNet1K-val shard 0 (real ImageNet-1k validation images)
    in1k_dir = DATA_DIR / "imagenet1k_val"
    print("[data] Downloading mrm8488/ImageNet1K-val shard 0 ...", flush=True)
    hf_hub_download(
        repo_id="mrm8488/ImageNet1K-val",
        repo_type="dataset",
        filename="data/train-00000-of-00014.parquet",
        local_dir=str(in1k_dir),
        endpoint=endpoint,
    )
    print(f"[data] ImageNet1K-val shard 0 ready at {in1k_dir}", flush=True)

    # 3. DTD OOD test tar
    dtd_dir = DATA_DIR / "dtd_ood"
    print("[data] Downloading djghosh/wds_vtab-dtd_test test/0.tar ...", flush=True)
    hf_hub_download(
        repo_id="djghosh/wds_vtab-dtd_test",
        repo_type="dataset",
        filename="test/0.tar",
        local_dir=str(dtd_dir),
        endpoint=endpoint,
    )
    print(f"[data] DTD OOD ready at {dtd_dir}", flush=True)

    # 4. MVTec-AD carpet & wood (official direct tar.xz archives with test + ground_truth masks)
    mvtec_dir = DATA_DIR / "mvtec_ad"
    mvtec_dir.mkdir(parents=True, exist_ok=True)
    mvtec_urls = {
        "carpet": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420937484-1629951672/carpet.tar.xz",
        "wood": "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938383-1629953354/wood.tar.xz",
    }
    import subprocess
    for cat, url in mvtec_urls.items():
        cat_dir = mvtec_dir / cat
        if (cat_dir / "test").exists() and (cat_dir / "ground_truth").exists():
            print(f"[data] MVTec-AD {cat} already extracted at {cat_dir}", flush=True)
            continue
        tar_path = mvtec_dir / f"{cat}.tar.xz"
        print(f"[data] Downloading MVTec-AD {cat} from {url} ...", flush=True)
        subprocess.run(["curl", "-fSL", "-C", "-", "-o", str(tar_path), url], check=True)
        print(f"[data] Extracting MVTec-AD {cat} ...", flush=True)
        subprocess.run(["tar", "-xJf", str(tar_path), "-C", str(mvtec_dir)], check=True)
        print(f"[data] MVTec-AD {cat} ready at {cat_dir}", flush=True)


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "datasets"):
        download_datasets()
    if mode in ("all", "vjepa2"):
        extract_selective_checkpoint(
            "vjepa2_vitl",
            "https://hf-mirror.com/facebook/vjepa2-vitl-fpc64-256/resolve/main/original/model.pth",
            keep_top_keys=("encoder", "target_encoder", "predictor"),
            workers=12,
        )
    if mode in ("all", "ijepa"):
        extract_selective_checkpoint(
            "ijepa_vith14_in1k",
            "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar",
            keep_top_keys=("encoder", "target_encoder", "predictor"),
            workers=16,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
