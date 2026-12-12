#!/usr/bin/env python3
"""CPU-only downloader for paired RLinf Pi0.5 SFT vs PPO checkpoints via hf-mirror."""
import os
import shutil
import time
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/gpufree-data/hf_cache"

from huggingface_hub import hf_hub_download

BASE_TEMPLATE = Path("/root/gpufree-data/vla_flow_tts/models/pi05_libero_base")
OUT_ROOT = Path("/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

REPOS = {
    "rlinf_pi05_libero130_sft": "RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT",
    "rlinf_pi05_libero130_ppo": "RLinf/RLinf-Pi05-PPO-LIBERO-130",
}

for local_name, repo_id in REPOS.items():
    t0 = time.time()
    dst_dir = OUT_ROOT / local_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Downloading {repo_id} -> {dst_dir}", flush=True)
    # Copy config & processor JSONs from verified local pi05_libero_base (norm_stats will come from RLinf!)
    for cfg_file in ["config.json", "policy_preprocessor.json", "policy_postprocessor.json"]:
        src = BASE_TEMPLATE / cfg_file
        if src.exists() and not (dst_dir / cfg_file).exists():
            shutil.copy2(src, dst_dir / cfg_file)
    for fname, target_name in [
        ("physical-intelligence/libero/norm_stats.json", "norm_stats.json"),
        ("model.safetensors", "model.safetensors"),
    ]:
        p = hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(dst_dir), local_dir_use_symlinks=False)
        p_path = Path(p)
        dst_file = dst_dir / target_name
        if p_path.resolve() != dst_file.resolve():
            shutil.copy2(p_path, dst_file)
        print(f"  ready {dst_file} ({dst_file.stat().st_size / 1e9:.3f} GB) in {time.time() - t0:.1f}s", flush=True)

(OUT_ROOT / "DOWNLOAD_DONE").write_text("OK\n", encoding="utf-8")
print(f"[{time.strftime('%H:%M:%S')}] ALL DOWNLOADS COMPLETED.", flush=True)
