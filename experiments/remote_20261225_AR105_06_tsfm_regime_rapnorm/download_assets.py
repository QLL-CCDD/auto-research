"""Download open-weight TSFMs and public datasets into persistent zhr directory (AR105-06)."""
from __future__ import annotations

import os
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/qll/ar-exp/AR105-06/hf_cache")

from huggingface_hub import HfApi, snapshot_download

BASE = Path("/root/qll/ar-exp/AR105-06")
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _snap_with_retry(repo_id: str, **kwargs):
    endpoints = [
        os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        "https://huggingface.co",
        "https://hf-mirror.com",
    ]
    seen = []
    for ep in endpoints:
        if ep and ep not in seen:
            seen.append(ep)
    last_err = None
    for ep in seen:
        for attempt in range(1, 4):
            try:
                print(f"[DL] {repo_id} via {ep} (try {attempt}) ...", flush=True)
                return snapshot_download(repo_id=repo_id, endpoint=ep, **kwargs)
            except Exception as e:
                last_err = e
                print(f"[DL] Warn {repo_id} via {ep}: {type(e).__name__}: {str(e)[:160]}", flush=True)
                time.sleep(3 * attempt)
    raise last_err


def download_models():
    models = [
        "amazon/chronos-bolt-small",
        "amazon/chronos-t5-small",
        "google/timesfm-2.5-200m-pytorch",
    ]
    for repo_id in models:
        local_path = _snap_with_retry(repo_id=repo_id)
        print(f"[MODEL] Ready: {repo_id} -> {local_path}", flush=True)


def download_gifteval():
    # Direct known GiftEval subsets (Energy, Transport, Weather, Web/Cloud, Economics/M4)
    # Including natural high-shift & strong linear-trend subsets for audit #40 gates (e)/(f)
    patterns = [
        "ett2/15T/*",
        "ett2/H/*",
        "ett1/15T/*",
        "ett1/H/*",
        "electricity/H/*",
        "jena_weather/H/*",
        "LOOP_SEATTLE/H/*",
        "solar/H/*",
        "m4_hourly/*",
        "m4_daily/*",
        "m4_weekly/*",
        "covid_deaths/*",
        "us_births/*",
        "bizitobs_service/*",
        "bitbrains_fast_storage/5T/*",
    ]
    out = _snap_with_retry(
        repo_id="Salesforce/GiftEval",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(DATA_DIR / "gifteval"),
    )
    print(f"[GIFTEVAL] Ready at {out}", flush=True)
    for p in sorted((DATA_DIR / "gifteval").rglob("dataset_info.json")):
        print(f"  [SUBSET] {p.parent.relative_to(DATA_DIR / 'gifteval')}", flush=True)


def download_uci_bike():
    bike_dir = DATA_DIR / "uci_bike"
    bike_dir.mkdir(parents=True, exist_ok=True)
    hour_csv = bike_dir / "hour.csv"
    if hour_csv.exists() and hour_csv.stat().st_size > 100000:
        print(f"[BIKE] Already exists: {hour_csv}", flush=True)
        return
    zip_path = bike_dir / "bike.zip"
    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    print(f"[BIKE] Downloading {url} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bike_dir)
        print(f"[BIKE] Extracted to {bike_dir}: {[p.name for p in bike_dir.iterdir()]}", flush=True)
    except Exception as e:
        print(f"[BIKE] Direct UCI download failed ({e}); will transfer from g1 if needed.", flush=True)


if __name__ == "__main__":
    download_models()
    download_gifteval()
    download_uci_bike()
    print("[DONE] Asset download complete.", flush=True)
