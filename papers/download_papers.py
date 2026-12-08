#!/usr/bin/env python3
"""一键下载核心 RSS / CoRL / ICLR (2025-2026) 参考论文 PDF 到本地 papers/pdfs/ 目录。"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PAPERS = [
    ("2611.00283", "val_loss_predict_real_robot_2026", "Does Validation Loss Predict Real-Robot Success?"),
    ("2611.05838", "race_checkpoint_selection_2026", "RACE: Calibrated Cumulative Scoring for Rollout-Free Checkpoint Selection"),
    ("2506.15799", "dsrl_corl2025", "DSRL: Steering Your Diffusion Policy with Latent Space RL (CoRL 2025 Oral)"),
    ("2506.17811", "robomonkey_corl2025", "RoboMonkey: Scaling Test-Time Sampling and Verification for VLAs (CoRL 2025)"),
    ("2503.08558", "fail_detect_rss2025", "FAIL-Detect: Uncertainty-Aware Runtime Failure Detection (RSS 2025)"),
    ("2608.03052", "vla_proprioceptive_state_2026", "How Should Vision-Language-Action Models Use Proprioceptive State?"),
    ("2508.06426", "shortcut_learning_generalist_corl2025", "Shortcut Learning in Generalist Robot Policies (CoRL 2025)"),
    ("2503.02881", "reactive_diffusion_policy_rss2025", "Reactive Diffusion Policy (RSS 2025 Best Student Finalist)"),
    ("2501.09747", "fast_action_tokenization_rss2025", "FAST: Efficient Action Tokenization for VLAs (RSS 2025 Finalist)"),
    ("2506.07339", "real_time_chunking_2025", "Real-Time Execution of Action Chunking Flow Policies (RTC)"),
    ("2602.02481", "flow_policy_gradients_corl2026", "Flow Policy Gradients for Robot Control (CoRL 2026 Oral)"),
    ("2609.35454", "manifold_stable_flow_matching_2026", "Manifold-Stable Flow Matching"),
    ("2506.05064", "demospeedup_corl2025", "DemoSpeedup: Accelerating Visuomotor Policies via Entropy-Guided Acceleration (CoRL 2025 Oral)"),
    ("2506.05168", "fabrica_corl2025_best", "Fabrica: Dual-Arm Assembly via Integrated Planning and Learning (CoRL 2025 Best Paper)"),
    ("2505.22094", "reinflow_2025", "ReinFlow: Fine-tuning Flow Matching Policy with Online RL"),
    ("2509.01819", "maniflow_2025", "ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training"),
    ("2602.07322", "a2a_flow_rss2026", "Action-to-Action Flow Matching (RSS 2026)"),
]

OUT_DIR = pathlib.Path(__file__).resolve().parent / "pdfs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_one(arxiv_id: str, slug: str, title: str) -> dict:
    dest = OUT_DIR / f"{arxiv_id}_{slug}.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        return {"id": arxiv_id, "slug": slug, "title": title, "status": "cached", "bytes": dest.stat().st_size}
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (auto-research-fetcher)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) < 10_000 or not data.startswith(b"%PDF"):
            return {"id": arxiv_id, "slug": slug, "title": title, "status": "invalid_pdf", "bytes": len(data)}
        dest.write_bytes(data)
        return {"id": arxiv_id, "slug": slug, "title": title, "status": "downloaded", "bytes": len(data)}
    except Exception as exc:
        return {"id": arxiv_id, "slug": slug, "title": title, "status": f"error: {exc}", "bytes": 0}


def main() -> None:
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(fetch_one, *p) for p in PAPERS]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[{res['status']:11s}] {res['id']} {res['slug']} ({res['bytes'] // 1024} KB)")
    results.sort(key=lambda x: x["id"])
    (OUT_DIR.parent / "manifest.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for r in results if r["status"] in ("downloaded", "cached"))
    print(f"\nDone: {ok}/{len(results)} PDFs available locally in {OUT_DIR}")


if __name__ == "__main__":
    main()
