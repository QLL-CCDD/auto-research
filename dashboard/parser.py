"""Repository scanner & parser for Auto-Research Dashboard (strictly read-only)."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any
from urllib.request import ProxyHandler, build_opener

TZ_CST = timezone(timedelta(hours=8))
REPORT_TRANSIT_DIR = Path(r"C:\Users\33539\Desktop\Report-Transit")


def _fmt_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=TZ_CST).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _strip_md(text: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"[*`]+", "", s)
    s = re.sub(r"<br\s*/?>", " · ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def _parse_md_table(lines: list[str]) -> list[dict[str, str]]:
    """Parse a standard pipe-delimited markdown table into list of row dicts."""
    clean = [ln.strip() for ln in lines if ln.strip().startswith("|")]
    if len(clean) < 2:
        return []
    headers = [c.strip() for c in clean[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for ln in clean[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) < len(headers):
            cells += [""] * (len(headers) - len(cells))
        rows.append({headers[i]: cells[i] for i in range(len(headers))})
    return rows


def _extract_tables_under_heading(md: str, heading_pattern: str) -> list[dict[str, str]]:
    lines = md.splitlines()
    in_sec = False
    table_lines: list[str] = []
    started = False
    for ln in lines:
        if re.match(r"^#{1,4}\s+", ln):
            if in_sec and table_lines:
                break
            in_sec = bool(re.search(heading_pattern, ln))
            continue
        if in_sec:
            if ln.strip().startswith("|"):
                table_lines.append(ln)
                started = True
            elif started and not ln.strip():
                break
    return _parse_md_table(table_lines)


def _extract_arxiv_ids(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\b\d{4}\.\d{4,5}\b", text or "")))


# ---------------------------------------------------------------------------
# 1. Papers Library
# ---------------------------------------------------------------------------
def parse_papers(repo_root: Path) -> list[dict[str, Any]]:
    papers_dir = repo_root / "papers"
    meta_path = papers_dir / "metadata.json"
    index_path = papers_dir / "INDEX.md"
    pdfs_dir = papers_dir / "pdfs"
    zh_path = repo_root / "dashboard" / "paper_summaries_zh.json"

    zh_by_base: dict[str, dict[str, Any]] = {}
    if zh_path.exists():
        try:
            zh_by_base = json.loads(zh_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    meta_by_base: dict[str, dict[str, Any]] = {}
    if meta_path.exists():
        try:
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for item in raw_meta:
                full_id = str(item.get("id", ""))
                base_id = re.sub(r"v\d+$", "", full_id)
                meta_by_base[base_id] = item
        except Exception:
            pass

    index_md = _read_text(index_path)
    rows = _parse_md_table(
        [ln for ln in index_md.splitlines() if ln.strip().startswith("|")]
    )

    papers: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        raw_id = _strip_md(row.get("arXiv ID", ""))
        base_id = re.sub(r"v\d+$", "", raw_id)
        if not base_id or not re.match(r"^\d{4}\.\d{4,5}$", base_id):
            continue
        seen.add(base_id)
        meta = meta_by_base.get(base_id, {})
        venue = _strip_md(row.get("会议 / 年份", ""))
        title_idx = _strip_md(row.get("论文标题", ""))
        rel_note = row.get("核心痛点与本库关联", "").strip()
        local_rel = _strip_md(row.get("本地文件", ""))
        pdf_rel = f"papers/{local_rel}" if local_rel and not local_rel.startswith("papers/") else local_rel
        pdf_exists = bool(pdf_rel and (repo_root / pdf_rel).exists())
        if not pdf_exists and pdfs_dir.exists():
            matches = list(pdfs_dir.glob(f"{base_id}*.pdf"))
            if matches:
                pdf_rel = f"papers/pdfs/{matches[0].name}"
                pdf_exists = True

        linked_refs = list(dict.fromkeys(re.findall(r"\b(?:REF|VAL)-\d+\b", rel_note)))
        # Extract short alias like RACE, DSRL, RoboMonkey, FAST, RTC, etc.
        title_full = meta.get("title") or title_idx
        short_alias = ""
        m_alias = re.match(r"^([A-Za-z0-9\-]+)\s*:", title_full)
        if m_alias:
            short_alias = m_alias.group(1)
        elif "(" in title_idx and ")" in title_idx:
            m_p = re.search(r"\(([A-Za-z0-9\-]+)\)", title_idx)
            if m_p:
                short_alias = m_p.group(1)

        zh = zh_by_base.get(base_id, {})
        papers.append(
            {
                "arxiv_id": base_id,
                "version_id": meta.get("id", base_id),
                "title": title_full,
                "title_zh": zh.get("title_zh", ""),
                "short_zh": zh.get("short_zh", ""),
                "tldr": zh.get("tldr", ""),
                "zh_summary": {
                    "problem": zh.get("problem", ""),
                    "method": zh.get("method", ""),
                    "findings": zh.get("findings", ""),
                    "limitation": zh.get("limitation", ""),
                } if zh else None,
                "short_title": title_idx or title_full,
                "alias": short_alias,
                "venue": venue,
                "published": meta.get("published", ""),
                "authors": meta.get("authors", []),
                "abstract": meta.get("abstract", ""),
                "pain_point": _strip_md(rel_note),
                "pain_point_md": rel_note,
                "linked_ids": linked_refs,
                "pdf_path": pdf_rel if pdf_exists else "",
                "pdf_exists": pdf_exists,
                "arxiv_url": f"https://arxiv.org/abs/{base_id}",
            }
        )

    # Add any papers present in metadata.json but not in INDEX.md
    for base_id, meta in meta_by_base.items():
        if base_id in seen:
            continue
        matches = list(pdfs_dir.glob(f"{base_id}*.pdf")) if pdfs_dir.exists() else []
        pdf_rel = f"papers/pdfs/{matches[0].name}" if matches else ""
        zh = zh_by_base.get(base_id, {})
        papers.append(
            {
                "arxiv_id": base_id,
                "version_id": meta.get("id", base_id),
                "title": meta.get("title", base_id),
                "title_zh": zh.get("title_zh", ""),
                "short_zh": zh.get("short_zh", ""),
                "tldr": zh.get("tldr", ""),
                "zh_summary": {
                    "problem": zh.get("problem", ""),
                    "method": zh.get("method", ""),
                    "findings": zh.get("findings", ""),
                    "limitation": zh.get("limitation", ""),
                } if zh else None,
                "short_title": meta.get("title", base_id),
                "alias": "",
                "venue": meta.get("published", "")[:4],
                "published": meta.get("published", ""),
                "authors": meta.get("authors", []),
                "abstract": meta.get("abstract", ""),
                "pain_point": "",
                "pain_point_md": "",
                "linked_ids": [],
                "pdf_path": pdf_rel,
                "pdf_exists": bool(pdf_rel),
                "arxiv_url": f"https://arxiv.org/abs/{base_id}",
            }
        )
    return papers


def _match_papers_for_text(text: str, papers: list[dict[str, Any]], idea_id: str = "") -> list[dict[str, Any]]:
    """Match paper objects cited in text (via arXiv ID, alias, or explicit linked_ids)."""
    matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    low = (text or "").lower()
    explicit_arxiv = set(_extract_arxiv_ids(text))

    # Keyword map for well-known aliases in this repo
    alias_keywords: dict[str, list[str]] = {
        "2611.00283": ["2611.00283", "validation loss predict"],
        "2611.05838": ["2611.05838", "race"],
        "2506.15799": ["2506.15799", "dsrl"],
        "2506.17811": ["2506.17811", "robomonkey"],
        "2503.08558": ["2503.08558", "fail-detect", "fail detect"],
        "2608.03052": ["2608.03052", "proprioceptive state", "proprioceptive shortcut"],
        "2508.06426": ["2508.06426", "shortcut learning"],
        "2503.02881": ["2503.02881", "reactive diffusion", "rdp"],
        "2501.09747": ["2501.09747", "fast"],
        "2506.07339": ["2506.07339", "rtc", "real-time chunking", "real-time execution"],
        "2602.02481": ["2602.02481", "flow policy gradients"],
        "2609.35454": ["2609.35454", "manifold-stable"],
        "2506.05064": ["2506.05064", "demospeedup"],
        "2506.05168": ["2506.05168", "fabrica"],
        "2505.22094": ["2505.22094", "reinflow"],
        "2509.01819": ["2509.01819", "maniflow"],
        "2602.07322": ["2602.07322", "a2a"],
    }

    for p in papers:
        pid = p["arxiv_id"]
        hit = False
        if pid in explicit_arxiv:
            hit = True
        elif idea_id and idea_id in (p.get("linked_ids") or []):
            hit = True
        else:
            kws = alias_keywords.get(pid, [])
            if p.get("alias"):
                kws = kws + [p["alias"].lower()]
            for kw in kws:
                if len(kw) <= 3:
                    if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low):
                        hit = True
                        break
                elif kw in low:
                    hit = True
                    break
        if hit and pid not in seen_ids:
            seen_ids.add(pid)
            matched.append(
                {
                    "arxiv_id": pid,
                    "title": p["title"],
                    "title_zh": p.get("title_zh", ""),
                    "short_zh": p.get("short_zh", ""),
                    "tldr": p.get("tldr", ""),
                    "short_title": p["short_title"],
                    "venue": p["venue"],
                    "pdf_exists": p["pdf_exists"],
                    "pdf_path": p["pdf_path"],
                    "arxiv_url": p["arxiv_url"],
                }
            )
    return matched


# ---------------------------------------------------------------------------
# 2. Candidate Scores (docs/ideas/candidate_ideas.md)
# ---------------------------------------------------------------------------
def parse_candidate_scores(repo_root: Path) -> dict[str, dict[str, Any]]:
    path = repo_root / "docs" / "ideas" / "candidate_ideas.md"
    md = _read_text(path)
    if not md:
        return {}
    rows = _extract_tables_under_heading(md, r"综合打分总览")
    scores_by_ref: dict[str, dict[str, Any]] = {}

    # Mapping from Idea 01..06 in candidate_ideas.md to REF IDs
    idea_to_ref = {
        "Idea 01": "REF-01",
        "Idea 02": "REF-02",
        "Idea 03": "REF-03",
        "Idea 04": "REF-04",
        "Idea 05": "REF-05",
        "Idea 06": "REF-09",
    }

    def _to_int(val: str) -> int:
        m = re.search(r"\d+", _strip_md(val))
        return int(m.group(0)) if m else 0

    for row in rows:
        title_cell = _strip_md(row.get("编号与题眼", ""))
        m_id = re.search(r"(Idea\s*\d+)", title_cell)
        if not m_id:
            continue
        cid = re.sub(r"\s+", " ", m_id.group(1))
        ref_id = idea_to_ref.get(cid, "")
        entry = {
            "candidate_id": cid,
            "rank": _to_int(row.get("排名", "")),
            "title_summary": title_cell,
            "novelty": _to_int(row.get("陌生感/新意", "")),
            "plausibility": _to_int(row.get("问题合理性", "")),
            "ai_review_fit": _to_int(row.get("AI审稿友好度", "")),
            "pilot_speed": _to_int(row.get("Pilot速度", "")),
            "ceiling": _to_int(row.get("上限潜力", "")),
            "simplicity": _to_int(row.get("方法简洁度", "")),
            "total": _to_int(row.get("总分", "")),
            "priority": _strip_md(row.get("优先级", "")),
            "one_liner": "",
            "hypotheses": [],
        }
        if ref_id:
            scores_by_ref[ref_id] = entry

    # Extract one-liners and hypotheses for detailed sections (Idea 01, Idea 02)
    sections = re.split(r"(?m)^##\s+", md)
    for sec in sections:
        m_sec = re.search(r"\((Idea\s*\d+)\)", sec.splitlines()[0] if sec.splitlines() else "")
        if not m_sec:
            continue
        cid = re.sub(r"\s+", " ", m_sec.group(1))
        ref_id = idea_to_ref.get(cid, "")
        if ref_id not in scores_by_ref:
            continue
        m_one = re.search(r"一句话切口\s*\n+>\s*(.+)", sec)
        if m_one:
            scores_by_ref[ref_id]["one_liner"] = _strip_md(m_one.group(1))
        hyps = re.findall(r"(?m)^-\s+\*\*(H\d+[^*]*)\*\*[:：]\s*(.+)$", sec)
        scores_by_ref[ref_id]["hypotheses"] = [
            {"id": _strip_md(h[0]), "text": _strip_md(h[1])} for h in hyps
        ]

    return scores_by_ref


# ---------------------------------------------------------------------------
# 3. Reference Problem Pool (docs/pools/reference_problem_pool.md)
# ---------------------------------------------------------------------------
def parse_reference_pool(
    repo_root: Path,
    papers: list[dict[str, Any]],
    candidate_scores: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    path = repo_root / "docs" / "pools" / "reference_problem_pool.md"
    md = _read_text(path)
    if not md:
        return [], []

    rows = _extract_tables_under_heading(md, r"当前参考问题总览")
    # Parse detailed ### REF-xx sections
    details: dict[str, dict[str, str]] = {}
    for block in re.split(r"(?m)^###\s+", md)[1:]:
        lines = block.splitlines()
        head = lines[0].strip()
        m_id = re.match(r"^(REF-\d+)", head)
        if not m_id:
            continue
        ref_id = m_id.group(1)
        body = "\n".join(lines[1:])
        info = {"pain_source": "", "essence": "", "entry_point": "", "raw_md": f"### {block.strip()}"}
        for line in lines[1:]:
            m_b = re.match(r"^-\s+\*\*(.+?)\*\*[:：]\s*(.+)$", line.strip())
            if not m_b:
                continue
            k, v = m_b.group(1), m_b.group(2)
            if "来源" in k:
                info["pain_source"] = v
            elif "未解" in k or "本质" in k:
                info["essence"] = v
            elif "突破" in k or "切入" in k:
                info["entry_point"] = v
        details[ref_id] = info

    items: list[dict[str, Any]] = []
    for row in rows:
        ref_id = _strip_md(row.get("ID", ""))
        if not ref_id.startswith("REF-"):
            continue
        title = _strip_md(row.get("问题名称", ""))
        source_raw = row.get("来源顶会/触发点", "")
        source_clean = _strip_md(source_raw)
        novelty_angle = _strip_md(row.get("新意与审稿视角", ""))
        status = _strip_md(row.get("状态", ""))
        val_link = _strip_md(row.get("对应验证池", ""))
        det = details.get(ref_id, {})
        score_info = candidate_scores.get(ref_id)

        combined_text = f"{source_raw} {det.get('pain_source', '')} {det.get('essence', '')}"
        matched_papers = _match_papers_for_text(combined_text, papers, idea_id=ref_id)

        # Normalize status stage
        if "已晋级" in status:
            stage_code = "promoted"
        elif "高潜" in status:
            stage_code = "high_potential"
        elif "待深查新" in status or "待查新" in status:
            stage_code = "needs_novelty_check"
        else:
            stage_code = "reserve"

        items.append(
            {
                "id": ref_id,
                "pool": "reference",
                "title": title,
                "source_raw": source_clean,
                "novelty_angle": novelty_angle,
                "status_label": status,
                "stage_code": stage_code,
                "linked_val": val_link,
                "pain_source": _strip_md(det.get("pain_source", "")),
                "pain_source_md": det.get("pain_source", ""),
                "essence": _strip_md(det.get("essence", "")),
                "essence_md": det.get("essence", ""),
                "entry_point": _strip_md(det.get("entry_point", "")),
                "entry_point_md": det.get("entry_point", ""),
                "one_liner": (score_info or {}).get("one_liner", ""),
                "hypotheses": (score_info or {}).get("hypotheses", []),
                "scores": score_info,
                "papers": matched_papers,
                "source_file": "docs/pools/reference_problem_pool.md",
                "updated_at": _fmt_mtime(path),
            }
        )

    # Parse eliminated / red-ocean directions
    eliminated: list[str] = []
    m_elim = re.search(r"##\s+已排雷淘汰方向[\s\S]*$", md)
    if m_elim:
        for ln in m_elim.group(0).splitlines():
            if ln.strip().startswith("-"):
                eliminated.append(_strip_md(ln.strip().lstrip("- ")))

    return items, eliminated


# ---------------------------------------------------------------------------
# 4. Validation Pool & Stage 1/2 Deep Experiments
# ---------------------------------------------------------------------------
def _extract_exp01_charts(repo_root: Path) -> list[dict[str, Any]]:
    charts: list[dict[str, Any]] = []
    p2 = repo_root / "experiments" / "exp01_restoring_field_blindspot" / "results_stage2" / "metrics_stage2.json"
    if p2.exists():
        try:
            d = json.loads(p2.read_text(encoding="utf-8"))
            suites = d.get("suites", {})
            peg = suites.get("peg_6dof_shortcut24", {})
            # 1) Perturbed SR by architecture (6-DoF Shortcut)
            configs = peg.get("final_by_config", {})
            if configs:
                order = [
                    ("mlp_standard", "MLP 基线", "muted"),
                    ("mlp_ctrc_ours", "MLP + CTRC (Ours)", "teal"),
                    ("chunk_standard", "Chunk 基线", "muted"),
                    ("chunk_ctrc_ours", "Chunk + CTRC (Ours)", "teal"),
                    ("flow_standard", "Flow 基线", "muted"),
                    ("flow_ode_ctrc", "Flow ODE-CTRC", "gold"),
                    ("flow_vctrc_sep", "Flow v-CTRC (Ours)", "rust"),
                    ("mlp_iso_jac", "Iso-Jacobian (反例)", "danger"),
                ]
                bars = []
                for k, label, tone in order:
                    if k in configs:
                        v = configs[k].get("sr_perturbed_mean")
                        if v is not None:
                            bars.append({"label": label, "value": round(float(v) * 100, 1), "unit": "%", "tone": tone})
                if bars:
                    charts.append(
                        {
                            "id": "exp01_6dof_ctrc",
                            "title": "6-DoF 捷径扰动闭环成功率 (PertSR, 3 Seeds)",
                            "subtitle": "5 行离线 CTRC / v-CTRC 救活 MLP / Action-Chunk / OT Flow 三大架构",
                            "max": 100,
                            "bars": bars,
                        }
                    )
            # 2) Selection Top-1 SR on 6-DoF shortcut
            sel = peg.get("ranking_perturbed", {})
            if sel:
                sel_order = [
                    ("neg_jac_norm", "Iso-Jac Norm", "danger"),
                    ("neg_val_mse", "Val MSE", "muted"),
                    ("neg_omn", "OMN (ICLR'26)", "muted"),
                    ("race_exact", "Exact RACE", "gold"),
                    ("trs_step1", "TRS (Ours)", "teal"),
                    ("h_trs", "H-TRS (Ours)", "indigo"),
                ]
                bars = []
                for k, label, tone in sel_order:
                    if k in sel:
                        v = sel[k].get("top1_sr")
                        if v is not None:
                            bars.append({"label": label, "value": round(float(v) * 100, 1), "unit": "%", "tone": tone})
                if bars:
                    charts.append(
                        {
                            "id": "exp01_selection",
                            "title": "6-DoF 跨架构离线选模 Top-1 闭环成功率 (81 ckpts)",
                            "subtitle": "零仿真 TRS vs Exact RACE / OMN / Val MSE",
                            "max": 100,
                            "bars": bars,
                        }
                    )
        except Exception:
            pass

    p2b = repo_root / "experiments" / "exp01_restoring_field_blindspot" / "results_stage2" / "metrics_stage2b_ot_ablation.json"
    if p2b.exists():
        try:
            d = json.loads(p2b.read_text(encoding="utf-8"))
            summ = d.get("summary", {})
            peg = summ.get("peg_6dof_shortcut24", {})
            if peg:
                bars = []
                for k, label, tone in [
                    ("flow_vctrc_mid_naive", "Naive 中点差分 (破边界)", "danger"),
                    ("flow_standard", "Flow 基线", "muted"),
                    ("flow_vctrc_x1_ours", "(1-t) 修正中点", "gold"),
                    ("flow_vctrc_sep", "路径耦合 v-CTRC (Ours)", "rust"),
                ]:
                    if k in peg:
                        v = peg[k].get("sr_perturbed_mean")
                        if v is not None:
                            bars.append({"label": label, "value": round(float(v) * 100, 1), "unit": "%", "tone": tone})
                if bars:
                    charts.append(
                        {
                            "id": "exp01_ot_ablation",
                            "title": "Proposition 1 · OT 速度场中点恒等式三阶消融 (6-DoF 捷径)",
                            "subtitle": "从 0.0% → 35.4% → 77.9% 印证无偏全时间等权梯度理论",
                            "max": 100,
                            "bars": bars,
                        }
                    )
        except Exception:
            pass
    return charts


def _extract_exp02_charts(repo_root: Path) -> list[dict[str, Any]]:
    charts: list[dict[str, Any]] = []
    p = repo_root / "experiments" / "exp02_latent_bottleneck_collapse" / "results_stage2" / "metrics_stage2b_calibrated.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            tts = d.get("noisy_verifier_tts", {})
            if tts:
                bars = []
                for sigma_key in ["0.0", "0.35", "0.7", "1.1"]:
                    entry = tts.get(f"v_noise_{sigma_key}") or tts.get(sigma_key)
                    if not isinstance(entry, dict):
                        continue
                    for m_key, tag, tone in [
                        ("best_of_n", "Best-of-64", "danger"),
                        ("iso_action_noise", "Iso-Noise", "muted"),
                        ("nscs_spatial_ours", "NSCS (Ours)", "teal"),
                    ]:
                        if m_key in entry and isinstance(entry[m_key], dict):
                            sr = entry[m_key].get("sr_mean")
                            if sr is not None:
                                bars.append(
                                    {
                                        "label": f"σ={sigma_key} · {tag}",
                                        "value": round(float(sr) * 100, 1),
                                        "unit": "%",
                                        "tone": tone,
                                    }
                                )
                if bars:
                    charts.append(
                        {
                            "id": "exp02_tts",
                            "title": "带噪不完美 Verifier 测试时缩放成功率 (N=64, 3 Seeds)",
                            "subtitle": "全 4 档噪声下 NSCS 全面击败 Iso-Noise 与 Best-of-64 (0%)",
                            "max": 100,
                            "bars": bars,
                        }
                    )

            rl = d.get("online_rl_adaptation", {})
            if rl:
                bars = []
                for k, label, tone in [
                    ("dsrl_bounded", "DSRL Bounded (Final)", "danger"),
                    ("dsrl_unbounded", "DSRL Unbounded (Final)", "danger"),
                    ("action_residual_rl", "ResiP 全空间残差 (0%双模态)", "gold"),
                    ("nscs_rl_ours", "NSCS-RL Ours (49.2%双模态)", "teal"),
                ]:
                    if k in rl and isinstance(rl[k], dict):
                        val = rl[k].get("final_sr_mean")
                        if val is not None:
                            bars.append({"label": label, "value": round(float(val) * 100, 1), "unit": "%", "tone": tone})
                if bars:
                    charts.append(
                        {
                            "id": "exp02_rl",
                            "title": "无 Oracle 真实在线 PPO 微调最终成功率 (Iter 90, 3 Seeds)",
                            "subtitle": "DSRL 锁死 0%；NSCS-RL 10 轮达 89.8% 且 100% 保留双模态先验",
                            "max": 100,
                            "bars": bars,
                        }
                    )
        except Exception:
            pass
    return charts


def parse_validation_pool(repo_root: Path, papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = repo_root / "docs" / "pools" / "validation_problem_pool.md"
    md = _read_text(path)
    if not md:
        return []

    rows = _extract_tables_under_heading(md, r"活跃推进看板")
    # Parse detailed cards ## VAL-xx ...
    card_blocks: dict[str, str] = {}
    for block in re.split(r"(?m)^##\s+", md)[1:]:
        head = block.splitlines()[0].strip() if block.splitlines() else ""
        m = re.match(r"^(VAL-\d+)", head)
        if m:
            card_blocks[m.group(1)] = f"## {block.strip()}"

    exp_dir_map = {
        "VAL-01": "experiments/exp01_restoring_field_blindspot",
        "VAL-02": "experiments/exp02_latent_bottleneck_collapse",
    }

    items: list[dict[str, Any]] = []
    for row in rows:
        val_id = _strip_md(row.get("验证ID", ""))
        if not val_id.startswith("VAL-"):
            continue
        source_ref = _strip_md(row.get("来源", ""))
        title = _strip_md(row.get("课题名称", ""))
        status_raw = _strip_md(row.get("当前状态", ""))
        highlights = _strip_md(row.get("Stage 2 核心实测亮点（`4090-A`, 3 seeds）", "") or next((v for k, v in row.items() if "亮点" in k), ""))
        priority = _strip_md(row.get("Stage 3 推荐优先级", ""))
        card_md = card_blocks.get(val_id, "")

        # Determine gate progress (G0..G3)
        gates = {"G0": True, "G1": False, "G2": False, "G3": False}
        if "SCALING_TO_BENCHMARK" in status_raw or "G2" in status_raw:
            gates["G1"] = True
            gates["G2"] = True
        elif "INTERVENTION_VERIFIED" in status_raw:
            gates["G1"] = True
            gates["G2"] = True
        elif "PHENOMENON_VERIFIED" in status_raw or "G1" in status_raw:
            gates["G1"] = True

        # Extract target venue & anchor from card_md
        m_venue = re.search(r"目标会议\s*/\s*定位\*\*[:：]\s*(.+)", card_md)
        m_anchor = re.search(r"原文锚点\*\*[:：]\s*(.+)", card_md)

        # Scan corresponding experiment directory
        exp_rel = exp_dir_map.get(val_id, "")
        exp_dir = repo_root / exp_rel if exp_rel else None
        reports: list[dict[str, Any]] = []
        assets: list[dict[str, Any]] = []
        if exp_dir and exp_dir.exists():
            stage_candidates = [
                ("Stage 4a 真视觉 84x84 RGB + 真外力 Pilot (Can, 3 Seeds, 零 object-state)", "results_stage3/summary_stage4_visuomotor_colab.md"),
                ("Stage 4b 真视觉 84x84 RGB + EEF/物体真外力 5-Seed 主表 (Can, L40S)", "results_stage3/summary_stage4_visuomotor_can_5seeds.md"),
                ("Stage 3b 5-Seed 强显著性主表 (H_obs=2, 37,440 回合)", "results_stage3/summary_stage3b_5seeds.md"),
                ("Stage 3b H_obs=1 纯马尔可夫 5-Seed 强显著性主表 (Can/Square, 24,960 回合)", "results_stage3/summary_stage3b_h1_5seeds.md"),
                ("Stage 3b 100-Demo 中等数据 3-Task×3-Seed 缩放表 (22,464 回合)", "results_stage3/summary_stage3b_d100_3seeds.md"),
                ("Stage 3b H_obs=1 纯马尔可夫 3-Task×3-Seed 真 3D 主表 (22,464 回合)", "results_stage3/summary_stage3b_h1_3seeds.md"),
                ("Stage 3b H_obs=2 完整 3-Task×3-Seed 真 3D 主表 (22,464 回合)", "results_stage3/summary_stage3b_3seeds.md"),
                ("Stage 3b 50-Demo 低数据 3-Task×3-Seed 缩放表 (22,464 回合)", "results_stage3/summary_stage3b_d50_3seeds.md"),
                ("Stage 3c 超参灵敏度消融 (Can, 3 seeds)", "results_stage3/summary_stage3_sensitivity.md"),
                ("Stage 3c 噪声与冻结64D表征挖掘鲁棒性 (Can, 3 seeds)", "results_stage3/summary_stage3_repr_robust.md"),
                ("Stage 3b 真 3D SAC (Square v2, 3 seeds)", "results_stage3/summary_sac_square_v2_3d.md"),
                ("Stage 3b 真 3D SAC (Can v2, 3 seeds)", "results_stage3/summary_sac_can_v2_3d.md"),
                ("Stage 3 3D 基准实验报告", "results_stage3/summary_stage3.md"),
                ("Stage 2 深度实验报告", "results_stage2/summary_stage2.md"),
                ("Stage 1 先导 Pilot 报告", "results/summary.md"),
            ]
            for stage_label, sub in stage_candidates:
                rp = exp_dir / sub
                if rp.exists():
                    reports.append(
                        {
                            "label": stage_label,
                            "path": f"{exp_rel}/{sub}",
                            "updated_at": _fmt_mtime(rp),
                            "content": _read_text(rp),
                        }
                    )
            for p in sorted(exp_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    rel = p.relative_to(repo_root).as_posix()
                    assets.append(
                        {
                            "name": p.name,
                            "path": rel,
                            "ext": p.suffix.lower(),
                            "size_kb": round(p.stat().st_size / 1024, 1),
                            "updated_at": _fmt_mtime(p),
                        }
                    )

        charts = _extract_exp01_charts(repo_root) if val_id == "VAL-01" else (_extract_exp02_charts(repo_root) if val_id == "VAL-02" else [])
        matched_papers = _match_papers_for_text(f"{title} {card_md}", papers, idea_id=val_id)

        items.append(
            {
                "id": val_id,
                "pool": "validation",
                "source_ref": source_ref,
                "title": title,
                "status_label": status_raw,
                "stage_code": "scaling" if "SCALING_TO_BENCHMARK" in status_raw else ("stopped" if "STOPPED" in status_raw else "running"),
                "gates": gates,
                "highlights": highlights,
                "priority_note": priority,
                "target_venue": _strip_md(m_venue.group(1)) if m_venue else "",
                "paper_anchor": _strip_md(m_anchor.group(1)) if m_anchor else "",
                "card_md": card_md,
                "papers": matched_papers,
                "exp_dir": exp_rel,
                "reports": reports,
                "charts": charts,
                "assets": assets,
                "updated_at": _fmt_mtime(path),
            }
        )
    return items


# ---------------------------------------------------------------------------
# 5. VLA AutoResearch Tracks (docs/FOUR_TRACKS_DASHBOARD.md + ideas/idea*)
# ---------------------------------------------------------------------------
def _extract_vla_charts(idea_dir: Path, idea_key: str) -> list[dict[str, Any]]:
    charts: list[dict[str, Any]] = []
    if idea_key == "idea02_adartc":
        charts.append(
            {
                "id": "idea02_fair_online_d_240",
                "title": "L40S FP32 公平 Online-d PI-RTC 全 4/4 LIBERO 套件等权成功率 (n=240, starv=0)",
                "subtitle": "SAC 绿灯封版口径 (commit 77d7f31)：20Hz 72.1% vs PI-RTC 30.8% (+41.3 pp, p=1.08e-22) & Vanilla 62.1% (+10.0 pp)；10Hz 79.2% vs PI-RTC 60.4% & Vanilla 72.1%",
                "max": 100,
                "bars": [
                    {"label": "20Hz · Ours (Ada-RTC)", "value": 72.1, "unit": "%", "tone": "teal"},
                    {"label": "20Hz · Vanilla Async", "value": 62.1, "unit": "%", "tone": "muted"},
                    {"label": "20Hz · Fair Online-d PI-RTC", "value": 30.8, "unit": "%", "tone": "danger"},
                    {"label": "10Hz · Ours (Ada-RTC)", "value": 79.2, "unit": "%", "tone": "indigo"},
                    {"label": "10Hz · Vanilla Async", "value": 72.1, "unit": "%", "tone": "muted"},
                    {"label": "10Hz · Fair Online-d PI-RTC", "value": 60.4, "unit": "%", "tone": "gold"},
                ],
            }
        )
    elif idea_key == "idea03_tvscp":
        p = idea_dir / "results_v2" / "grand_slam_4suites_stats.json"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                pooled = d.get("online_pooled_160", {})
                if isinstance(pooled, dict) and pooled:
                    bars = []
                    for k, lbl, tone in [
                        ("always_bon", "Always-BoN (1.93× 算力上界)", "indigo"),
                        ("twotier_a05_g30", "Two-Tier TV-SCP (Ours, -63.8% BoN)", "teal"),
                        ("curv_bon_g30", "Tier-1 Curv-BoN", "muted"),
                        ("vanilla", "Vanilla", "muted"),
                        ("earlystop_a05", "0ms Early-Stop (实测误杀12.39%)", "gold"),
                        ("static_rec_a10", "Static Frame-CP (反例)", "danger"),
                    ]:
                        if k in pooled and isinstance(pooled[k], dict):
                            sr = pooled[k].get("sr_pct") or pooled[k].get("sr")
                            if sr is not None:
                                val = float(sr) * 100 if float(sr) <= 1.0 else float(sr)
                                bars.append({"label": lbl, "value": round(val, 2), "unit": "%", "tone": tone})
                    if bars:
                        charts.append(
                            {
                                "id": "idea03_online_160",
                                "title": "⚠️ L3 待返工 · SmolVLA 4/4 闭环成功率 (n=160)",
                                "subtitle": "SAC 实查：Two-Tier 74.38% vs Vanilla 70.62% 仅 +3.75 pp (p=0.3915 n.s.)；π0.5 90.0% < Vanilla 92.5%，Flow-Only AUROC=0.2214 反向",
                                "max": 100,
                                "bars": bars,
                            }
                        )
            except Exception:
                pass
    elif idea_key == "idea05_proprio_heal":
        # Live aggregation from pilot JSONs!
        smol_p = idea_dir / "results" / "pilot_smolvla_spatial.json"
        pi_p = idea_dir / "results" / "pilot_pi05_spatial.json"
        mode_labels = [
            ("clean", "Clean (无偏置)"),
            ("pos_4cm", "位置 +4cm"),
            ("pos_8cm", "位置 +8cm"),
            ("pos_z4cm", "Z轴 +4cm"),
            ("rot_20deg", "旋转 20°"),
            ("grip_open", "夹爪恒开"),
            ("grip_closed", "夹爪恒闭"),
            ("state_zero", "状态归零"),
        ]
        for path, name, tone_clean, tone_pert in [
            (smol_p, "SmolVLA (0.45B 连续状态投影)", "teal", "rust"),
            (pi_p, "π0.5 (3.3B 文本 State Token)", "indigo", "teal"),
        ]:
            if path.exists():
                try:
                    d = json.loads(path.read_text(encoding="utf-8"))
                    modes = d.get("modes", {})
                    bars = []
                    for mk, mlbl in mode_labels:
                        if mk in modes:
                            sr = float(modes[mk].get("sr_pct", 0.0))
                            curv = modes[mk].get("mean_curv")
                            suffix = f" (curv {curv:.3f})" if curv is not None else ""
                            tone = tone_clean if mk == "clean" else ("danger" if sr < 10 else tone_pert)
                            bars.append({"label": f"{mlbl}{suffix}", "value": round(sr, 2), "unit": "%", "tone": tone})
                    if bars:
                        charts.append(
                            {
                                "id": f"idea05_{path.stem}",
                                "title": f"Idea 05 实时 Pilot · {name} × 8 种物理本体偏置 (LIBERO-Spatial, 240 eps)",
                                "subtitle": "保持双视角 RGB 100% 干净，仅注入本体状态偏置的实测闭环成功率",
                                "max": 100,
                                "bars": bars,
                            }
                        )
                except Exception:
                    pass
    return charts


def _build_idea05_live_summary(idea_dir: Path) -> str:
    """Synthesize a live Markdown summary if SUMMARY.md does not exist yet."""
    smol_p = idea_dir / "results" / "pilot_smolvla_spatial.json"
    pi_p = idea_dir / "results" / "pilot_pi05_spatial.json"
    if not smol_p.exists() and not pi_p.exists():
        return ""
    lines = [
        "# Idea 05：Proprio-Heal 双基座本体-视觉冲突先导 Pilot 实时聚合报告",
        "",
        "> *本报告由前端后端实时解析 `ideas/idea05_proprio_heal/results/pilot_*.json` 自动生成（480 eps，每基座 8 种模式 × 30 eps，RGB 100% 干净）。*",
        "",
        "| 本体偏置模式 | SmolVLA SR (%) | SmolVLA Curv | π0.5 SR (%) | π0.5 Curv | 跨基座差值 (π0.5 - SmolVLA) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    smol_m = json.loads(smol_p.read_text(encoding="utf-8")).get("modes", {}) if smol_p.exists() else {}
    pi_m = json.loads(pi_p.read_text(encoding="utf-8")).get("modes", {}) if pi_p.exists() else {}
    all_keys = list(dict.fromkeys(list(smol_m.keys()) + list(pi_m.keys())))
    for k in all_keys:
        sm = smol_m.get(k, {})
        pm = pi_m.get(k, {})
        ssr = sm.get("sr_pct")
        psr = pm.get("sr_pct")
        sc = sm.get("mean_curv")
        pc = pm.get("mean_curv")
        diff = f"{psr - ssr:+.2f} pp" if (ssr is not None and psr is not None) else "—"
        lines.append(
            f"| `{k}` | {f'{ssr:.2f}%' if ssr is not None else '—'} | {f'{sc:.4f}' if sc is not None else '—'} | "
            f"{f'{psr:.2f}%' if psr is not None else '—'} | {f'{pc:.4f}' if pc is not None else '—'} | **{diff}** |"
        )
    if smol_m and pi_m:
        pert_keys = [k for k in all_keys if k != "clean"]
        sm_clean = smol_m.get("clean", {}).get("sr_pct", 0.0)
        pi_clean = pi_m.get("clean", {}).get("sr_pct", 0.0)
        sm_pert = sum(smol_m[k]["sr_pct"] for k in pert_keys if k in smol_m) / max(1, len(pert_keys))
        pi_pert = sum(pi_m[k]["sr_pct"] for k in pert_keys if k in pi_m) / max(1, len(pert_keys))
        lines += [
            "",
            "## 核心实测发现（自动核算）",
            f"- **SmolVLA (0.45B 连续状态投影)**：`Clean {sm_clean:.2f}%` → 7 档本体偏置均值 **`{sm_pert:.2f}%`（暴跌 `{sm_pert - sm_clean:+.2f} pp`）**，其中 `pos_8cm` / `grip_open` / `grip_closed` 均归零 `0.0%`，`state_zero` 崩至 `3.33%` 且流曲率飙升至 `0.3636`。",
            f"- **`π0.5` (3.3B 文本 `State:` Token)**：`Clean {pi_clean:.2f}%` → 7 档本体偏置均值 **`{pi_pert:.2f}%`（反涨 `{pi_pert - pi_clean:+.2f} pp`）**，全 7 档均保持 `93.33%–100.00%`，展现出强烈的架构依赖分化现象！",
        ]
    return "\n".join(lines)


def parse_vla_tracks(repo_root: Path, papers: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dash_path = repo_root / "docs" / "FOUR_TRACKS_DASHBOARD.md"
    dash_md = _read_text(dash_path)

    # 1) Submission roadmap waves
    roadmap_rows = _extract_tables_under_heading(dash_md, r"顶会投稿接力路线图")
    roadmap = [
        {
            "wave": _strip_md(r.get("波次", "")),
            "venue": _strip_md(r.get("目标会议", "")),
            "deadline": _strip_md(r.get("截稿节点", "")),
            "status_md": r.get("主攻方向与当前状态", ""),
            "status_text": _strip_md(r.get("主攻方向与当前状态", "")),
        }
        for r in roadmap_rows
    ]

    # 2) Five tracks table
    track_rows = _extract_tables_under_heading(dash_md, r"五条 VLA 方向全景战绩与算力台账")
    row_by_num: dict[str, dict[str, str]] = {}
    num_map = {"①": "01", "②": "02", "③": "03", "④": "04", "⑤": "05", "⑥": "06", "⑦": "07"}
    for r in track_rows:
        col0 = r.get("方向", "")
        m_num = re.search(r"Idea\s*([①②③④⑤⑥⑦]|\d+)", col0)
        if m_num:
            raw_n = m_num.group(1)
            norm_n = num_map.get(raw_n, raw_n.zfill(2))
            row_by_num[norm_n] = r

    # 3) Scan Report-Transit HTML files
    transit_htmls: dict[str, str] = {}
    if REPORT_TRANSIT_DIR.exists():
        for hp in REPORT_TRANSIT_DIR.glob("autoresearch-*.html"):
            m = re.search(r"idea(\d{2})", hp.name.lower())
            if m:
                transit_htmls[m.group(1)] = str(hp)

    # 4) Scan ideas/idea* directories dynamically
    ideas_root = repo_root / "ideas"
    tracks: list[dict[str, Any]] = []
    if ideas_root.exists():
        for d in sorted(ideas_root.iterdir()):
            if not d.is_dir() or not d.name.startswith("idea"):
                continue
            m_n = re.match(r"idea(\d+)", d.name)
            num = m_n.group(1).zfill(2) if m_n else d.name
            vla_id = f"VLA-{num}"
            trow = row_by_num.get(num, {})

            name_raw = _strip_md(trow.get("方向", d.name))
            grade = _strip_md(trow.get("最终定级", ""))
            cost = _strip_md(trow.get("实际算力与经费（4090 ¥1.38/h 口径）", "") or next((v for k, v in trow.items() if "算力" in k), ""))
            highlights = _strip_md(trow.get("最新核实硬实测战绩", ""))
            html_hint = _strip_md(trow.get("监控 HTML（`Report-Transit`）", "") or next((v for k, v in trow.items() if "HTML" in k), ""))

            # Normalize stage code
            if "封箱" in grade or "Ready" in grade:
                stage_code = "sealed"
            elif "止损" in grade or "结题" in grade:
                stage_code = "stopped"
            elif "Pilot" in grade or "探索" in grade or not grade:
                stage_code = "pilot"
            else:
                stage_code = "active"

            # Summary report(s)
            reports: list[dict[str, Any]] = []
            summary_p = d / "SUMMARY.md"
            if summary_p.exists():
                reports.append(
                    {
                        "label": "核心实验归档报告 (SUMMARY.md)",
                        "path": summary_p.relative_to(repo_root).as_posix(),
                        "updated_at": _fmt_mtime(summary_p),
                        "content": _read_text(summary_p),
                    }
                )
            else:
                # Auto-generate live summary for idea05 or any new pilot dir
                live_md = _build_idea05_live_summary(d) if d.name == "idea05_proprio_heal" else ""
                if live_md:
                    reports.append(
                        {
                            "label": "实时 Pilot JSON 自动聚合报告",
                            "path": f"ideas/{d.name}/results/",
                            "updated_at": _fmt_mtime(d / "results"),
                            "content": live_md,
                        }
                    )

            for outline in sorted(d.glob("*OUTLINE*.md")):
                reports.append(
                    {
                        "label": f"投稿大纲 ({outline.name})",
                        "path": outline.relative_to(repo_root).as_posix(),
                        "updated_at": _fmt_mtime(outline),
                        "content": _read_text(outline),
                    }
                )

            # Manuscript & Figures
            figures: list[dict[str, Any]] = []
            manuscripts: list[dict[str, Any]] = []
            for mdir in sorted(d.glob("manuscript_*")):
                if mdir.is_dir():
                    tex_main = mdir / "main.tex"
                    if tex_main.exists():
                        manuscripts.append(
                            {
                                "dir": mdir.name,
                                "main_tex": tex_main.relative_to(repo_root).as_posix(),
                                "size_kb": round(tex_main.stat().st_size / 1024, 1),
                                "updated_at": _fmt_mtime(tex_main),
                            }
                        )
                    fig_dir = mdir / "figures"
                    if fig_dir.exists():
                        for fp in sorted(fig_dir.glob("*.png")):
                            figures.append(
                                {
                                    "name": fp.name,
                                    "path": fp.relative_to(repo_root).as_posix(),
                                    "pdf_path": fp.with_suffix(".pdf").relative_to(repo_root).as_posix()
                                    if fp.with_suffix(".pdf").exists()
                                    else "",
                                    "size_kb": round(fp.stat().st_size / 1024, 1),
                                }
                            )

            # Result JSON count & latest file timestamp
            json_files = [p for p in d.rglob("*.json") if "__pycache__" not in p.parts]
            latest_ts = max((p.stat().st_mtime for p in d.rglob("*") if p.is_file()), default=0)
            updated_at = datetime.fromtimestamp(latest_ts, tz=TZ_CST).strftime("%Y-%m-%d %H:%M") if latest_ts else ""

            assets: list[dict[str, Any]] = []
            for p in sorted(d.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    assets.append(
                        {
                            "name": p.name,
                            "path": p.relative_to(repo_root).as_posix(),
                            "ext": p.suffix.lower(),
                            "size_kb": round(p.stat().st_size / 1024, 1),
                            "updated_at": _fmt_mtime(p),
                        }
                    )

            charts = _extract_vla_charts(d, d.name)
            matched_papers = _match_papers_for_text(f"{name_raw} {highlights} {reports[0]['content'][:1200] if reports else ''}", papers)

            # Override Idea 05 live highlights ONLY if SUMMARY.md does not exist yet
            if d.name == "idea05_proprio_heal" and not summary_p.exists() and (d / "results" / "pilot_pi05_spatial.json").exists():
                highlights = "480 eps 双基座先导 Pilot 已完成归档：SmolVLA 本体偏置均值暴跌 -32.4 pp (p=1.7×10⁻¹³, pos_8cm/grip 归零 0%) vs π0.5 反涨 +5.2 pp (93.3%–100%)，强架构分化现象已打穿！"
                grade = "🔬 Pilot 480 eps 已出结果（待定级 / 审阅 Go-NoGo）"

            tracks.append(
                {
                    "id": vla_id,
                    "pool": "vla_track",
                    "dir_name": d.name,
                    "title": name_raw,
                    "status_label": grade or "进行中",
                    "stage_code": stage_code,
                    "highlights": highlights,
                    "cost": cost,
                    "json_count": len(json_files),
                    "figures": figures,
                    "manuscripts": manuscripts,
                    "reports": reports,
                    "charts": charts,
                    "assets": assets,
                    "papers": matched_papers,
                    "transit_html": transit_htmls.get(num, ""),
                    "transit_html_name": Path(transit_htmls[num]).name if num in transit_htmls else html_hint,
                    "updated_at": updated_at,
                }
            )

    # Sort VLA tracks: sealed -> pilot -> active -> stopped, then id
    order_rank = {"sealed": 0, "pilot": 1, "active": 2, "stopped": 3}
    tracks.sort(key=lambda x: (order_rank.get(x["stage_code"], 9), x["id"]))
    return tracks, roadmap


# ---------------------------------------------------------------------------
# 6. Public Docs & Git Activity & External Services
# ---------------------------------------------------------------------------
def parse_falsification_lessons(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "docs" / "FALSIFICATION_LESSONS.md"
    md = _read_text(path)
    if not md:
        return {"items": [], "checklist": [], "by_target": {}, "updated_at": ""}

    rows = _extract_tables_under_heading(md, r"已证伪课题与误判核心总览表")
    items: list[dict[str, Any]] = []
    by_target: dict[str, list[dict[str, Any]]] = {}
    seen_fids: set[str] = set()

    def _link_targets(linked_str: str, entry: dict[str, Any]) -> None:
        if not linked_str:
            return
        for tok in re.findall(r"\b(?:VLA|VAL|WILD|BENCH|Bench|RUA|FRONTIER|W2|CA|BD|NV\d|REF)-\d+[A-Za-z0-9_-]*\b", linked_str):
            norm_tok = tok.upper()
            if norm_tok.startswith("BENCH0"):
                norm_tok = "BENCH-" + norm_tok[5:]
            by_target.setdefault(norm_tok, []).append(entry)
        by_target.setdefault(linked_str, []).append(entry)

    for r in rows:
        fid = _strip_md(r.get("档案ID", ""))
        if not fid:
            continue
        seen_fids.add(fid.upper())
        linked = _strip_md(r.get("关联ID", ""))
        entry = {
            "id": fid,
            "linked_id": linked,
            "title": _strip_md(r.get("课题 / 方案名称", "")),
            "level": _strip_md(r.get("证伪级别", "")),
            "evidence": _strip_md(r.get("实测证伪铁证", "")),
            "misjudgment_core": _strip_md(r.get("误判核心（一句话）", "")),
            "prevention_rule": _strip_md(r.get("未来防重犯铁律", "")),
        }
        items.append(entry)
        _link_targets(linked, entry)

    # Also capture detailed Section 二 headings (e.g. FALS-08, FALS-37+) if absent from summary table
    for block in re.split(r"(?m)^###\s+", md)[1:]:
        lines = block.splitlines()
        head = lines[0].strip() if lines else ""
        m_f = re.match(r"^(FALS-\d+)\s*(?:\[([^\]]+)\])?\s*[：:]\s*(.+)$", head, flags=re.IGNORECASE)
        if not m_f:
            continue
        fid = m_f.group(1).upper()
        if fid in seen_fids:
            continue
        seen_fids.add(fid)
        linked = _strip_md(m_f.group(2) or "")
        title = _strip_md(m_f.group(3) or "")
        level, evidence, misj, prev = "⛔ 深度复盘归档", "", "", ""
        cur = ""
        for ln in lines[1:]:
            s = ln.strip()
            if s.startswith("---"):
                break
            m_b = re.match(r"^-\s+\*\*(.+?)\*\*[:：]\s*(.*)$", s)
            if m_b:
                k, v = m_b.group(1), _strip_md(m_b.group(2))
                if "关联" in k and v and not linked:
                    linked = v
                    cur = ""
                elif "状态" in k or "终裁" in k:
                    cur = "level"
                    if v:
                        level = v[:80]
                elif "铁证" in k or "审计归档" in k:
                    cur = "evidence"
                    if v:
                        evidence = (evidence + " " + v).strip()
                elif "误判" in k or "终裁全景" in k:
                    cur = "misj"
                    if v:
                        misj = (misj + " " + v).strip()
                elif "铁律" in k:
                    cur = "prev"
                    if v:
                        prev = (prev + " " + v).strip()
                else:
                    cur = ""
            elif cur and (s.startswith("-") or re.match(r"^\d+\.", s)):
                sub = _strip_md(re.sub(r"^(?:-\s*|\d+\.\s*)", "", s))
                if cur == "evidence":
                    evidence = (evidence + " " + sub).strip()
                elif cur == "misj":
                    misj = (misj + " " + sub).strip()
                elif cur == "prev":
                    prev = (prev + " " + sub).strip()
        entry = {
            "id": fid,
            "linked_id": linked,
            "title": title,
            "level": level,
            "evidence": evidence[:420] or "详见完整复盘档案",
            "misjudgment_core": misj[:360] or title,
            "prevention_rule": prev[:360] or "详见 FALSIFICATION_LESSONS.md 对应条款",
        }
        items.append(entry)
        _link_targets(linked, entry)

    def _fals_num(it: dict[str, Any]) -> int:
        m_n = re.search(r"(\d+)", str(it.get("id") or ""))
        return int(m_n.group(1)) if m_n else 0

    items.sort(key=_fals_num, reverse=True)

    # Parse 5-item Pre-Flight checklist
    checklist: list[str] = []
    m_chk = re.search(r"##\s+三、.*?\n([\s\S]*)$", md)
    if m_chk:
        for ln in m_chk.group(1).splitlines():
            m_it = re.match(r"^\d+\.\s+(.+)$", ln.strip())
            if m_it:
                checklist.append(m_it.group(1).strip())

    return {
        "items": items,
        "checklist": checklist,
        "by_target": by_target,
        "updated_at": _fmt_mtime(path),
        "path": "docs/FALSIFICATION_LESSONS.md",
    }


def parse_contrarian_pool(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = repo_root / "docs" / "IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md"
    md = _read_text(path)
    if not md:
        return [], []

    # 1) Secondary novelty re-evaluation table
    re_rows = _extract_tables_under_heading(md, r"二次查新与改判")
    rejudgments = [
        {
            "target": _strip_md(r.get("原条目", "")),
            "recent_papers": _strip_md(r.get("2025–2026 最新近似文献（已核查）", "")),
            "verdict": _strip_md(r.get("原判断 → **最新改判**", "") or next((v for k, v in r.items() if "改判" in k), "")),
            "rationale": _strip_md(r.get("改判依据与发散参考路径", "")),
        }
        for r in re_rows
        if _strip_md(r.get("原条目", ""))
    ]

    # 2) Contrarian WILD-xx summary table + detailed blocks
    wild_rows = _extract_tables_under_heading(md, r"剑走偏锋 / 反共识备选池")
    details: dict[str, dict[str, str]] = {}
    for block in re.split(r"(?m)^###\s+", md)[1:]:
        lines = block.splitlines()
        head = lines[0].strip() if lines else ""
        m_id = re.match(r"^(WILD-\d+)", head)
        if not m_id:
            continue
        wid = m_id.group(1)
        info = {
            "plain_idea": "",
            "tradeoff_axis": "",
            "provenance": "",
            "novelty_check": "",
            "reviewer_appeal": "",
            "pilot_design": "",
            "raw_md": f"### {block.strip()}",
        }
        cur_field = ""
        for ln in lines[1:]:
            s = ln.strip()
            m_top = re.match(r"^-\s+\*\*(.+?)\*\*[:：]\s*(.*)$", s)
            if m_top:
                k, v = m_top.group(1), m_top.group(2).strip()
                if "反常识" in k:
                    cur_field = "plain_idea"
                elif "打破" in k or "权衡" in k:
                    cur_field = "tradeoff_axis"
                elif "参考路径" in k or "Provenance" in k:
                    cur_field = "provenance"
                elif "查新" in k:
                    cur_field = "novelty_check"
                elif "审稿" in k:
                    cur_field = "reviewer_appeal"
                elif "快验证" in k or "假象" in k:
                    cur_field = "pilot_design"
                else:
                    cur_field = ""
                if cur_field and v:
                    info[cur_field] = (info[cur_field] + " " + v).strip()
            elif cur_field and s.startswith("-"):
                sub = s.lstrip("- ").strip()
                info[cur_field] = (info[cur_field] + "\n" + sub).strip()
        details[wid] = info

    wild_exp_map = {
        "WILD-01": "experiments/wild01_elastic_offload",
        "WILD-02": "experiments/wild02_sleep_jit",
        "WILD-03": "experiments/wild03_anti_demo",
        "WILD-04": "experiments/wild04_micro_poke",
        "WILD-05": "experiments/wild05_blind_pulse",
        "WILD-06": "experiments/wild06_workspace_ram",
        "WILD-07": "experiments/wild07_forcing_das",
        "WILD-08": "experiments/wild08_flexicache_seka",
        "WILD-09": "experiments/wild09_ctmc_prophet",
    }
    items: list[dict[str, Any]] = []
    for row in wild_rows:
        wid = _strip_md(row.get("ID", ""))
        if not wid.startswith("WILD-"):
            continue
        det = details.get(wid, {})
        prio = _strip_md(row.get("推荐优先级", ""))
        exp_rel = wild_exp_map.get(wid, "")
        candidate_mds = [
            "results/summary_mujoco_3d_5seed.md",
            "results/summary_mujoco_3d_ablation.md",
            "results/summary_6dof_tilt_colab.md",
            "results/summary_mujoco_3d_colab.md",
            "results/summary_sobolev_budget_colab.md",
            "results/summary_multiphase_wall_3d_colab.md",
            "results/summary_adaptive_ablation_colab.md",
            "results/summary_5depth_heatmap_colab.md",
            "results/summary_layer_selection_colab.md",
            "results/summary_multineedle_colab.md",
            "results/summary_unified_edge_colab.md",
            "results/summary_3b_8k_heatmap.md",
            "results/summary_3b_layer_selection_l40s.md",
            "results/summary_query_fetch_colab.md",
            "results/summary_qwen15b_qfetch_colab.md",
            "results/summary_page_ablation_colab.md",
            "results/summary_multiscale.md",
            "results/summary_cross_family_colab.md",
            "results/summary_mujoco_3d_fair_pointer.md",
            "results/summary_mujoco_3d_suction.md",
            "results/summary_mujoco_3d.md",
            "results/summary_3b_longctx.md",
            "results/summary_3d_mujoco_crossover_colab.md",
            "results/summary_3b_same_vram_l40s.md",
            "results/summary_3b_doublebuf_pareto_l40s.md",
            "results/summary_same_vram_showdown_colab.md",
            "results/summary_real_pareto_colab.md",
            "results/summary_square_3d.md",
            "results_v2/summary.md",
            "results/summary.md",
        ]
        found_mds: list[tuple[Path, str]] = []
        if exp_rel:
            for rel_sub in candidate_mds:
                cp = repo_root / exp_rel / rel_sub
                if cp.exists():
                    found_mds.append((cp, f"{exp_rel}/{rel_sub}"))
        pilot_summary_path = found_mds[0][0] if found_mds else None
        pilot_md = "\n\n---\n\n".join(_read_text(p) for p, _ in found_mds)
        merged_raw_md = det.get("raw_md", "")
        if pilot_md:
            merged_raw_md = f"{merged_raw_md}\n\n---\n\n{pilot_md}".strip()
        if "证伪" in prio or "止损" in prio:
            stage_code = "stopped"
        elif "P0" in prio or "爆表" in prio or "强正" in prio or "实测" in prio:
            stage_code = "high_potential"
        else:
            stage_code = "reserve"
        items.append(
            {
                "id": wid,
                "pool": "contrarian",
                "title": _strip_md(row.get("剑走偏锋选题", "")),
                "tradeoff_axis": _strip_md(row.get("打破的默认共识（新权衡轴）", "")),
                "one_liner": _strip_md(row.get("一句话反直觉切口", "")),
                "novelty_risk": _strip_md(row.get("查新撞车风险", "")),
                "status_label": prio or "剑走偏锋备选",
                "stage_code": stage_code,
                "plain_idea": det.get("plain_idea", ""),
                "provenance": det.get("provenance", ""),
                "novelty_check": det.get("novelty_check", ""),
                "reviewer_appeal": det.get("reviewer_appeal", ""),
                "pilot_design": det.get("pilot_design", ""),
                "pilot_report_path": found_mds[0][1] if found_mds else "",
                "has_pilot_report": bool(pilot_md),
                "raw_md": merged_raw_md,
                "papers": [],
                "source_file": "docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md",
                "updated_at": _fmt_mtime(pilot_summary_path) if pilot_md else _fmt_mtime(path),
            }
        )
    return items, rejudgments


def parse_survey_ledger(repo_root: Path, local_papers: list[dict[str, Any]]) -> dict[str, Any]:
    path = repo_root / "docs" / "literature" / "survey_ledger.json"
    data: dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    raw_entries = list(data.get("entries") or [])
    traces = list(data.get("search_traces") or [])
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    entries: list[dict[str, Any]] = []

    def _norm_title_key(t: str) -> str:
        return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(t or "").lower())

    def _add_entry(e: dict[str, Any], batch_tag: str = "") -> None:
        eid = str(e.get("id") or e.get("arxiv_id") or e.get("paper_id") or "").strip()
        eid = re.sub(r"^arXiv:", "", eid, flags=re.IGNORECASE)
        title = str(e.get("title") or "").strip()
        if not title and not eid:
            return
        tkey = _norm_title_key(title)
        if (eid and eid in seen_ids) or (tkey and tkey in seen_titles):
            return
        if eid:
            seen_ids.add(eid)
        if tkey:
            seen_titles.add(tkey)

        venue = str(e.get("venue") or e.get("venue_status") or e.get("source") or "2026").strip()
        cat = str(e.get("category") or "").strip()
        if not cat:
            vl = venue.lower()
            if any(k in vl for k in ("withdrawn", "reject", "openreview", "desk")):
                cat = "rejected_2026"
            elif any(k in vl for k in ("arxiv", "preprint")):
                cat = "preprint_2026_h2"
            else:
                cat = "venue_2026"
        tldr = str(
            e.get("tldr")
            or e.get("core_contribution")
            or e.get("one_liner")
            or e.get("summary")
            or e.get("mechanism")
            or ""
        ).strip()
        gap = str(
            e.get("gap_or_insight")
            or e.get("failure_case")
            or e.get("limitation")
            or e.get("physical_failure_or_insight")
            or e.get("wound")
            or ""
        ).strip()
        yr = e.get("year")
        if not yr:
            m_yr = re.search(r"(202[4-7])", venue)
            yr = int(m_yr.group(1)) if m_yr else 2026
        entries.append(
            {
                **e,
                "id": eid or f"LIT-{len(entries)+1:03d}",
                "title": title,
                "venue": venue,
                "year": yr,
                "category": cat,
                "tldr": tldr,
                "gap_or_insight": gap,
                "batch_source": batch_tag or str(e.get("batch_source") or "MAIN"),
            }
        )

    for e in raw_entries:
        if isinstance(e, dict):
            _add_entry(e, "LEDGER")

    # Dynamically merge docs/literature/batches/*.json & *.md
    batches_dir = repo_root / "docs" / "literature" / "batches"
    batches_docs: list[dict[str, Any]] = []
    latest_mtime = path.stat().st_mtime if path.exists() else 0.0
    if batches_dir.exists():
        for jp in sorted(batches_dir.glob("*.json")):
            try:
                latest_mtime = max(latest_mtime, jp.stat().st_mtime)
                bdata = json.loads(jp.read_text(encoding="utf-8"))
                btag = str(bdata.get("batch_id") or jp.stem.upper().replace("_", "-"))[:18]
                b_ents = bdata.get("entries") if isinstance(bdata, dict) else (bdata if isinstance(bdata, list) else [])
                for e in (b_ents or []):
                    if isinstance(e, dict):
                        _add_entry(e, btag)
                b_tr = bdata.get("search_traces") or ([bdata["search_trace"]] if isinstance(bdata, dict) and isinstance(bdata.get("search_trace"), dict) else [])
                for tr in b_tr:
                    if isinstance(tr, dict):
                        tid = str(tr.get("id") or tr.get("trace_id") or btag)
                        if not any(x.get("id") == tid for x in traces):
                            traces.append(
                                {
                                    "id": tid,
                                    "date": str(tr.get("date") or bdata.get("updated_at") or _fmt_mtime(jp)),
                                    "scope": str(tr.get("scope") or bdata.get("title") or jp.stem),
                                    "queries": tr.get("queries") or [],
                                    "hit_count": tr.get("hit_count") or len(b_ents or []),
                                    "conclusion": str(tr.get("conclusion") or bdata.get("summary") or "")[:240],
                                }
                            )
            except Exception:
                pass

        for mp in sorted(batches_dir.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                latest_mtime = max(latest_mtime, mp.stat().st_mtime)
                mtxt = _read_text(mp)
                first_h1 = next((ln.lstrip("# ").strip() for ln in mtxt.splitlines() if ln.startswith("# ")), mp.stem)
                batches_docs.append(
                    {
                        "id": mp.stem,
                        "title": _strip_md(first_h1),
                        "path": mp.relative_to(repo_root).as_posix(),
                        "updated_at": _fmt_mtime(mp),
                        "chars": len(mtxt),
                        "content": mtxt,
                    }
                )
            except Exception:
                pass

    local_ids = {p["arxiv_id"] for p in local_papers}
    local_2026 = sum(1 for p in local_papers if "2026" in str(p.get("published", "")) or "2026" in str(p.get("venue", "")))
    extra_entries = [e for e in entries if e.get("id") not in local_ids]
    total_unique = len(local_papers) + len(extra_entries)
    total_2026 = local_2026 + sum(1 for e in extra_entries if int(e.get("year") or 0) >= 2026)

    cat_counts: dict[str, int] = {}
    for e in entries:
        c = str(e.get("category") or "other")
        cat_counts[c] = cat_counts.get(c, 0) + 1

    updated_str = (
        datetime.fromtimestamp(latest_mtime, tz=TZ_CST).strftime("%Y-%m-%d %H:%M")
        if latest_mtime
        else (data.get("updated_at") or "—")
    )

    return {
        "updated_at": updated_str,
        "entries": entries,
        "batches": batches_docs,
        "search_traces": traces,
        "next_unexplored_gaps": data.get("next_unexplored_gaps") or [],
        "stats": {
            "total_unique": total_unique,
            "total_2026": total_2026,
            "pct_2026": round(total_2026 * 100.0 / max(1, total_unique), 1),
            "local_pdf_total": len(local_papers),
            "ledger_entries": len(entries),
            "batches_count": len(batches_docs),
            "venue_2026": cat_counts.get("venue_2026", 0),
            "rejected_2026": cat_counts.get("rejected_2026", 0),
            "preprint_2026_h2": cat_counts.get("preprint_2026_h2", 0),
            "cross_domain_2026": cat_counts.get("cross_domain_2026", 0),
        },
    }


def load_idea_tags(repo_root: Path) -> dict[str, Any]:
    """Load category taxonomy and per-idea tag assignments from dashboard/idea_tags.json."""
    path = repo_root / "dashboard" / "idea_tags.json"
    if not path.exists():
        return {"categories": [], "assignments": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "categories": data.get("categories") or [],
            "assignments": data.get("assignments") or {},
        }
    except Exception:
        return {"categories": [], "assignments": {}}


def parse_bench_rua_pool(repo_root: Path, papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scan new Benchmark Audit (BENCH-01/02) and Robot-Use Agents (RUA-01/02/03) experiment tracks."""
    specs = [
        {
            "id": "BENCH-01",
            "exp_dir": "experiments/bench01_rank_inversion_dafc",
            "title": "具身基准评测排序反转与源码审计 (ICML 2027 Position Track)",
            "status_label": "🔒 L5 · SAC 终审绿灯封版 (Position Track · 0-GPU · commit 7a67d0a)",
            "stage_code": "sealed",
            "one_liner": "对 8 套 2024–2026 官方具身基准源码进行法医审计，揭露协议敏感性、指标虚高与统计不可区分性（0-GPU Position 论文已封版；DAFC 低摩擦探针方法线已证伪止损剥离）。",
            "highlights": "8 套官方 arXiv 源码审计：LIBERO-Pro2.0 11/19 严格易主+2/19 并列 (τ=0.000)、RoboInF TR 虚高 +35.5 pp (61.8× 倒挂)、分层 Wald 8/9 与 10/12 不可区分；官方 icml2026.sty 7.1 页 PDF 封版 (commit 7a67d0a)。",
            "source_file": "experiments/bench01_rank_inversion_dafc/results/summary_stage2_five_bench.md",
            "report_candidates": [
                ("五基准源码审计报告", "results/summary_stage2_five_bench.md"),
                ("DAFC 方法线 P69 止损记录", "results/summary_stage3_p69_falsified.md"),
                ("Pilot Part A 原始记录", "results/summary_partA_robodojo.md"),
            ],
        },
        {
            "id": "BENCH-02",
            "exp_dir": "experiments/bench02_vpa_pdar",
            "title": "VPA-PDAR：长程多阶段视觉相位混叠诊断与 Prefill 相位解耦路由",
            "status_label": "⛔ L0 · P49 实测双项证伪止损",
            "stage_code": "stopped",
            "one_liner": "P49 162 eps 双基座实测：强基座 π0.5 原生 Overshoot=0% 且 Vanilla=Rewrite=PDAR=77.78% (+0 pp)，弱基座 SmolVLA 0.0%，已止损归档。",
            "highlights": "强基座无现象、弱基座救不活且源码依赖特权 qpos Oracle，已归档 FALS-09。",
            "source_file": "experiments/bench02_vpa_pdar/results/summary_falsified.md",
            "report_candidates": [
                ("P49 证伪止损报告", "results/summary_falsified.md"),
                ("Pilot 实测汇总", "results/summary.md"),
            ],
        },
        {
            "id": "RUA-01",
            "exp_dir": "experiments/rua01_phase_budget",
            "title": "PhaseBudget-RUA：接触相变对偶调节执行步长 H(κ) 与思维预算 B(κ)",
            "status_label": "⛔ L0 · P58 实测证伪止损",
            "stage_code": "stopped",
            "one_liner": "P58 实测接触区开启 4B <think> 反跌 -29.2 pp (50.0% vs FastRUA 79.2%)，已归档 FALS-11 止损。",
            "highlights": "7mm 间隙 Ours 25.0% (867 tok) 显著落后于无思考 FastRUA 66.7% (434 tok)，已止损。",
            "source_file": "docs/RUA_RESEARCH_PLAN.md",
            "report_candidates": [
                ("Stage 1 Pilot 实测报告", "results/summary.md"),
            ],
        },
        {
            "id": "RUA-02",
            "exp_dir": "experiments/rua02_phytype_runtime",
            "title": "PhyType-RUA：物理精度类型系统 UncertainArray 与 PrecisionTypeError 主动感知",
            "status_label": "⛔ L0 · P78/P79 零特权终检诚实证伪止损",
            "stage_code": "stopped",
            "one_liner": "108 组零特权真 RGB-D 终检：Qwen3-4B 40.7% / Qwen3-8B 63.9% 显著落后于 0-LLM 解析正交上界 89.8% (-25.9 pp, p=1e-6) 与固定双视角 83.3%，已诚实止损。",
            "highlights": "剥除 Prompt 闭式公式与特权后，LLM 口算连续 3D 正交坐标远逊于 0-LLM 解析几何，已入 FALS-12 并停止耗卡。",
            "source_file": "docs/RUA_RESEARCH_PLAN.md",
            "report_candidates": [
                ("Stage 1 Pilot 实测报告", "results/summary.md"),
            ],
        },
        {
            "id": "RUA-03",
            "exp_dir": "experiments/rua03_contract_memory",
            "title": "ContractRUA：AST 切片 @requires 物理前置契约与违约微创修补",
            "status_label": "🟡 L2 · 冻结储备（待修清基线键名 Bug）",
            "stage_code": "reserve",
            "one_liner": "P57 96 对 CRN 测得朝向/尺度 Shift 100%，但 zero_memory_scratch 存在键名 Bug 且 shift_clearance 仅 4.2%，本轮冻结不占 GPU。",
            "highlights": "待下周期修复基线键名、迁入公开 3D 基准并对比 Zero-AST 强基线后再评估。",
            "source_file": "docs/RUA_RESEARCH_PLAN.md",
            "report_candidates": [
                ("Stage 1 Pilot 实测报告", "results/summary.md"),
            ],
        },
        {
            "id": "FRONTIER-01",
            "exp_dir": "experiments/rua04_cei_dangling",
            "title": "RUA-04 CEI-RUA：物理悬垂指针与接触纪元失效锁",
            "status_label": "⛔ L0 · P74 诚实证伪止损",
            "stage_code": "stopped",
            "one_liner": "P74 Qwen3-4B 216 局 CRN：cei_ours 22.22% vs full_history 19.44% (+2.78 pp < +12 pp 门禁)，且被无历史 stateless 36.11% 反超。",
            "highlights": "已归档 FALS-13 诚实止损，严禁重启。",
            "source_file": "docs/MASTER_IDEA_LEDGER.md",
            "report_candidates": [
                ("P74 证伪止损报告", "results/summary_falsified.md"),
                ("Pilot 报告", "results/summary.md"),
            ],
        },
        {
            "id": "FRONTIER-02",
            "exp_dir": "experiments/geo01_kms_gl",
            "title": "GEO-01 (KMS-GL)：前馈 3D 模型自诱导目标漂移抑制",
            "status_label": "⛔ L0 · P80 双指标+Veto 1 诚实自证伪止损",
            "stage_code": "stopped",
            "one_liner": "P80 公开 LIBERO × 6 架构实测：静态绝对深度误差 289–505mm 压倒漂移，回填 t=0 触犯 Veto 1，shadow 差 <0.03mm，闭环 5.56% vs 16.67%。",
            "highlights": "已归档 summary_stage3_falsified.md 与 FALS-18，不补跑 P81。",
            "source_file": "docs/MASTER_IDEA_LEDGER.md",
            "report_candidates": [
                ("P80 Stage 3 自证伪报告", "results/summary_stage3_falsified.md"),
                ("Stage 2 报告", "results/summary_stage2.md"),
            ],
        },
        {
            "id": "FRONTIER-03",
            "exp_dir": "experiments/vlarl01_cikl_semantic",
            "title": "VLA-RL 奖励诱导语义剥离与跨指令互信息锚定 (CI-KL)",
            "status_label": "⛔ L0 · P81 44m 零训练排雷证伪止损",
            "stage_code": "stopped",
            "one_liner": "P81 官方 C1 对齐 FP32 CRN 实测 RLinf-Pi05-PPO 在 LIBERO-CF 上 F.Succ 43.3% → 50.0% (+6.67 pp) 方向相反，零续训浪费止损。",
            "highlights": "已归档 FALS-19，三条前沿线均已排雷清零。",
            "source_file": "docs/MASTER_IDEA_LEDGER.md",
            "report_candidates": [
                ("Pilot 实测报告", "results/summary.md"),
            ],
        },
    ]

    rua_plan_md = _read_text(repo_root / "docs" / "RUA_RESEARCH_PLAN.md")
    items: list[dict[str, Any]] = []
    for sp in specs:
        exp_rel = sp["exp_dir"]
        exp_dir = repo_root / exp_rel
        if not exp_dir.exists() and not sp["id"].startswith("FRONTIER-"):
            continue
        reports: list[dict[str, Any]] = []
        for lbl, sub in sp["report_candidates"]:
            rp = exp_dir / sub
            if rp.exists():
                reports.append(
                    {
                        "label": lbl,
                        "path": f"{exp_rel}/{sub}",
                        "updated_at": _fmt_mtime(rp),
                        "content": _read_text(rp),
                    }
                )
        if not reports and sp["id"].startswith("RUA-") and rua_plan_md:
            reports.append(
                {
                    "label": "RUA 三线研究规划与 L40S 排程",
                    "path": "docs/RUA_RESEARCH_PLAN.md",
                    "updated_at": _fmt_mtime(repo_root / "docs" / "RUA_RESEARCH_PLAN.md"),
                    "content": rua_plan_md,
                }
            )
        assets: list[dict[str, Any]] = []
        json_count = 0
        latest_ts = 0.0
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and "data/" not in p.relative_to(exp_dir).as_posix():
                if p.suffix.lower() == ".json":
                    json_count += 1
                try:
                    latest_ts = max(latest_ts, p.stat().st_mtime)
                except OSError:
                    pass
                assets.append(
                    {
                        "name": p.name,
                        "path": p.relative_to(repo_root).as_posix(),
                        "ext": p.suffix.lower(),
                        "size_kb": round(p.stat().st_size / 1024, 1),
                        "updated_at": _fmt_mtime(p),
                    }
                )
        updated_at = datetime.fromtimestamp(latest_ts, tz=TZ_CST).strftime("%Y-%m-%d %H:%M") if latest_ts else ""
        # Extract docstring preview from pilot script if available
        pilot_doc = ""
        for pyf in sorted(exp_dir.glob("run_*.py")):
            txt = _read_text(pyf)
            m_doc = re.search(r'"""([\s\S]*?)"""', txt[:2500])
            if m_doc:
                pilot_doc = m_doc.group(1).strip()
                break

        raw_md = ""
        if reports:
            raw_md = reports[0]["content"]
        elif pilot_doc:
            raw_md = f"### 实验脚本设计规范\n\n```text\n{pilot_doc}\n```"

        items.append(
            {
                "id": sp["id"],
                "pool": "bench_rua",
                "title": sp["title"],
                "status_label": sp["status_label"],
                "stage_code": sp["stage_code"],
                "one_liner": sp["one_liner"],
                "highlights": sp["highlights"],
                "exp_dir": exp_rel,
                "reports": reports,
                "charts": [],
                "figures": [],
                "manuscripts": [],
                "assets": assets,
                "json_count": json_count,
                "papers": _match_papers_for_text(f"{sp['title']} {sp['highlights']} {raw_md[:1000]}", papers),
                "raw_md": raw_md,
                "source_file": sp["source_file"],
                "updated_at": updated_at,
            }
        )
    return items


def parse_public_docs(repo_root: Path) -> list[dict[str, Any]]:
    candidates = [
        ("v4_protocol", "🛡️ v4.0 防撞车与反虚高核心协议", "三阶段双路去壳查重 · 反 12%→92% 爆炸提升 7 步排雷 · 冷水四问", "docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md"),
        ("ext_vla_noise_audit", "🔬 PR #4 全仓 35 项 VLA/噪声双路法医终审", "187/187 arXiv 官方核验 · W2-14 条件保留 / W2-07 转具身轨 · G33–G36", "docs/audits/2026-12-13_external_vla_noise_forensic_audit.md"),
        ("red_team_gates", "⚖️ G1–G36 红队法医审计门禁", "论文=代码=JSON 硬对账 · 零效应负对照 · 正交基 RMS 与引文域强校验", "docs/RED_TEAM_AUDIT_GATES.md"),
        ("triage_0gpu", "🧹 0-GPU 存量清盘与三路查重总报告", "16 项存量与候选池三路查重 · CPU 零效应验算 · 省 >60h 卡时", "docs/audits/2026-12-13_idea_pool_0gpu_triage.md"),
        ("red_team_cross", "🧨 ICML 2027 双盲独立红队交叉报告", "A/B 双独立红队交叉校准 · 杀稿止损与保留重构总裁决", "docs/audits/2026-12-13_icml2027_cross_analysis.md"),
        ("guide_w207", "🔧 W2-07 重构与转投具身轨指导书", "SALVAGE_TO_ROBOTICS (RSS/CoRL/IROS) · 正面界定 2611.26627 & PE-RL", "docs/handoff/2026-12-13_w207_rebuild_task_guide.md"),
        ("guide_position", "🔧 Position (BENCH-01⊕04) 合并重构指导书", "完美代理噪声衰减零假设 · 37 面板无筛选重算 · 无混淆 SureSim PPI", "docs/handoff/2026-12-13_position_merged_rebuild_task_guide.md"),
        ("master_idea_ledger", "🏛️ 全量统一 Idea 总台账 (SSOT)", "全仓物理目录 100% 纳管 · ICML + RSS/IROS 双轨 · 红队与冷水审计同步", "docs/MASTER_IDEA_LEDGER.md"),
        ("idea_taxonomy", "🏷️ 7 大方向分类总览与 Veto 1–9 索引", "7 大方向实时成活分布 · Veto 1–9 一票否决细则 · 准入标准", "docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md"),
        ("falsification_lessons", "⛔ 证伪与误判核心复盘库 (FALS-01~37+)", "全部止损/撤稿课题死因 · 误判根源 · 赛道专属 Veto-1 必配对照", "docs/FALSIFICATION_LESSONS.md"),
        ("playbook", "📘 实战治理手册 (Playbook v4.0)", "v4.0 §14 最高优先级 · 两级真实训练算力闸门 · 封版双核串联规范", "docs/PLAYBOOK.md"),
        ("survey_ledger", "📡 2026 文献调研足迹台账与接续地图", "顶会中稿 · OpenReview 未中宝藏 · 分批次调研检索足迹", "docs/literature/SURVEY_LEDGER_2026.md"),
        ("readme", "📂 仓库总览 (README)", "项目结构、快速体检命令与治理导航", "README.md"),
    ]
    seen_rels = {c[3] for c in candidates}
    audits_dir = repo_root / "docs" / "audits"
    if audits_dir.exists():
        for ap in sorted(audits_dir.glob("*.md"), reverse=True):
            rel = ap.relative_to(repo_root).as_posix()
            if rel in seen_rels or ap.name.lower() == "readme.md":
                continue
            seen_rels.add(rel)
            candidates.append((f"audit_{ap.stem}", f"🔍 审计档案 · {ap.stem}", "独立红队与法医审查记录", rel))

    handoff_dir = repo_root / "docs" / "handoff"
    if handoff_dir.exists():
        for hp in sorted(handoff_dir.glob("*.md"), reverse=True):
            rel = hp.relative_to(repo_root).as_posix()
            if rel in seen_rels:
                continue
            seen_rels.add(rel)
            candidates.append((f"handoff_{hp.stem}", f"📋 阶段交接 · {hp.stem}", "阶段传递文档与任务指引", rel))

    ms_dir = repo_root / "docs" / "manuscripts"
    if ms_dir.exists():
        for mp in sorted(ms_dir.glob("*.md"), reverse=True):
            rel = mp.relative_to(repo_root).as_posix()
            if rel in seen_rels:
                continue
            seen_rels.add(rel)
            candidates.append((f"manuscript_{mp.stem}", f"📝 审稿与手稿 · {mp.stem}", "手稿蓝图与独立预审档案", rel))

    docs: list[dict[str, Any]] = []
    for doc_id, title, subtitle, rel in candidates:
        p = repo_root / rel
        if not p.exists():
            continue
        content = _read_text(p)
        headings = []
        for ln in content.splitlines():
            m = re.match(r"^(#{2,3})\s+(.+)$", ln.strip())
            if m:
                headings.append({"level": len(m.group(1)), "text": _strip_md(m.group(2))})
        docs.append(
            {
                "id": doc_id,
                "title": title,
                "subtitle": subtitle,
                "path": rel,
                "updated_at": _fmt_mtime(p),
                "chars": len(content),
                "headings": headings,
                "content": content,
            }
        )
    return docs


def parse_git_activity(repo_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"branch": "", "commits": [], "dirty_count": 0}
    try:
        br = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            timeout=5,
        ).strip()
        info["branch"] = br
        log_out = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "log",
                "-n",
                "20",
                "--date=format:%Y-%m-%d %H:%M",
                "--pretty=format:%h\t%ad\t%s",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        for ln in log_out.splitlines():
            parts = ln.split("\t", 2)
            if len(parts) == 3:
                info["commits"].append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        st = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            timeout=5,
        )
        dirty = [ln for ln in st.splitlines() if ln.strip() and "dashboard/" not in ln]
        info["dirty_count"] = len(dirty)
    except Exception:
        pass
    return info


def probe_local_services() -> dict[str, Any]:
    """Quick non-blocking check for local GPU Manager (8765), PR Tracker (8766), Report-Transit (8767)."""
    res: dict[str, Any] = {
        "gpu_manager": {"url": "http://127.0.0.1:8765", "online": False, "summary": None, "nodes": []},
        "pr_tracker": {"url": "http://127.0.0.1:8766", "online": False},
        "report_transit": {"url": "http://127.0.0.1:8767", "online": False},
    }
    opener = build_opener(ProxyHandler({}))
    for key, url in [
        ("gpu_manager", "http://127.0.0.1:8765/api/overview"),
        ("pr_tracker", "http://127.0.0.1:8766/api/overview"),
        ("report_transit", "http://127.0.0.1:8767/api/overview"),
    ]:
        try:
            with opener.open(url, timeout=0.8) as resp:
                if resp.status == 200:
                    res[key]["online"] = True
                    if key == "gpu_manager":
                        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                        res["gpu_manager"]["summary"] = payload.get("summary")
                        slim_nodes = []
                        for n in (payload.get("nodes") or []):
                            ndata = n.get("data") or {}
                            gpus = ndata.get("gpus") or []
                            if not gpus:
                                continue
                            g0 = gpus[0]
                            active_tasks = [t.get("task_name", "") for t in (g0.get("active_tasks") or []) if t.get("task_name")]
                            used_mib = float(g0.get("memory_used_mib") or g0.get("used_mib") or 0)
                            total_mib = float(g0.get("memory_total_mib") or g0.get("total_mib") or 1)
                            raw_util = g0.get("utilization")
                            if raw_util is None:
                                raw_util = g0.get("utilization_gpu")
                            if raw_util is None:
                                raw_util = g0.get("util_pct")
                            util_pct = round(float(raw_util or 0))
                            raw_temp = g0.get("temperature_c")
                            if raw_temp is None:
                                raw_temp = g0.get("temperature_gpu")
                            if raw_temp is None:
                                raw_temp = g0.get("temp_c")
                            temp_c = round(float(raw_temp or 0))
                            is_idle = (not active_tasks) and (used_mib < 500.0) and (util_pct < 10)
                            slim_nodes.append(
                                {
                                    "id": n.get("id", ""),
                                    "gpu_name": str(g0.get("name") or "").replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
                                    "used_mib": used_mib,
                                    "total_mib": total_mib,
                                    "util_pct": util_pct,
                                    "temp_c": temp_c,
                                    "is_idle": is_idle,
                                    "tasks": active_tasks,
                                }
                            )
                        res["gpu_manager"]["nodes"] = slim_nodes
        except Exception:
            pass
    return res


def scan_transit_reports() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not REPORT_TRANSIT_DIR.exists():
        return items
    for hp in sorted(REPORT_TRANSIT_DIR.glob("autoresearch-*.html"), key=lambda x: x.stat().st_mtime, reverse=True):
        items.append(
            {
                "name": hp.name,
                "path": str(hp),
                "size_kb": round(hp.stat().st_size / 1024, 1),
                "updated_at": _fmt_mtime(hp),
            }
        )
    return items


def _verify_vault_entries(repo_root: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute live SHA-256 checksums for sealed or snapshot vault PDFs."""
    out: list[dict[str, Any]] = []
    for entry in entries:
        rel_pdf = str(entry.get("pdf_path") or "")
        pdf_file = repo_root / rel_pdf if rel_pdf else None
        exists = bool(pdf_file and pdf_file.exists())
        actual_sha = ""
        size_kb = 0.0
        if exists and pdf_file is not None:
            try:
                raw = pdf_file.read_bytes()
                actual_sha = hashlib.sha256(raw).hexdigest()
                size_kb = round(len(raw) / 1024, 1)
            except OSError:
                pass
        expected_sha = str(entry.get("sha256") or "")
        out.append(
            {
                **entry,
                "exists": exists,
                "size_kb": size_kb,
                "actual_sha256": actual_sha,
                "sha256_match": bool(exists and (not expected_sha or actual_sha == expected_sha)),
            }
        )
    return out


def _resolve_exp_dir(repo_root: Path, item_id: str, ml: dict[str, Any] | None, current_dir: str = "") -> str:
    if current_dir and (repo_root / current_dir).is_dir():
        return current_dir
    if ml:
        for art in (ml.get("artifacts") or []):
            s = str(art or "").replace("\\", "/").strip("/")
            parts = s.split("/")
            if len(parts) >= 2 and parts[0] in {"experiments", "ideas"}:
                cand = f"{parts[0]}/{parts[1]}"
                if (repo_root / cand).is_dir():
                    return cand
    slug_prefix = item_id.lower().replace("-", "")
    for folder in ("experiments", "ideas"):
        base = repo_root / folder
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child.name.lower().startswith(slug_prefix + "_") or child.name.lower() == slug_prefix):
                return f"{folder}/{child.name}"
    return current_dir


def _extract_venues(target_venue: str) -> list[str]:
    tv = str(target_venue or "")
    venues = []
    for tag in ("ICML", "RSS", "IROS", "CoRL", "ICRA", "NeurIPS", "ICLR", "CVPR"):
        if re.search(rf"\b{tag}\b", tv, flags=re.IGNORECASE):
            venues.append(tag)
    if "position" in tv.lower() and "Position" not in venues:
        venues.append("Position")
    return venues or ["ICML"]


def _parse_ts_fallback(dt_str: str) -> float:
    s = str(dt_str or "").strip()
    if not s:
        return 0.0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=TZ_CST).timestamp()
        except Exception:
            pass
    return 0.0


def _inspect_v4_gates(repo_root: Path, exp_rel: str, target_venue: str = "") -> dict[str, Any]:
    gates: dict[str, Any] = {
        "has_exp_dir": False,
        "has_novelty_log": False,
        "novelty_light": "NONE",
        "novelty_queries": 0,
        "novelty_retrievers": 0,
        "has_manifest": False,
        "has_stop_note": False,
        "has_p_accept": False,
        "venues": _extract_venues(target_venue),
    }
    if not exp_rel:
        return gates
    exp_dir = repo_root / exp_rel
    if not exp_dir.is_dir():
        return gates
    gates["has_exp_dir"] = True
    nov_p = exp_dir / "novelty_audit_log.json"
    if nov_p.exists():
        gates["has_novelty_log"] = True
        try:
            raw_nd = json.loads(nov_p.read_text(encoding="utf-8"))
            if isinstance(raw_nd, list):
                records = [r for r in raw_nd if isinstance(r, dict)]
                top_dict: dict[str, Any] = records[-1] if records else {}
            elif isinstance(raw_nd, dict):
                top_dict = raw_nd
                ents = raw_nd.get("entries")
                records = [r for r in ents if isinstance(r, dict)] if isinstance(ents, list) and ents else [raw_nd]
            else:
                top_dict = {}
                records = []

            last_rec = records[-1] if records else top_dict
            light = str(
                last_rec.get("overall_traffic_light")
                or last_rec.get("traffic_light")
                or last_rec.get("verdict")
                or last_rec.get("decision")
                or top_dict.get("overall_traffic_light")
                or top_dict.get("traffic_light")
                or top_dict.get("verdict")
                or top_dict.get("decision")
                or "AUDITED"
            ).upper()
            for std in ("GREEN", "YELLOW", "RED"):
                if std in light:
                    light = std
                    break
            gates["novelty_light"] = light

            q_cnt = 0
            ret_names: set[str] = set()
            for rec in records:
                searchers = rec.get("searchers") or rec.get("independent_retrievers") or rec.get("retrievers") or []
                if isinstance(searchers, list):
                    for idx_s, sr in enumerate(searchers):
                        if isinstance(sr, dict):
                            ret_names.add(str(sr.get("name") or sr.get("id") or f"r{idx_s}"))
                            qs = sr.get("queries")
                            if isinstance(qs, list):
                                q_cnt += len(qs)
                        elif isinstance(sr, str):
                            ret_names.add(sr)
                top_qs = rec.get("queries")
                if isinstance(top_qs, list):
                    q_cnt += len(top_qs)
                qm = rec.get("query_matrix")
                if isinstance(qm, dict):
                    q_cnt += sum(len(v) for v in qm.values() if isinstance(v, list))
                if not q_cnt and rec.get("total_queries"):
                    q_cnt += int(rec.get("total_queries") or 0)

            gates["novelty_queries"] = int(top_dict.get("total_queries") or q_cnt or 0)
            gates["novelty_retrievers"] = len(ret_names)
        except Exception:
            gates["novelty_light"] = "INVALID"
    gates["has_manifest"] = (exp_dir / "audit_manifest.json").exists()
    gates["has_stop_note"] = (exp_dir / "STOP_NOTE.md").exists()
    pa_dir = exp_dir / "p_accept_review"
    gates["has_p_accept"] = bool(pa_dir.is_dir() and any(pa_dir.glob("*.json")))
    return gates


def _scan_exp_bundle(repo_root: Path, exp_rel: str, extra_artifacts: list[str] | None = None) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "reports": [],
        "figures": [],
        "manuscripts": [],
        "assets": [],
        "json_count": 0,
        "updated_at": "",
        "raw_md": "",
    }
    if not exp_rel or not (repo_root / exp_rel).is_dir():
        return bundle
    exp_dir = repo_root / exp_rel
    seen_rep: set[str] = set()
    rep_candidates = [
        ("课题总结 (SUMMARY)", "SUMMARY.md"),
        ("课题说明 (README)", "README.md"),
        ("止损归档说明 (STOP_NOTE)", "STOP_NOTE.md"),
    ]
    for lbl, sub in rep_candidates:
        rp = exp_dir / sub
        if rp.is_file():
            rel = rp.relative_to(repo_root).as_posix()
            seen_rep.add(rel)
            bundle["reports"].append({"label": lbl, "path": rel, "updated_at": _fmt_mtime(rp), "content": _read_text(rp)})

    for sub_glob in ("results/*.md", "external_audit_*/*.md", "*.md"):
        for rp in sorted(exp_dir.glob(sub_glob), key=lambda x: x.stat().st_mtime, reverse=True):
            rel = rp.relative_to(repo_root).as_posix()
            if rel in seen_rep or not rp.is_file():
                continue
            seen_rep.add(rel)
            bundle["reports"].append({"label": rp.name, "path": rel, "updated_at": _fmt_mtime(rp), "content": _read_text(rp)})

    for art in (extra_artifacts or []):
        s = str(art or "").replace("\\", "/").lstrip("/")
        if s.endswith(".md") and (repo_root / s).is_file() and s not in seen_rep:
            ap = repo_root / s
            seen_rep.add(s)
            bundle["reports"].append({"label": ap.name, "path": s, "updated_at": _fmt_mtime(ap), "content": _read_text(ap)})

    latest_ts = 0.0
    latest_file = ""
    for p in sorted(exp_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel_sub = p.relative_to(exp_dir).as_posix()
        if rel_sub.startswith("data/") and p.stat().st_size > 500_000:
            continue
        rel = p.relative_to(repo_root).as_posix()
        ext = p.suffix.lower()
        try:
            st_m = p.stat().st_mtime
            if st_m >= latest_ts:
                latest_ts = st_m
                latest_file = rel_sub
        except OSError:
            pass
        if ext == ".json":
            bundle["json_count"] += 1
        if ext in {".png", ".jpg", ".jpeg", ".svg"} and "raw_A" not in rel_sub:
            pdf_cand = p.with_suffix(".pdf")
            bundle["figures"].append(
                {
                    "name": p.name,
                    "path": rel,
                    "pdf_path": pdf_cand.relative_to(repo_root).as_posix() if pdf_cand.exists() else "",
                }
            )
        if p.name == "main.pdf":
            bundle["manuscripts"].append({"name": f"{p.parent.name}/main.pdf", "path": rel, "updated_at": _fmt_mtime(p)})
        bundle["assets"].append(
            {
                "name": p.name,
                "path": rel,
                "ext": ext,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "updated_at": _fmt_mtime(p),
            }
        )

    if latest_ts:
        bundle["updated_at"] = datetime.fromtimestamp(latest_ts, tz=TZ_CST).strftime("%Y-%m-%d %H:%M")
    bundle["updated_ts"] = latest_ts
    bundle["latest_file"] = latest_file

    if bundle["reports"]:
        bundle["raw_md"] = bundle["reports"][0]["content"]
    else:
        for pyf in sorted(exp_dir.glob("run_*.py")):
            txt = _read_text(pyf)
            m_doc = re.search(r'"""([\s\S]*?)"""', txt[:3000])
            if m_doc:
                bundle["raw_md"] = f"### 实验脚本说明 (`{pyf.name}`)\n\n```text\n{m_doc.group(1).strip()}\n```"
                break
    return bundle


def synthesize_missing_master_ideas(
    repo_root: Path,
    master_ledger: dict[str, Any],
    existing_ids: set[str],
    papers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert all master_idea_ledger entries absent from legacy markdown pools into first-class Idea items."""
    out: list[dict[str, Any]] = []
    for ml in (master_ledger.get("ideas") or []):
        iid = str(ml.get("id") or "").strip()
        if not iid or iid in existing_ids:
            continue
        if iid.startswith("NV"):
            pool = "nv_pipeline"
        elif iid.startswith(("BENCH-", "RUA-")):
            pool = "bench_rua"
        else:
            pool = "wave2_main"

        exp_rel = _resolve_exp_dir(repo_root, iid, ml, "")
        bundle = _scan_exp_bundle(repo_root, exp_rel, ml.get("artifacts") or [])
        title = str(ml.get("name") or ml.get("title") or iid).strip()
        one_liner = str(ml.get("core_thesis") or "").strip()
        highlights = str(ml.get("latest_metrics") or ml.get("key_metrics") or ml.get("live_status") or "").strip()
        out.append(
            {
                "id": iid,
                "pool": pool,
                "pool_label": str(ml.get("pool") or ""),
                "title": title,
                "status_label": str(ml.get("verdict") or ml.get("live_status") or ml.get("sac_verdict") or ""),
                "stage_code": "reserve",
                "one_liner": one_liner,
                "highlights": highlights,
                "target_venue": str(ml.get("target_venue") or "ICML 2027"),
                "source_conv": str(ml.get("source_conv") or ""),
                "cost": f"¥{ml['budget_cny']}" if ml.get("budget_cny") not in (None, "") else "",
                "exp_dir": exp_rel,
                "reports": bundle["reports"],
                "charts": [],
                "figures": bundle["figures"],
                "manuscripts": bundle["manuscripts"],
                "assets": bundle["assets"],
                "json_count": bundle["json_count"],
                "papers": _match_papers_for_text(f"{title} {one_liner} {highlights}", papers),
                "raw_md": bundle["raw_md"],
                "source_file": exp_rel or "docs/ideas/master_idea_ledger.json",
                "updated_at": bundle["updated_at"] or str(master_ledger.get("updated_at") or ""),
                "updated_ts": bundle.get("updated_ts", 0.0),
                "latest_file": bundle.get("latest_file", ""),
                "_bundle_scanned": True,
            }
        )
    return out


def build_snapshot(repo_root: Path, reviews: dict[str, dict[str, Any]]) -> dict[str, Any]:
    master_ledger_path = repo_root / "docs" / "ideas" / "master_idea_ledger.json"
    master_ledger: dict[str, Any] = {
        "ideas": [], "conversations": [], "updated_at": "", "deadline": "",
        "sealed_vault": [], "audit_snapshot_vault": [],
    }
    if master_ledger_path.exists():
        try:
            master_ledger = json.loads(master_ledger_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    master_by_id: dict[str, dict[str, Any]] = {
        str(it.get("id")): it for it in (master_ledger.get("ideas") or []) if it.get("id")
    }
    sealed_vault = _verify_vault_entries(repo_root, master_ledger.get("sealed_vault") or [])
    audit_snapshot_vault = _verify_vault_entries(repo_root, master_ledger.get("audit_snapshot_vault") or [])

    papers = parse_papers(repo_root)
    candidate_scores = parse_candidate_scores(repo_root)
    ref_ideas, eliminated = parse_reference_pool(repo_root, papers, candidate_scores)
    val_ideas = parse_validation_pool(repo_root, papers)
    vla_tracks, roadmap = parse_vla_tracks(repo_root, papers)
    contrarian_ideas, rejudgments = parse_contrarian_pool(repo_root)
    bench_rua_ideas = parse_bench_rua_pool(repo_root, papers)

    legacy_ids = {
        x["id"]
        for lst in (ref_ideas, val_ideas, vla_tracks, contrarian_ideas, bench_rua_ideas)
        for x in lst
    }
    synthesized_ideas = synthesize_missing_master_ideas(repo_root, master_ledger, legacy_ids, papers)
    nv_pipeline_ideas = [x for x in synthesized_ideas if x["pool"] == "nv_pipeline"]
    wave2_main_ideas = [x for x in synthesized_ideas if x["pool"] == "wave2_main"]
    bench_rua_ideas.extend([x for x in synthesized_ideas if x["pool"] == "bench_rua"])

    tag_cfg = load_idea_tags(repo_root)
    cat_list = tag_cfg.get("categories") or []
    cat_by_id = {c["id"]: c for c in cat_list}
    tag_assignments = tag_cfg.get("assignments") or {}
    falsification = parse_falsification_lessons(repo_root)
    survey_ledger = parse_survey_ledger(repo_root, papers)
    public_docs = parse_public_docs(repo_root)
    git_info = parse_git_activity(repo_root)
    transit_reports = scan_transit_reports()
    services = probe_local_services()

    by_target = falsification.get("by_target") or {}

    def _enrich(item: dict[str, Any]) -> dict[str, Any]:
        rv = reviews.get(item["id"])
        item["review"] = rv or {
            "item_id": item["id"],
            "item_type": item.get("pool", "idea"),
            "decision": "pending",
            "priority": "",
            "comment": "",
            "updated_at": "",
        }
        ml = master_by_id.get(item["id"])
        exp_rel = _resolve_exp_dir(repo_root, item["id"], ml, str(item.get("exp_dir") or ""))
        if exp_rel:
            item["exp_dir"] = exp_rel
            if not item.get("_bundle_scanned"):
                b = _scan_exp_bundle(repo_root, exp_rel, ml.get("artifacts") if ml else None)
                if b["reports"]:
                    existing_paths = {r.get("path") for r in (item.get("reports") or [])}
                    item["reports"] = list(item.get("reports") or []) + [r for r in b["reports"] if r.get("path") not in existing_paths]
                item["figures"] = item.get("figures") or b["figures"]
                item["manuscripts"] = item.get("manuscripts") or b["manuscripts"]
                if b["assets"]:
                    item["assets"] = b["assets"]
                    item["json_count"] = b["json_count"]
                if b.get("updated_ts", 0.0) > float(item.get("updated_ts") or _parse_ts_fallback(str(item.get("updated_at") or ""))):
                    item["updated_at"] = b["updated_at"]
                    item["updated_ts"] = b["updated_ts"]
                if b.get("latest_file"):
                    item["latest_file"] = b["latest_file"]
                item["_bundle_scanned"] = True
        if not item.get("updated_ts"):
            item["updated_ts"] = _parse_ts_fallback(str(item.get("updated_at") or ""))
        item.pop("_bundle_scanned", None)

        if ml:
            lv = str(ml.get("evidence_level") or "")
            st_raw = str(ml.get("status") or "")
            item["master_status"] = st_raw
            item["evidence_level"] = lv
            item["target_venue"] = str(ml.get("target_venue") or item.get("target_venue") or "ICML 2027")
            item["source_conv"] = str(ml.get("source_conv") or item.get("source_conv") or "")
            item["pool_label"] = str(ml.get("pool") or item.get("pool_label") or "")
            if ml.get("name"):
                item["title"] = str(ml["name"])
            if ml.get("core_thesis") and not item.get("one_liner"):
                item["one_liner"] = str(ml["core_thesis"])
            item["core_thesis"] = str(ml.get("core_thesis") or item.get("one_liner") or "")
            item["sac_verdict"] = str(ml.get("sac_verdict") or "")
            item["sac_flags"] = ml.get("sac_flags") or ""
            item["minimal_fix"] = ml.get("minimal_fix") or ""
            item["status_label"] = str(
                ml.get("live_status") or ml.get("verdict") or ml.get("sac_verdict") or item.get("status_label", "")
            )
            latest_m = str(ml.get("latest_metrics") or ml.get("key_metrics") or "").strip()
            if latest_m:
                item["highlights"] = latest_m

            if lv == "L5" or st_raw == "SAC_GREEN_LIT_SEALED":
                item["stage_code"] = "sealed"
            elif lv in {"L3_REWORK", "L3"} or st_raw in {"RED_TEAM_REWORK_MAIN", "RED_TEAM_MERGE_POSITION", "L3_REWORK_REQUIRED_FROZEN_GPU"}:
                item["stage_code"] = "rework"
            elif lv == "L4":
                item["stage_code"] = "high_potential"
            elif lv == "L1_STAGED" or st_raw in {"L1_STAGED", "CODING_TIER1_AUDIT_PENDING", "TIER1_RUNNING", "TIER2_RUNNING"}:
                item["stage_code"] = "staged"
            elif st_raw == "RED_TEAM_KILLED" or lv == "L0_RED_TEAM_KILLED":
                item["stage_code"] = "killed"
            elif lv.startswith("L0") or st_raw == "FALSIFIED_STOPPED":
                item["stage_code"] = "stopped"
            elif lv in {"L2", "L1", "L1_RESERVE"} or st_raw in {"FROZEN_RESERVE", "CIRCUIT_BREAKER_PAUSED"}:
                item["stage_code"] = "reserve"

        item["v4_gates"] = _inspect_v4_gates(repo_root, str(item.get("exp_dir") or ""), str(item.get("target_venue") or ""))

        status_str = " ".join(
            [
                str(item.get("master_status", "")),
                str(item.get("status_label", "")),
                str(item.get("sac_verdict", "")),
            ]
        )
        is_repo_falsified = (
            item.get("stage_code") in {"stopped", "killed"}
            or str(item.get("evidence_level") or "").startswith("L0")
            or "RED_TEAM_KILLED" in status_str
            or "FALSIFIED_STOPPED" in status_str
            or (
                item.get("stage_code") not in {"rework", "staged", "reserve", "sealed"}
                and any(k in status_str for k in ("止损", "证伪", "撤稿", "无效实验", "STOPPED"))
            )
        )
        is_user_rejected = item["review"]["decision"] == "rejected"
        item["is_falsified"] = bool(is_repo_falsified or is_user_rejected)
        item["falsified_source"] = (
            "both" if (is_repo_falsified and is_user_rejected)
            else ("repo" if is_repo_falsified else ("review" if is_user_rejected else ""))
        )
        item["falsification_lessons"] = by_target.get(item["id"], [])

        assign = tag_assignments.get(item["id"], {})
        prim_id = assign.get("primary", "")
        sec_ids = [sid for sid in (assign.get("secondary") or []) if sid in cat_by_id and sid != prim_id]
        prim_obj = cat_by_id.get(prim_id)
        item["primary_category"] = prim_obj
        item["primary_category_id"] = prim_id if prim_obj else ""
        item["secondary_categories"] = [cat_by_id[sid] for sid in sec_ids]
        item["category_ids"] = ([prim_id] if prim_obj else []) + sec_ids
        item["keywords"] = assign.get("keywords") or []
        item["paradigm_type"] = assign.get("paradigm_type") or ""
        item["failure_code"] = assign.get("failure_code") or ""
        if not item.get("evidence_level") and assign.get("evidence_tier"):
            item["evidence_level"] = assign.get("evidence_tier")
        return item

    stage_rank = {"sealed": 0, "rework": 1, "staged": 2, "high_potential": 3, "reserve": 4, "killed": 5, "stopped": 6}
    sort_fn = lambda x: (
        1 if x["is_falsified"] else 0,
        0 if x["is_falsified"] else stage_rank.get(x.get("stage_code", ""), 4),
        -float(x.get("updated_ts") or 0.0),
        x["id"],
    )

    ref_ideas = sorted([_enrich(x) for x in ref_ideas], key=sort_fn)
    val_ideas = sorted([_enrich(x) for x in val_ideas], key=sort_fn)
    vla_tracks = sorted([_enrich(x) for x in vla_tracks], key=sort_fn)
    contrarian_ideas = sorted([_enrich(x) for x in contrarian_ideas], key=sort_fn)
    bench_rua_ideas = sorted([_enrich(x) for x in bench_rua_ideas], key=sort_fn)
    nv_pipeline_ideas = sorted([_enrich(x) for x in nv_pipeline_ideas], key=sort_fn)
    wave2_main_ideas = sorted([_enrich(x) for x in wave2_main_ideas], key=sort_fn)

    all_ideas = sorted(
        nv_pipeline_ideas + wave2_main_ideas + bench_rua_ideas + vla_tracks + val_ideas + ref_ideas + contrarian_ideas,
        key=sort_fn,
    )

    now_ts = datetime.now(TZ_CST).timestamp()
    cutoff_24h = now_ts - 86400.0
    cutoff_36h = now_ts - 129600.0
    by_recent = sorted(
        [x for x in all_ideas if float(x.get("updated_ts") or 0.0) > 0],
        key=lambda x: (-float(x.get("updated_ts") or 0.0), x["id"]),
    )
    updated_24h_count = sum(1 for x in by_recent if float(x.get("updated_ts") or 0.0) >= cutoff_24h)
    recent_pool = [x for x in by_recent if float(x.get("updated_ts") or 0.0) >= cutoff_36h] or by_recent[:14]
    recent_activity = [
        {
            "id": x["id"],
            "title": x["title"],
            "pool": x.get("pool", ""),
            "stage_code": x.get("stage_code", ""),
            "is_falsified": x.get("is_falsified", False),
            "updated_at": x.get("updated_at", ""),
            "updated_ts": x.get("updated_ts", 0.0),
            "exp_dir": x.get("exp_dir", ""),
            "latest_file": x.get("latest_file", ""),
            "json_count": x.get("json_count", 0),
            "v4_gates": x.get("v4_gates", {}),
            "summary": x.get("highlights") or x.get("status_label") or x.get("one_liner") or "",
        }
        for x in recent_pool[:16]
    ]

    categories_summary: list[dict[str, Any]] = []
    for c in cat_list:
        cid = c["id"]
        prim_items = [x for x in all_ideas if x["primary_category_id"] == cid]
        any_items = [x for x in all_ideas if cid in x["category_ids"]]
        active_cnt = sum(1 for x in prim_items if not x["is_falsified"])
        rework_cnt = sum(1 for x in prim_items if not x["is_falsified"] and x.get("stage_code") in {"rework", "sealed"})
        staged_cnt = sum(1 for x in prim_items if not x["is_falsified"] and x.get("stage_code") == "staged")
        categories_summary.append(
            {
                **c,
                "primary_count": len(prim_items),
                "all_count": len(any_items),
                "active_primary_count": active_cnt,
                "falsified_primary_count": sum(1 for x in prim_items if x["is_falsified"]),
                "sealed_primary_count": rework_cnt,
                "staged_primary_count": staged_cnt,
                "pending_primary_count": sum(
                    1 for x in prim_items if not x["is_falsified"] and x["review"]["decision"] == "pending"
                ),
                "top_ids": [x["id"] for x in prim_items if not x["is_falsified"]][:5],
            }
        )

    pending_count = sum(1 for x in all_ideas if x["review"]["decision"] == "pending" and not x["is_falsified"])
    approved_count = sum(1 for x in all_ideas if x["review"]["decision"] == "approved")
    falsified_count = sum(1 for x in all_ideas if x["is_falsified"])
    sealed_count = len(sealed_vault)
    rework_count = sum(1 for x in all_ideas if not x["is_falsified"] and x.get("stage_code") == "rework")
    staged_count = sum(1 for x in all_ideas if not x["is_falsified"] and x.get("stage_code") == "staged")
    reserve_count = sum(1 for x in all_ideas if not x["is_falsified"] and x.get("stage_code") == "reserve")
    active_total = sum(1 for x in all_ideas if not x["is_falsified"])
    novelty_audited_count = sum(1 for x in all_ideas if (x.get("v4_gates") or {}).get("has_novelty_log"))
    exp_with_dir_count = sum(1 for x in all_ideas if (x.get("v4_gates") or {}).get("has_exp_dir"))
    pdf_count = sum(1 for p in papers if p["pdf_exists"])

    gpu_sum = (services.get("gpu_manager") or {}).get("summary") or {}

    return {
        "generated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S"),
        "repo_root": str(repo_root),
        "kpis": {
            "ref_total": len(ref_ideas),
            "val_total": len(val_ideas),
            "val_scaling": rework_count,
            "vla_total": len(vla_tracks),
            "vla_sealed": sealed_count,
            "sealed_vault_count": sealed_count,
            "wild_total": len(contrarian_ideas),
            "bench_rua_total": len(bench_rua_ideas),
            "nv_total": len(nv_pipeline_ideas),
            "wave2_total": len(wave2_main_ideas),
            "master_total": len(master_ledger.get("ideas") or []),
            "total_ideas": len(all_ideas),
            "active_total": active_total,
            "active_rework_count": rework_count,
            "active_staged_count": staged_count,
            "active_reserve_count": reserve_count,
            "novelty_audited_count": novelty_audited_count,
            "exp_total": exp_with_dir_count,
            "falsified_total": falsified_count,
            "lessons_total": len(falsification.get("items") or []),
            "papers_total": len(papers),
            "papers_pdf": pdf_count,
            "survey_total": (survey_ledger.get("stats") or {}).get("total_unique", len(papers)),
            "survey_2026": (survey_ledger.get("stats") or {}).get("total_2026", 0),
            "survey_pct_2026": (survey_ledger.get("stats") or {}).get("pct_2026", 0),
            "survey_batches_count": (survey_ledger.get("stats") or {}).get("batches_count", 0),
            "pending_review": pending_count,
            "approved_review": approved_count,
            "transit_html_count": len(transit_reports),
            "gpu_online_nodes": gpu_sum.get("online_nodes", 0),
            "gpu_idle_remote": gpu_sum.get("idle_remote_gpus", 0),
            "gpu_total_remote": gpu_sum.get("total_remote_gpus", 0),
            "updated_24h_count": updated_24h_count,
        },
        "recent_activity": recent_activity,
        "all_ideas": all_ideas,
        "nv_pipeline_pool": nv_pipeline_ideas,
        "wave2_main_pool": wave2_main_ideas,
        "sealed_vault": sealed_vault,
        "audit_snapshot_vault": audit_snapshot_vault,
        "categories": categories_summary,
        "roadmap": roadmap,
        "reference_pool": ref_ideas,
        "contrarian_pool": contrarian_ideas,
        "bench_rua_pool": bench_rua_ideas,
        "rejudgments": rejudgments,
        "eliminated_directions": eliminated,
        "validation_pool": val_ideas,
        "vla_tracks": vla_tracks,
        "falsification": falsification,
        "master_ledger": master_ledger,
        "survey_ledger": survey_ledger,
        "papers": papers,
        "public_docs": public_docs,
        "transit_reports": transit_reports,
        "git": git_info,
        "services": services,
        "reviews": reviews,
    }
