#!/usr/bin/env python3
"""
Lossless Multi-Source Batch Novelty Fetcher & G36 Verifier (`batch_novelty_fetch.py`, PLAYBOOK v4.0)

设计原则（严格保证任务质量 0 折损、检索范围 0 缩水、模型能力 0 降级）：
  - 不限制查询条数、不替代或削减 OpenReview / 网页深度 `search_web` 及全文 PDF 文件阅读！
  - 通过单次命令在本地 Python 并发直连三大权威源：
      1) arXiv Official Atom API（获取 100% 真实 arXiv ID、精确官方标题、主学科分类 `cs.RO/cs.LG/cs.CV` [G36] 与完整摘要）
      2) OpenAlex Official Works API（补齐正式发表后改名论文、会议归属、DOI、引用数与重建摘要）
      3) 本地 `P-Accept` 42 届 57,750 篇顶会真录用论文目录（支持多会议横扫，如 ICML,RSS,IROS,CoRL,ICRA）
  - 省 Token 机制（纯消除机械冗余，反增检索深度）：
      a) 将 20-50 次逐轮串行 API 检索合并为 1 次并发请求，并跨查询自动按 arXiv ID / 归一化标题无损去重（记录全部命中 query）；
      b) 直接以无 BOM UTF-8 将完整元数据 + 完整摘要落盘至 `<dir>/novelty_prefetched_candidates.json`，
         消灭 Agent 用昂贵 Output Token 手工默写 20-30KB 文献 JSON 脚本（`write_batch_*.py`）的开销与抄错编号风险；
      c) 支持 `--verify-ids 2611.26627,2605.28803` 单次批量通过 arXiv `id_list` 强核验 `search_web` 搜到的全部编号标题与领域（G36）。

用法示例：
  python scripts/batch_novelty_fetch.py \
      --out-dir experiments/nv1_demo \
      --title "Candidate Title" --abstract "Core operator and mathematical formulation..." \
      --venues ICML,RSS,IROS,CoRL \
      --query "contact complementarity metric online reinforcement learning" \
      --query "bimanual orthogonal force motion subspace RL"

  python scripts/batch_novelty_fetch.py --verify-ids "2611.26627,2605.28803,2610.04980"
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import itertools
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?")
ARXIV_URL_OR_DOI_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes((content if content.endswith("\n") else content + "\n").encode("utf-8"))
    os.replace(tmp, path)


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title or "").lower())


def _http_get_bytes(url: str, timeout: float = 18.0) -> bytes:
    """优先使用环境变量代理，失败时自动尝试本机常见 Clash/系统代理端口 127.0.0.1:7893 与直连。"""
    headers = {"User-Agent": "auto-research-batch-novelty/4.0 (mailto:research@local)"}
    openers = [urllib.request.build_opener()]
    if not (os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")):
        openers.append(
            urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": "http://127.0.0.1:7893", "https": "http://127.0.0.1:7893"})
            )
        )
    openers.append(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    last_err: Exception | None = None
    for op in openers:
        try:
            req = urllib.request.Request(url, headers=headers)
            with op.open(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def _parse_arxiv_atom(xml_bytes: bytes, source_query: str = "") -> list[dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    out: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ARXIV_NS):
        id_el = entry.find("a:id", ARXIV_NS)
        title_el = entry.find("a:title", ARXIV_NS)
        sum_el = entry.find("a:summary", ARXIV_NS)
        pub_el = entry.find("a:published", ARXIV_NS)
        upd_el = entry.find("a:updated", ARXIV_NS)
        if id_el is None or title_el is None:
            continue
        raw_id = (id_el.text or "").strip()
        if "/abs/" not in raw_id:
            continue
        aid_ver = raw_id.split("/abs/")[-1].strip()
        m = ARXIV_ID_RE.search(aid_ver)
        aid_base = m.group(1) if m else aid_ver
        title = " ".join((title_el.text or "").split())
        if title.lower() == "error":
            continue
        abstract = " ".join((sum_el.text or "").split()) if sum_el is not None else ""
        authors = [
            " ".join((a.findtext("a:name", default="", namespaces=ARXIV_NS)).split())
            for a in entry.findall("a:author", ARXIV_NS)
        ]
        prim_el = entry.find("arxiv:primary_category", ARXIV_NS)
        prim_cat = prim_el.attrib.get("term", "") if prim_el is not None else ""
        all_cats = [c.attrib.get("term", "") for c in entry.findall("a:category", ARXIV_NS) if c.attrib.get("term")]
        out.append(
            {
                "canonical_id": f"arXiv:{aid_base}",
                "arxiv_id": aid_base,
                "arxiv_versioned": aid_ver,
                "title": title,
                "published": (pub_el.text or "")[:10] if pub_el is not None else "",
                "updated": (upd_el.text or "")[:10] if upd_el is not None else "",
                "primary_category": prim_cat,
                "categories": all_cats,
                "authors": authors[:8],
                "venue": f"arXiv ({prim_cat})" if prim_cat else "arXiv",
                "url": f"https://arxiv.org/abs/{aid_base}",
                "abstract": abstract,
                "verified_via_arxiv_api": True,
                "sources": ["arxiv_api"],
                "matched_queries": [source_query] if source_query else [],
            }
        )
    return out


def fetch_arxiv_query(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    q = query.strip()
    if not any(q.startswith(p) for p in ("all:", "ti:", "abs:", "cat:", "(")):
        # 将自然语言关键词转为按词 AND 检索以提高召回准确度
        tokens = [t for t in re.findall(r'[A-Za-z0-9_\-.]+|"[^"]+"', q) if len(t) > 1]
        api_q = " AND ".join(f"all:{t}" for t in tokens[:9]) if tokens else f"all:{q}"
    else:
        api_q = q
    url = (
        "https://export.arxiv.org/api/query?search_query="
        + urllib.parse.quote(api_q)
        + f"&start=0&max_results={int(max_results)}&sortBy=relevance&sortOrder=descending"
    )
    xml_bytes = _http_get_bytes(url, timeout=20.0)
    return _parse_arxiv_atom(xml_bytes, source_query=query)


def verify_arxiv_ids_batch(arxiv_ids: list[str]) -> list[dict[str, Any]]:
    """单次 API `id_list` 批量校验多个 arXiv 编号的真实标题与主学科分类（门禁 G36）。"""
    cleaned = []
    for raw in arxiv_ids:
        m = ARXIV_ID_RE.search(raw.strip())
        if m and m.group(1) not in cleaned:
            cleaned.append(m.group(1))
    if not cleaned:
        return []
    results: list[dict[str, Any]] = []
    for i in range(0, len(cleaned), 40):
        chunk = cleaned[i : i + 40]
        url = "https://export.arxiv.org/api/query?id_list=" + ",".join(chunk) + f"&max_results={len(chunk)}"
        xml_bytes = _http_get_bytes(url, timeout=25.0)
        parsed = {x["arxiv_id"]: x for x in _parse_arxiv_atom(xml_bytes, source_query="id_list_verify")}
        for aid in chunk:
            if aid in parsed:
                it = parsed[aid]
                results.append(
                    {
                        "arxiv_id": aid,
                        "exists": True,
                        "title": it["title"],
                        "published": it["published"],
                        "primary_category": it["primary_category"],
                        "categories": it["categories"],
                        "abstract_snippet": it["abstract"][:320],
                    }
                )
            else:
                results.append({"arxiv_id": aid, "exists": False, "title": "", "primary_category": ""})
    return results


def _reconstruct_openalex_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv or not isinstance(inv, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for w, positions in inv.items():
        if isinstance(positions, list):
            for p in positions:
                if isinstance(p, int):
                    pos_to_word[p] = w
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


def fetch_openalex_query(query: str, per_page: int = 8) -> list[dict[str, Any]]:
    url = (
        "https://api.openalex.org/works?search="
        + urllib.parse.quote(query.strip())
        + f"&per-page={int(per_page)}&filter=from_publication_date:2023-01-01"
    )
    raw = _http_get_bytes(url, timeout=18.0)
    data = json.loads(raw.decode("utf-8", errors="replace"))
    out: list[dict[str, Any]] = []
    for w in data.get("results", []) or []:
        title = " ".join(str(w.get("display_name") or w.get("title") or "").split())
        if not title:
            continue
        ids = w.get("ids") or {}
        doi = str(w.get("doi") or ids.get("doi") or "")
        arxiv_match = ARXIV_URL_OR_DOI_RE.search(doi + " " + json.dumps(w.get("locations") or []) + " " + json.dumps(ids))
        aid = arxiv_match.group(1) if arxiv_match else ""
        doi_short = doi.replace("https://doi.org/", "DOI:") if doi else ""
        loc = (w.get("primary_location") or {}).get("source") or {}
        venue = str(loc.get("display_name") or "OpenAlex")
        pub_date = str(w.get("publication_date") or w.get("publication_year") or "")
        authors = [
            str((au.get("author") or {}).get("display_name") or "")
            for au in (w.get("authorships") or [])[:8]
            if (au.get("author") or {}).get("display_name")
        ]
        abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
        out.append(
            {
                "canonical_id": f"arXiv:{aid}" if aid else (doi_short or str(w.get("id") or title[:40])),
                "arxiv_id": aid,
                "title": title,
                "published": pub_date[:10],
                "primary_category": "",
                "categories": [],
                "authors": authors,
                "venue": venue,
                "cited_by_count": int(w.get("cited_by_count") or 0),
                "url": f"https://arxiv.org/abs/{aid}" if aid else (doi or str(w.get("id") or "")),
                "abstract": abstract,
                "verified_via_arxiv_api": False,
                "sources": ["openalex_api"],
                "matched_queries": [query],
            }
        )
    return out


def fetch_p_accept_local(title: str, abstract: str, venues: list[str], top_k: int = 10,
                         *, failures: dict[str, str] | None = None) -> list[dict[str, Any]]:
    if not (title.strip() or abstract.strip()):
        return []
    gate_py = ROOT / "scripts" / "run_p_accept_gate.py"
    venues = list(dict.fromkeys(v.strip().upper() for v in venues if v.strip()))
    if not gate_py.exists():
        if failures is not None:
            failures.update(dict.fromkeys(venues, "gate missing"))
        return []
    hdr_re = re.compile(r"^([A-Z0-9\-]+)\s+(\d{4})\s+accepted peers", re.I)
    item_re = re.compile(r"^\s*\d+\s+([0-9.]+)\s+(\S+)\s+(.+)$")
    url_re = re.compile(r"^\s+(https?://\S+)\s*$")

    def _one_venue(v_clean: str) -> tuple[list[dict[str, Any]], str]:
        cmd = [
            sys.executable,
            "-X", "utf8",
            str(gate_py),
            "search-peers",
            "--venue",
            v_clean,
            "--top",
            str(top_k),
            "--title",
            title or abstract[:80],
            "--abstract",
            abstract or title,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [], type(exc).__name__
        if res.returncode != 0:
            return [], f"exit {res.returncode}"
        yr = ""
        malformed = False
        v_items: list[dict[str, Any]] = []
        for ln in res.stdout.splitlines():
            mh = hdr_re.match(ln.strip())
            if mh:
                if mh.group(1).upper() != v_clean:
                    return [], "venue mismatch"
                yr = mh.group(2)
                continue
            mu = url_re.match(ln)
            if mu and v_items and not v_items[-1]["url"]:
                u = mu.group(1).strip()
                v_items[-1]["url"] = u
                ma = ARXIV_URL_OR_DOI_RE.search(u)
                if ma:
                    aid = ma.group(1)
                    v_items[-1]["arxiv_id"] = aid
                    v_items[-1]["canonical_id"] = f"arXiv:{aid}"
                continue
            mi = item_re.match(ln)
            if mi and yr and re.fullmatch(r"\d+(?:\.\d+)?", mi.group(1)):
                sim, tier, ptitle = float(mi.group(1)), mi.group(2), mi.group(3).strip()
                venue_str = f"{v_clean} {yr} ({tier})".strip()
                v_items.append(
                    {
                        "canonical_id": f"P-Accept:{v_clean}{yr}:{_norm_title(ptitle)[:32]}",
                        "arxiv_id": "",
                        "title": ptitle,
                        "published": yr,
                        "primary_category": "accepted_conference",
                        "categories": [venue_str],
                        "authors": [],
                        "venue": venue_str,
                        "p_accept_tfidf_sim": sim,
                        "url": "",
                        "abstract": "",
                        "verified_via_arxiv_api": False,
                        "sources": [f"p_accept_{v_clean.lower()}"],
                        "matched_queries": [f"p_accept:{v_clean}"],
                    }
                )
            elif re.match(r"^\s*\d+\s", ln):
                malformed = True
        if not yr or malformed or not v_items:
            return v_items, "incomplete or unrecognized results"
        return v_items, ""

    out: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, max(1, len(venues)))) as ex:
        for venue, (chunk, error) in zip(venues, ex.map(_one_venue, venues)):
            if error and failures is not None:
                failures[venue] = error
            out.extend(chunk)
    return out


def deduplicate_candidates(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_arxiv: dict[str, dict[str, Any]] = {}
    by_norm_title: dict[str, dict[str, Any]] = {}
    merged_list: list[dict[str, Any]] = []

    for it in raw_items:
        aid = str(it.get("arxiv_id") or "").strip()
        nt = _norm_title(it.get("title", ""))
        existing = (by_arxiv.get(aid) if aid else None) or (by_norm_title.get(nt) if nt else None)
        if existing is None:
            rec = dict(it)
            rec["sources"] = list(dict.fromkeys(it.get("sources", [])))
            rec["matched_queries"] = list(dict.fromkeys(it.get("matched_queries", [])))
            merged_list.append(rec)
            if aid:
                by_arxiv[aid] = rec
            if nt:
                by_norm_title[nt] = rec
        else:
            for s in it.get("sources", []):
                if s not in existing["sources"]:
                    existing["sources"].append(s)
            for q in it.get("matched_queries", []):
                if q and q not in existing["matched_queries"]:
                    existing["matched_queries"].append(q)
            if aid and not existing.get("arxiv_id"):
                existing["arxiv_id"] = aid
                existing["canonical_id"] = f"arXiv:{aid}"
                existing["url"] = f"https://arxiv.org/abs/{aid}"
                by_arxiv[aid] = existing
            if it.get("verified_via_arxiv_api"):
                existing["verified_via_arxiv_api"] = True
                existing["title"] = it["title"]
                if it.get("primary_category"):
                    existing["primary_category"] = it["primary_category"]
                    existing["categories"] = it.get("categories", [])
            if len(str(it.get("abstract") or "")) > len(str(existing.get("abstract") or "")):
                existing["abstract"] = it["abstract"]
            if it.get("venue") and (not existing.get("venue") or existing["venue"].startswith(("arXiv", "OpenAlex"))):
                if not str(it["venue"]).startswith("OpenAlex"):
                    existing["venue"] = it["venue"]
            if "p_accept_tfidf_sim" in it:
                existing["p_accept_tfidf_sim"] = max(float(existing.get("p_accept_tfidf_sim", 0.0)), float(it["p_accept_tfidf_sim"]))
            if "cited_by_count" in it:
                existing["cited_by_count"] = max(int(existing.get("cited_by_count", 0)), int(it["cited_by_count"]))

    # 按命中查询覆盖度 + P-Accept 相似度排序，确保最可疑撞车排最前，同时完整保留全量结果不丢任何条目
    merged_list.sort(
        key=lambda x: (
            len(x.get("matched_queries", [])),
            float(x.get("p_accept_tfidf_sim", 0.0)),
            1 if x.get("verified_via_arxiv_api") else 0,
        ),
        reverse=True,
    )
    return merged_list


def generate_q5_corpus_triplet_queries(
    benchmarks: list[str],
    domain_term: str = "evaluation",
    max_triplets: int = 12,
) -> list[str]:
    """门禁 G40 (Q5 · 被审语料/数据集三元组共现指纹查重)：
    针对元审计、基准对比或多基准论文（如同时覆盖 WorldGym, SIMPLER, Ctrl-World），自动枚举 3-数据集共现查询，
    防止仅搜抽象概念词而漏检同期使用相同基准组合的新上线论文（如 PR #5 漏检 Viola 2611.41627）。
    """
    cleaned: list[str] = []
    for b in benchmarks:
        s = b.strip().strip("\"'")
        if s and s.lower() not in {x.lower() for x in cleaned}:
            cleaned.append(s)
    if len(cleaned) < 2:
        return []
    term = (domain_term or "").strip()
    if len(cleaned) == 2:
        q = f'"{cleaned[0]}" "{cleaned[1]}"' + (f" {term}" if term else "")
        return [q]

    all_combos = list(itertools.combinations(cleaned, 3))
    # 均匀覆盖全部输入基准（若 C(N,3) > max_triplets，按步长抽样并确保每个基准至少出场）
    if len(all_combos) <= max_triplets:
        chosen = all_combos
    else:
        step = max(1, len(all_combos) // max_triplets)
        chosen = all_combos[::step][:max_triplets]

    out: list[str] = []
    for a, b, c in chosen:
        out.append(f'"{a}" "{b}" "{c}"')
        if term and len(chosen) <= 4:
            out.append(f'"{a}" "{b}" "{c}" {term}')
    return list(dict.fromkeys(out))[:max_triplets]


def render_compact_digest_md(payload: dict[str, Any], abstract_chars: int = 200) -> str:
    """生成 100% 覆盖全部去重候选文献的紧凑 Markdown 索引（~20-26 KB vs ~150 KB 原始 JSON），
    供双路独立 research 子代理零遗漏通览全量候选后再对高疑近邻精读全文/PDF/代码仓（零检索缩水）。
    """
    cands = payload.get("candidates") or []
    failed = payload.get("p_accept_venues_failed") or {}
    lines = [
        "# Prefetched Novelty Candidates Digest",
        f"- **Generated**: `{payload.get('generated_at', '')}` | **Queries**: `{payload.get('queries_executed', 0)}` | "
        f"**Raw Hits**: `{payload.get('raw_hits_before_dedup', 0)}` -> **Unique**: `{len(cands)}`",
        f"- **P-Accept Venues Scanned**: `{', '.join(payload.get('p_accept_venues_scanned') or []) or 'none'}`",
        "- **Full Metadata & Uncut Abstracts**: `novelty_prefetched_candidates.json` (read full abstracts/PDFs/OpenReview/code for top suspects)",
        "",
        "ID [category] date | venue | similarity (if available) | query hits | title. Missing abstract: check source.",
    ]
    if failed:
        lines.insert(3, "**P-Accept INCOMPLETE** " + ", ".join(f"{v} ({why})" for v, why in failed.items()))
    for idx, c in enumerate(cands, start=1):
        cid = c.get("canonical_id") or c.get("arxiv_id") or f"item_{idx}"
        cat = f" [{c['primary_category']}]" if c.get("primary_category") else ""
        pub = c.get("published") or "?"
        venue = c.get("venue") or "unknown"
        sim = f"|sim={float(c['p_accept_tfidf_sim']):.3f}" if "p_accept_tfidf_sim" in c else ""
        m_qs = c.get("matched_queries") or []
        title = " ".join(str(c.get("title") or "").split())
        abs_raw = " ".join(str(c.get("abstract") or "").split())
        lines.append(f"{idx}. {cid}{cat} {pub}|{venue}{sim}|q={len(m_qs)}|{title}")
        if abs_raw:
            lines.append("   " + abs_raw[:abstract_chars] + ("..." if len(abs_raw) > abstract_chars else ""))
    return "\n".join(lines) + "\n"


def build_novelty_audit_log(
    spec_source: str,
    out_dir_arg: str = "",
    stage_override: str = "",
    skip_online_verify: bool = False,
) -> int:
    """0-Output-Token 组装合规 <dir>/novelty_audit_log.json：
    Agent 仅需提供极简判定 JSON（文件或 '-' stdin：含 stage, verdict, openreview_attribution_clean, searchers, hits[id/overlap_level/cited/delta_boundary]），
    自动从同目录 novelty_prefetched_candidates.json（及对缺失 arXiv ID 自动调 G36 官方 API）回填精确标题、学科分类与出处，并当场调用 audit_preflight 校验 G14/G15/G18。
    """
    if spec_source.strip() == "-":
        raw_spec = sys.stdin.read()
        spec_base_dir = Path(out_dir_arg) if out_dir_arg else Path.cwd()
    else:
        sp = Path(spec_source)
        raw_spec = sp.read_text(encoding="utf-8")
        spec_base_dir = Path(out_dir_arg) if out_dir_arg else sp.parent

    spec = json.loads(raw_spec)
    target_dir = Path(out_dir_arg or spec.get("out_dir") or spec_base_dir)
    cand_path = target_dir / "novelty_prefetched_candidates.json"

    by_aid: dict[str, dict[str, Any]] = {}
    by_cid: dict[str, dict[str, Any]] = {}
    by_nt: dict[str, dict[str, Any]] = {}
    if cand_path.is_file():
        try:
            cdata = json.loads(cand_path.read_text(encoding="utf-8"))
            for c in cdata.get("candidates") or []:
                aid = str(c.get("arxiv_id") or "").strip()
                cid = str(c.get("canonical_id") or "").strip()
                nt = _norm_title(c.get("title", ""))
                if aid:
                    by_aid[aid] = c
                if cid:
                    by_cid[cid] = c
                if nt:
                    by_nt[nt] = c
        except Exception as exc:
            print(f"[warn] failed reading {cand_path}: {exc}", file=sys.stderr)

    raw_hits = list(spec.get("hits") or [])
    need_verify_aids: list[str] = []
    for h in raw_hits:
        raw_id = str(h.get("arxiv_id") or h.get("id") or h.get("canonical_id") or "").strip()
        m = ARXIV_ID_RE.search(raw_id)
        if m:
            aid = m.group(1)
            h["_parsed_aid"] = aid
            known = by_aid.get(aid)
            if not (known and known.get("verified_via_arxiv_api")) and not skip_online_verify:
                if aid not in need_verify_aids:
                    need_verify_aids.append(aid)

    verified_map: dict[str, dict[str, Any]] = {}
    if need_verify_aids:
        v_list = verify_arxiv_ids_batch(need_verify_aids)
        for v in v_list:
            if not v.get("exists"):
                print(
                    f"NOVELTY_BUILD_ERROR [G36]: arXiv ID '{v.get('arxiv_id')}' does NOT exist on official arXiv API! Refusing to write fabricated/typo ID.",
                    file=sys.stderr,
                )
                return 2
            verified_map[v["arxiv_id"]] = v

    hydrated_hits: list[dict[str, Any]] = []
    for h in raw_hits:
        aid = h.get("_parsed_aid") or ""
        raw_id = str(h.get("id") or h.get("canonical_id") or h.get("arxiv_id") or "").strip()
        nt = _norm_title(h.get("title", ""))
        src = (
            (by_aid.get(aid) if aid else None)
            or (by_cid.get(raw_id) if raw_id else None)
            or (by_nt.get(nt) if nt else None)
            or {}
        )
        v_info = verified_map.get(aid) or {}
        title = v_info.get("title") or src.get("title") or str(h.get("title") or "").strip()
        if not title:
            print(
                f"NOVELTY_BUILD_ERROR [G36]: Hit '{raw_id or aid}' has no official title in prefetched candidates or spec.",
                file=sys.stderr,
            )
            return 2
        prim_cat = v_info.get("primary_category") or src.get("primary_category") or str(h.get("primary_category") or "")
        venue = str(h.get("venue") or src.get("venue") or (f"arXiv ({prim_cat})" if prim_cat else "arXiv"))
        overlap = str(h.get("overlap_level") or "low").lower().strip()
        cited = bool(h.get("cited", overlap == "high"))
        rec: dict[str, Any] = {
            "arxiv_id": aid or raw_id,
            "canonical_id": f"arXiv:{aid}" if aid else (src.get("canonical_id") or raw_id or title[:40]),
            "title": title,
            "venue": venue,
            "primary_category": prim_cat,
            "published": v_info.get("published") or src.get("published") or str(h.get("published") or ""),
            "overlap_level": overlap,
            "cited": cited,
            "delta_boundary": str(h.get("delta_boundary") or "").strip(),
            "g36_verified": bool(v_info or src.get("verified_via_arxiv_api")),
        }
        if src.get("url") or aid:
            rec["url"] = src.get("url") or f"https://arxiv.org/abs/{aid}"
        hydrated_hits.append(rec)

    stage = (stage_override or str(spec.get("stage") or "ideation")).strip()
    entry: dict[str, Any] = {
        "stage": stage,
        "date": str(spec.get("date") or dt.date.today().isoformat())[:10],
        "idea_id": str(spec.get("idea_id") or ""),
        "verdict": str(spec.get("verdict") or "GREEN").upper().strip(),
        "openreview_attribution_clean": spec.get("openreview_attribution_clean"),
        "searchers": spec.get("searchers") or [],
        "hits": hydrated_hits,
    }
    if spec.get("summary"):
        entry["summary"] = str(spec["summary"]).strip()

    log_path = target_dir / "novelty_audit_log.json"
    existing_entries: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            old = json.loads(log_path.read_text(encoding="utf-8"))
            old_list = old if isinstance(old, list) else list(old.get("entries") or [old])
            existing_entries = [e for e in old_list if isinstance(e, dict) and e.get("stage") != stage]
        except Exception:
            existing_entries = []
    existing_entries.append(entry)
    _atomic_write_json(log_path, {"entries": existing_entries})

    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_preflight as ap_mod  # noqa: E402

    rep = ap_mod.Report(str(target_dir))
    ap_mod.check_novelty(target_dir, rep, required=True)
    non_red_errs = [e for e in rep.errors if "verdict RED" not in e]
    nq = sum(len(x.get("queries", [])) for x in (entry["searchers"] or []))
    if non_red_errs:
        print(f"NOVELTY_AUDIT_LOG_INVALID | path={log_path} | errors={len(non_red_errs)}", file=sys.stderr)
        for err in non_red_errs:
            print(f"  - {err}", file=sys.stderr)
        return 2

    tag = "NOVELTY_AUDIT_LOG_RED_STOP" if entry["verdict"] == "RED" else "NOVELTY_AUDIT_LOG_OK"
    print(
        f"{tag} | path={log_path} | stage={stage} | verdict={entry['verdict']} | "
        f"searchers={len(entry['searchers'])} | queries={nq} | hits={len(hydrated_hits)} | preflight_errors=0"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="三源无损并发查重预拉取器、紧凑全量摘要与 G36/查重日志零手抄组装器")
    ap.add_argument("--query", action="append", default=[], help="检索词（可重复传入任意多条，绝不限流缩水）")
    ap.add_argument("--queries-file", default="", help="包含检索词列表的 JSON 或每行一条的文本文件")
    ap.add_argument("--benchmarks", "--corpus-triplets", dest="benchmarks", default="", help="G40 Q5 数据集/被审系统名逗号分隔列表（>=3 个自动生成三元组共现指纹查询，如 'WorldGym,SIMPLER,Ctrl-World'）")
    ap.add_argument("--q5-term", default="evaluation", help="配合 --benchmarks 附加的领域锚词（默认 evaluation）")
    ap.add_argument("--max-q5-triplets", type=int, default=12, help="最多生成的 Q5 三元组查询条数（默认 12）")
    ap.add_argument("--title", default="", help="待查重课题英文标题（用于 P-Accept 5.7 万篇真录用库匹配）")
    ap.add_argument("--abstract", default="", help="待查重课题核心数学算子与方法摘要")
    ap.add_argument("--venues", default="ICML,RSS,IROS,CoRL,ICRA", help="P-Accept 扫描顶会列表，逗号分隔")
    ap.add_argument("--per-query", type=int, default=8, help="每条查询在单源拉取的返回数（默认 8）")
    ap.add_argument("--p-accept-top", type=int, default=10, help="每个目标顶会返回的真录用近邻数（默认 10）")
    ap.add_argument("--out-dir", default="", help="输出目录（自动同时写 novelty_prefetched_candidates.json 与 novelty_prefetched_digest.md）")
    ap.add_argument("--out-json", default="", help="自定义输出 JSON 路径")
    ap.add_argument("--verify-ids", default="", help="逗号分隔的 arXiv ID 列表，执行单次批量 G36 官方 API 核验")
    ap.add_argument("--build-audit-log", default="", help="从极简判定 spec JSON 路径（或 '-' 读 stdin）自动回填 G36 精确标题并组装合规 novelty_audit_log.json")
    ap.add_argument("--stage", default="", help="配合 --build-audit-log 覆盖 stage (ideation|gateA|freeze|pre_deadline)")
    ap.add_argument("--skip-online-verify", action="store_true", help="离线单测专用：跳过对未缓存 arXiv ID 的在线 API 补查")
    ap.add_argument("--rebuild-digest", default="", help="从已存在的 novelty_prefetched_candidates.json 或目录原地生成紧凑 novelty_prefetched_digest.md")
    ap.add_argument("--print-top", type=int, default=20, help="终端打印前 N 条高重合摘要索引（磁盘 JSON 与 digest.md 始终保存 100%% 全量）")
    args = ap.parse_args()

    if args.rebuild_digest:
        rp = Path(args.rebuild_digest)
        jpath = rp / "novelty_prefetched_candidates.json" if rp.is_dir() else rp
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        dpath = jpath.with_name("novelty_prefetched_digest.md")
        _atomic_write_text(dpath, render_compact_digest_md(payload))
        print(f"DIGEST_REBUILT | candidates={len(payload.get('candidates') or [])} | saved={dpath} ({dpath.stat().st_size} B)")
        return 0

    if args.build_audit_log:
        return build_novelty_audit_log(
            args.build_audit_log,
            out_dir_arg=args.out_dir,
            stage_override=args.stage,
            skip_online_verify=bool(args.skip_online_verify),
        )

    if args.verify_ids:
        ids = [x.strip() for x in args.verify_ids.split(",") if x.strip()]
        verified = verify_arxiv_ids_batch(ids)
        if args.out_json:
            _atomic_write_json(Path(args.out_json), {"verified": verified})
        print(json.dumps(verified, ensure_ascii=False, indent=2))
        return 0

    queries = list(args.query)
    if args.queries_file:
        qf = Path(args.queries_file)
        raw_txt = qf.read_text(encoding="utf-8")
        if qf.suffix.lower() == ".json":
            loaded = json.loads(raw_txt)
            if isinstance(loaded, list):
                queries.extend(str(x) for x in loaded)
            elif isinstance(loaded, dict):
                for v in loaded.values():
                    if isinstance(v, list):
                        queries.extend(str(x) for x in v)
        else:
            queries.extend(ln.strip() for ln in raw_txt.splitlines() if ln.strip() and not ln.startswith("#"))
    q5_queries: list[str] = []
    if args.benchmarks:
        b_list = [x.strip() for x in args.benchmarks.split(",") if x.strip()]
        q5_queries = generate_q5_corpus_triplet_queries(b_list, domain_term=args.q5_term, max_triplets=args.max_q5_triplets)
        queries.extend(q5_queries)
    queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))

    t0 = time.monotonic()
    collected: list[dict[str, Any]] = []
    errors: list[str] = []

    # arXiv 官方建议避免同 IP 瞬间过高并发，使用 3 路温和并发 + OpenAlex 6 路并发
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fut_oa = {ex.submit(fetch_openalex_query, q, args.per_query): f"openalex:{q}" for q in queries}
        for fut, tag in fut_oa.items():
            try:
                collected.extend(fut.result())
            except Exception as exc:
                errors.append(f"{tag} -> {str(exc)[:100]}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_ax = {ex.submit(fetch_arxiv_query, q, args.per_query): f"arxiv:{q}" for q in queries}
        for fut, tag in fut_ax.items():
            try:
                collected.extend(fut.result())
            except Exception as exc:
                errors.append(f"{tag} -> {str(exc)[:100]}")

    venues = list(dict.fromkeys(v.strip().upper() for v in args.venues.split(",") if v.strip()))
    if not (args.title.strip() or args.abstract.strip()):
        venues = []
    failures: dict[str, str] = {}
    p_acc_items = fetch_p_accept_local(args.title, args.abstract, venues, top_k=args.p_accept_top, failures=failures)
    errors.extend(f"p_accept:{v} -> {why}" for v, why in failures.items())
    collected.extend(p_acc_items)

    # 对 OpenAlex 中带 arXiv ID 但尚未经 arXiv API 获取学科分类的条目，自动做一次批量 G36 官方 API 补核！
    unverified_aids = [
        it["arxiv_id"] for it in collected if it.get("arxiv_id") and not it.get("verified_via_arxiv_api")
    ]
    if unverified_aids:
        try:
            v_batch = verify_arxiv_ids_batch(unverified_aids)
            v_map = {x["arxiv_id"]: x for x in v_batch if x.get("exists")}
            for it in collected:
                aid = it.get("arxiv_id")
                if aid in v_map:
                    it["verified_via_arxiv_api"] = True
                    it["title"] = v_map[aid]["title"]
                    it["primary_category"] = v_map[aid]["primary_category"]
                    it["categories"] = v_map[aid]["categories"]
        except Exception as exc:
            errors.append(f"g36_batch_verify -> {str(exc)[:100]}")

    deduped = deduplicate_candidates(collected)
    elapsed = round(time.monotonic() - t0, 2)

    out_path: Path | None = None
    if args.out_json:
        out_path = Path(args.out_json)
    elif args.out_dir:
        out_path = Path(args.out_dir) / "novelty_prefetched_candidates.json"

    payload = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "queries_executed": len(queries),
        "queries": queries,
        "q5_corpus_triplet_queries": q5_queries,
        "p_accept_venues_scanned": [v for v in venues if v not in failures],
        "p_accept_venues_failed": failures,
        "raw_hits_before_dedup": len(collected),
        "unique_candidates_count": len(deduped),
        "transient_warnings": errors,
        "candidates": deduped,
    }
    digest_path: Path | None = None
    if out_path is not None:
        _atomic_write_json(out_path, payload)
        digest_path = out_path.with_name("novelty_prefetched_digest.md")
        _atomic_write_text(digest_path, render_compact_digest_md(payload))

    print(
        f"BATCH_NOVELTY_{'PARTIAL' if errors else 'OK'} | queries={len(queries)} | raw_hits={len(collected)} -> unique={len(deduped)} | "
        f"warnings={len(errors)} | p_accept_failed={','.join(failures) or '-'} | "
        f"elapsed={elapsed}s | saved={out_path or 'stdout_only'} | digest={digest_path or 'none'}"
    )
    for idx, c in enumerate(deduped[: args.print_top], start=1):
        cat_tag = f"[{c['primary_category']}]" if c.get("primary_category") else ""
        sim_tag = f" sim={c['p_accept_tfidf_sim']:.3f}" if "p_accept_tfidf_sim" in c else ""
        print(
            f"  {idx:>2}. {c['canonical_id']} {cat_tag} ({c.get('published','')}, {c.get('venue','')}{sim_tag}, "
            f"q_hits={len(c.get('matched_queries',[]))}) | {c['title'][:95]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
