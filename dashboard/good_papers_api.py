"""High-speed read-only query API for ICLR 2027 Good Papers Survey (avg >= 3.0)."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
from typing import Any


class GoodPapersIndex:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.repo_data_dir = repo_root / "docs" / "literature" / "good_papers"
        self.scratch_data_dir = repo_root / "_scratch" / "good-papers"
        self.index_gz_path = self.repo_data_dir / "iclr2027_good_papers.json.gz"
        self.index_path = self.scratch_data_dir / "iclr2027_good_papers.json"
        self.fallback_index_path = self.scratch_data_dir / "iclr2027_base_index.json"
        self.details_path = self.scratch_data_dir / "iclr2027_details.json"
        self.deleted_path = self.repo_data_dir / "deleted_ids.json"
        self.legacy_deleted_path = self.scratch_data_dir / "deleted_ids.json"
        self.repo_booklets_path = self.repo_data_dir / "booklets.json"
        self.overview_catalog_path = repo_root / "_scratch" / "idea-overview" / "catalog.json"

        self._rows: list[dict[str, Any]] = []
        self._search_blobs: list[str] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._mtime: float = -1.0
        self._active_src: str = ""
        self._details: dict[str, Any] | None = None
        self._details_mtime: float = -1.0

    def _load_deleted_set(self) -> set[str]:
        target = self.deleted_path if self.deleted_path.is_file() else self.legacy_deleted_path
        if not target.is_file():
            return set()
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return set(str(x) for x in data)
            if isinstance(data, dict):
                return set(str(x) for x in (data.get("ids") or []))
        except Exception:
            pass
        return set()

    def _save_deleted_set(self, ids: set[str]) -> None:
        payload = json.dumps({"ids": sorted(ids)}, ensure_ascii=False, indent=2) + "\n"
        self.repo_data_dir.mkdir(parents=True, exist_ok=True)
        self.deleted_path.write_text(payload, encoding="utf-8")
        if self.scratch_data_dir.is_dir():
            try:
                self.legacy_deleted_path.write_text(payload, encoding="utf-8")
            except Exception:
                pass

    def delete_paper(self, paper_id: str) -> dict[str, Any]:
        self._ensure_loaded()
        if paper_id not in self._by_id:
            return {"ok": False, "error": "Paper not found"}
        deleted = self._load_deleted_set()
        deleted.add(paper_id)
        self._save_deleted_set(deleted)
        return {"ok": True, "id": paper_id, "deleted_count": len(deleted)}

    def restore_paper(self, paper_id: str | None = None, restore_all: bool = False) -> dict[str, Any]:
        deleted = self._load_deleted_set()
        if restore_all:
            deleted.clear()
        elif paper_id:
            deleted.discard(paper_id)
        self._save_deleted_set(deleted)
        return {"ok": True, "id": paper_id, "deleted_count": len(deleted)}

    def _active_index_path(self) -> Path | None:
        if self.index_gz_path.is_file():
            return self.index_gz_path
        if self.index_path.is_file():
            return self.index_path
        if self.fallback_index_path.is_file():
            return self.fallback_index_path
        return None

    def _ensure_loaded(self) -> None:
        path = self._active_index_path()
        if not path:
            self._rows = []
            self._search_blobs = []
            self._by_id = {}
            self._mtime = -1.0
            self._active_src = ""
            return
        mt = path.stat().st_mtime
        if mt == self._mtime and str(path) == self._active_src and self._rows:
            return
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                rows = json.load(f)
        else:
            rows = json.loads(path.read_text(encoding="utf-8"))
        self._rows = rows
        self._by_id = {r["id"]: r for r in rows}
        self._search_blobs = [
            " ".join(
                str(x or "")
                for x in (
                    r.get("id"),
                    r.get("title"),
                    r.get("title_zh"),
                    r.get("area_zh"),
                    r.get("primary_area"),
                    r.get("sub_domain"),
                    r.get("core_idea"),
                    r.get("problem"),
                    r.get("method"),
                    r.get("limitations"),
                    r.get("transfer_ideas"),
                    " ".join(r.get("keywords") or []),
                )
            ).lower()
            for r in rows
        ]
        self._mtime = mt
        self._active_src = str(path)

    def _get_details_map(self) -> dict[str, Any]:
        if not self.details_path.is_file():
            return {}
        mt = self.details_path.stat().st_mtime
        if self._details is not None and mt == self._details_mtime:
            return self._details
        self._details = json.loads(self.details_path.read_text(encoding="utf-8"))
        self._details_mtime = mt
        return self._details

    def _load_booklets(self) -> list[dict[str, Any]]:
        if self.repo_booklets_path.is_file():
            try:
                data = json.loads(self.repo_booklets_path.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return data
            except Exception:
                pass
        if not self.overview_catalog_path.is_file():
            return []
        try:
            cat = json.loads(self.overview_catalog_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        books = []
        for key, row in cat.items():
            if not key.startswith("good-papers-"):
                continue
            books.append(
                {
                    "key": key,
                    "title": row.get("title", key),
                    "headline": row.get("headline", ""),
                    "date": row.get("date", ""),
                    "topics": row.get("topics") or [],
                    "url": f"/api/file?path=_scratch/idea-overview/{key}.html",
                }
            )
        order = {
            "good-papers-embodied-wam": 0,
            "good-papers-embodied-ctrl": 1,
            "good-papers-nonemb-rl-gen": 2,
            "good-papers-nonemb-llm-sys": 3,
        }
        books.sort(key=lambda x: (order.get(x["key"], 99), x["key"]))
        return books

    def get_stats(self) -> dict[str, Any]:
        self._ensure_loaded()
        deleted = self._load_deleted_set()
        rows = [r for r in self._rows if r["id"] not in deleted]
        total = len(rows)
        emb = sum(1 for r in rows if r.get("is_embodied"))
        non_emb = total - emb
        curated = sum(1 for r in rows if r.get("curated"))
        curated_emb = sum(1 for r in rows if r.get("curated") and r.get("is_embodied"))
        curated_non = curated - curated_emb
        ge_325 = sum(1 for r in rows if float(r.get("rating_avg") or 0) >= 3.25 - 1e-6)
        ge_350 = sum(1 for r in rows if float(r.get("rating_avg") or 0) >= 3.50 - 1e-6)
        eq_400 = sum(1 for r in rows if float(r.get("rating_avg") or 0) >= 3.999)

        area_counts = Counter(r.get("area_zh") or "未分类" for r in rows)
        area_emb = Counter(r.get("area_zh") or "未分类" for r in rows if r.get("is_embodied"))
        areas = [
            {"area_zh": a, "total": c, "embodied": area_emb.get(a, 0)}
            for a, c in area_counts.most_common()
        ]
        sub_counts = Counter(r.get("sub_domain") or "其他" for r in rows)
        sub_domains = [{"name": k, "total": v} for k, v in sub_counts.most_common(30)]

        fmeta_path = (
            self.repo_data_dir / "filtered_meta.json"
            if (self.repo_data_dir / "filtered_meta.json").is_file()
            else self.scratch_data_dir / "filtered_meta.json"
        )
        filter_summary = None
        if fmeta_path.is_file():
            try:
                fm = json.loads(fmeta_path.read_text(encoding="utf-8"))
                filter_summary = {
                    "original_total": fm.get("original_total"),
                    "kept_total": fm.get("kept_total"),
                    "dropped_total": fm.get("dropped_total"),
                    "drop_reasons": fm.get("drop_reasons") or {},
                }
            except Exception:
                filter_summary = None

        return {
            "ok": True,
            "venue": "ICLR 2027",
            "snapshot_date": "2026-12-20",
            "scale_note": "已按单卡算力（24G–48G / ≤48 GPUh）硬过滤：剔除纯 VLA、大算力 WAM/视频预训练、大算力 LLM/MLLM/文生图视频底模及与深度学习/具身无关的垂直领域。",
            "filter_summary": filter_summary,
            "counts": {
                "total": total,
                "embodied": emb,
                "non_embodied": non_emb,
                "curated": curated,
                "curated_embodied": curated_emb,
                "curated_non_embodied": curated_non,
                "ge_325": ge_325,
                "ge_350": ge_350,
                "eq_400": eq_400,
                "deleted": len(deleted),
            },
            "areas": areas,
            "sub_domains": sub_domains,
            "booklets": self._load_booklets(),
        }

    def query_list(
        self,
        *,
        scope: str = "all",
        area: str = "",
        sub_domain: str = "",
        min_score: float = 3.0,
        q: str = "",
        sort: str = "curated_score",
        ids: list[str] | None = None,
        page: int = 1,
        page_size: int = 24,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        deleted = self._load_deleted_set()
        tokens = [t for t in (q or "").strip().lower().split() if t]
        id_set = set(ids) if ids is not None else None

        matched: list[dict[str, Any]] = []
        for idx, r in enumerate(self._rows):
            is_del = r["id"] in deleted
            if scope == "deleted":
                if not is_del:
                    continue
            else:
                if is_del:
                    continue
            if id_set is not None and r["id"] not in id_set:
                continue
            if scope == "embodied" and not r.get("is_embodied"):
                continue
            elif scope == "non_embodied" and r.get("is_embodied"):
                continue
            elif scope == "curated" and not r.get("curated"):
                continue
            elif scope == "curated_embodied" and not (r.get("curated") and r.get("is_embodied")):
                continue
            elif scope == "curated_non_embodied" and not (r.get("curated") and not r.get("is_embodied")):
                continue

            if scope != "deleted":
                if area and r.get("area_zh") != area:
                    continue
                if sub_domain and r.get("sub_domain") != sub_domain:
                    continue
                if float(r.get("rating_avg") or 0) < min_score - 1e-6:
                    continue
            if tokens:
                blob = self._search_blobs[idx]
                if not all(tok in blob for tok in tokens):
                    continue
            matched.append(r)

        if sort == "score":
            matched.sort(key=lambda r: (-float(r.get("rating_avg") or 0), -(r.get("soundness_avg") or 0), -int(r.get("num_reviews") or 0), r.get("rank", 99999)))
        elif sort == "soundness":
            matched.sort(key=lambda r: (-(r.get("soundness_avg") or 0), -float(r.get("rating_avg") or 0), r.get("rank", 99999)))
        elif sort == "reviews":
            matched.sort(key=lambda r: (-int(r.get("num_reviews") or 0), -float(r.get("rating_avg") or 0), r.get("rank", 99999)))
        else:
            # curated_score: deep Chinese curated papers first, then rating_avg descending
            matched.sort(key=lambda r: (0 if r.get("curated") else 1, -float(r.get("rating_avg") or 0), -(r.get("soundness_avg") or 0), r.get("rank", 99999)))

        total = len(matched)
        page_size = max(1, min(100, int(page_size)))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(total_pages, int(page)))
        start = (page - 1) * page_size
        items = matched[start : start + page_size]

        return {
            "ok": True,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }

    def get_detail(self, paper_id: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        row = self._by_id.get(paper_id)
        if not row:
            return None
        details_map = self._get_details_map()
        extra = details_map.get(paper_id) or {}
        return {
            **row,
            "abstract": extra.get("abstract", ""),
            "metareview": extra.get("metareview", ""),
            "reviews": extra.get("reviews", []),
        }
