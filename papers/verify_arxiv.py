#!/usr/bin/env python3
"""使用 arXiv Official API 按标题反查校验论文真实编号，杜绝搜索摘要幻觉导致的张冠李戴。"""
from __future__ import annotations

import json
import pathlib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

QUERIES = [
    ("RACE", 'ti:"Calibrated Cumulative Scoring"'),
    ("VLA_Proprio", 'ti:"Proprioceptive State" AND ti:"Vision-Language-Action"'),
    ("Flow_PG", 'ti:"Flow Policy Gradients"'),
    ("DemoSpeedup", 'ti:"DemoSpeedup"'),
    ("PolaRiS", 'ti:"PolaRiS"'),
    ("A2A_Flow", 'ti:"Action-to-Action Flow Matching"'),
    ("BID", 'ti:"Bidirectional Decoding" AND abs:robot'),
    ("ManiFlow", 'ti:"ManiFlow"'),
    ("Fabrica", 'ti:"Fabrica" AND abs:assembly'),
    ("ReinFlow", 'ti:"ReinFlow"'),
]

NS = {"a": "http://www.w3.org/2005/Atom"}


def main() -> None:
    found = []
    for tag, q in QUERIES:
        url = "http://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(q) + "&max_results=2"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "auto-research-verifier/1.0"})
            xml_data = urllib.request.urlopen(req, timeout=20).read()
            root = ET.fromstring(xml_data)
            entries = root.findall("a:entry", NS)
            print(f"[{tag}] {q}")
            for e in entries:
                aid = e.find("a:id", NS).text.split("/abs/")[-1]
                title = " ".join(e.find("a:title", NS).text.split())
                pub = e.find("a:published", NS).text[:10]
                print(f"   -> {aid} ({pub}) | {title}")
                found.append({"tag": tag, "id": aid, "published": pub, "title": title})
        except Exception as exc:
            print(f"[{tag}] ERR: {exc}")
    out = pathlib.Path(__file__).resolve().parent / "verified_lookup.json"
    out.write_text(json.dumps(found, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
