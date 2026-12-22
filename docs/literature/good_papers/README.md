# ICLR 2027 好论文调研库（单卡可复现精华池）

本目录同步了 Auto-Research 看板 **「★ 好论文调研」** 模块的全部轻量级结构化数据与交互画册，换机 `git pull` 即可直接使用，无需重新抓取 860 MB OpenReview 原始包。

## 目录结构
- `iclr2027_good_papers.json.gz`（1143.6 KB）：全量 **1631 篇**单卡可复现精华论文的链接（OpenReview / PDF）、多维评分、中英文分类、核心 Idea、痛点、方法、审稿局限与迁移切口。
- `iclr2027_top97_zh.md`（215.5 KB）：**95 篇**最顶层高分论文的深度中文精读总表（可在 GitHub 直接阅读与点链接）。
- `booklets/*.html`：4 册按 `idea-overview` 规范制作的交互式 SVG 原理图精读画册（2 册具身单卡 + 2 册非具身核心 DL）。
- `deleted_ids.json`：你在看板中手动点击「🗑 删除」移出的论文 ID 列表（支持跨设备同步与回收站恢复）。
- `filtered_meta.json`：从原始 5,893 篇中稿 ≥3.0 论文中自动剔除 4262 篇（纯 VLA / 大算力 WAM & LLM / 无关垂直领域 / 触觉与特殊硬件）的过滤统计。

## 如何使用
运行 `dashboard/open_dashboard.cmd` 或 `python dashboard/server.py` 打开 `http://127.0.0.1:8768`，点击左侧 **「★ 好论文调研」** 即可浏览、筛选、收藏、删除或恢复。
