# 各子对话的本地脚本（原在 still.fail station，2026-12-11 关站前收集）

这些脚本没有进 `Shiki42/a2r` 仓库，是扫描、探针、渲染、建库预览用的一次性工具。路径和机器名是写死的，用之前先改。

- `A-shared-1010/`：共用资产烘焙 `build_microwave_assets.py`、门锁台架 `latch_bench.py`、C2 与覆盖扫描（`c2*.py`、`mw_scan.py`、`boxsearch.py`）、高清渲染 `hd_render.py` / `run_render_ql2.sh`、建库预览 `bank_preview_1010.py`，以及 #1010 / #1102 的 PR 正文草稿。
- `B-1013/`：扩框扫描（`widen_*.py`、`reach_scan_*.py`）、验收作业脚本（`val*.sh`、`job*.sh`）、失败分析（`fail_an.py`、`trace_an.py`）、渲染 `hd_render_1013*.py` / `render*.sh`、`bank_preview.py`、关门台架 `close_bench.py`。
- `C-1011/`：碗与炉框的可行性扫描（`scan_*.py`、`feas.py`、`boxes*.py`、`region.py`）、诊断脚本、`door_probe.patch`。
- `D-1015/`：补 START 键 `add_start_button.py`、面板贴图 `panel_uv.py`、扩框扫描 `scan.py`、渲染 `run_render.sh`、建库预览 `bank_preview.py`、报告生成 `make_report.py`，以及 `validate5b.json`（最终验收结果）。
