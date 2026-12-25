# `scripts/controller_v14` — 代码目录与运行态解耦说明

## 目录职责分离
- **代码与文档/模板目录（受 Git 跟踪）**：`scripts/controller_v14/`（文档内简写 `C`）。
- **运行态目录（永不入库）**：`_scratch/codex_a2r_physics_20261218/controller_v14/`（文档内简写 `M`，通过 `controller_paths.runtime_root()` 定位）。
  - 所有课题状态 `general/<TOPIC>/`、`agy_create_intents/`、`bindings.json`、`renewal_20261219/` 及同级 `core_review/` / `A2R-*` 均保留在 `_scratch/codex_a2r_physics_20261218/`，禁止写入本目录。
  - **文档相对链接约定**：本目录内文档（如 `mother_plan.md`、`continuity.md`、`retention.md`、`core_checkpoint.md`、`token_efficiency.md`、`stage_review.md`、`general_docs/*.md`）中指向历史/运行态材料的相对链接（`plans/*`、`renewal_20261219/*`、`../core_review/*`、`../storage_20261221/*`、`../A2R-*`、`../dis_review_*` 等）**均相对于运行态目录 `M` 解析**，而非代码目录 `C`；指向仓库受控文档（`../../docs/*`、`../../../docs/*`）的链接相对本目录解析。

## 运行依赖与单测执行
- **Python 版本**：推荐 **Python ≥ 3.12**（`retention.py` 使用 `Path.is_junction`）。
- **依赖包**：`psutil`（`pulse.py` 使用）；`torch` + `numpy` 为可选依赖（无 `torch` 时 `test_training_checkpoint.py` 自动 skip，有 `torch` 时同时兼容 `python test_training_checkpoint.py` 与 `python -m unittest`）。
- **运行全部 14 套独立单测**（常规 `unittest discover -s tests` 仅覆盖顶层 `tests/`；本目录单测均固定加载仓库内 `scripts/offline_queue/gpt_bridge_host.py` 与 `gpu_queue.py`，不读部署副本 `../offline-queue`）：
  ```bash
  cd scripts/controller_v14
  python -X utf8 -m unittest discover -s . -p "test_*.py"
  ```

## 办公机上线与旧目录共存步骤
1. 合入 `main` 本身**不会**切换办公机生产宿主，需将 `scripts/offline_queue/gpt_bridge_host.py` 受控部署到 `../offline-queue/gpt_bridge_host.py` 后，宿主才优先从 `scripts/controller_v14` 加载代码（仍绑定 `_scratch/.../controller_v14` 运行态）。
2. 旧代码目录 `_scratch/codex_a2r_physics_20261218/controller_v14` 在已落盘的 `request.md` 全部收口前**必须保留**；已实测确认旧版 `_scratch/.../general_local.py` 通过 `from general import M` 固定使用运行态目录，不会将宿主的新常量 `GENERAL_CONTROLLER_DIR` 误作运行目录。
