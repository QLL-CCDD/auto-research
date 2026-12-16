# 远端 Colab（g1）Git 分支派单与收果协议

`scripts/offline_queue/colab_remote.py` 提供本地执行子代理与远端 Colab（g1）Runner 之间的纯 Git 分支异步算力桥接。本通道与本机浏览器 CDP Colab 路径（`scripts/offline_queue/run_remote_experiment.py --node colab`）相互独立、互不覆盖。

## 1. 分支与目录协议

1. **派单（`colab-jobs/<job_id>`）**
   - `job_id` 仅允许 `[A-Za-z0-9_-]`，建议命名 `<课题ID>_<stage>_<yyyymmddHHMM>`（例如 `NV805_probe_202612161715`）。
   - 以已推送到远端且本地工作树干净的 40 位提交 `source_sha` 为唯一父提交，通过临时 `GIT_INDEX_FILE` 只新增一个提交（不切换本地分支、不触碰工作树），唯一新增路径为 `colab_bridge/jobs/<job_id>/job.json`，推送到远端 `refs/heads/colab-jobs/<job_id>`。
   - `job.json` 固定包含 12 个字段（UTF-8 无 BOM）：
     - `job_id`：任务唯一标识
     - `source_sha`：40 位小写十六进制源码提交 SHA
     - `experiment_dir`：仓库内实验目录相对路径（如 `experiments/<slug>`）
     - `gpu`：首选 GPU 型号（如 `L4`、`A100`、`T4`）
     - `gpu_fallback`：备选 GPU 数组（如 `["T4"]`）
     - `timeout_min`：远端运行超时分钟数（正整数）
     - `required_env`：所需远端环境变量**名称**数组（严禁写入密钥值或 `=`）
     - `setup_cmd`：依赖安装命令
     - `smoke_cmd`：快速冒烟自检命令
     - `run_cmd`：正式实验命令（产出写到 `$OUT_DIR`）
     - `artifacts`：需从 `$OUT_DIR` 收回的相对路径数组（如 `["result.json"]`）
     - `done_criteria`：完成判据（如 `{"file": "result.json", "require_keys": ["comparison"]}`）

2. **取消（`colab-jobs/<job_id>` 追加 `CANCEL`）**
   - 向远端 `colab-jobs/<job_id>` 分支追加一个提交，新增 `colab_bridge/jobs/<job_id>/CANCEL`。已带 `CANCEL` 标记的任务在本地 `collect` 时一律拒收。

3. **等待（零模型调用）**
   - 每 60 秒执行一次 `git -c http.sslBackend=openssl ls-remote <remote> refs/heads/colab-results/<job_id>`。
   - 检测到结果分支立即返回 `0`；超时返回退出码 `3`，不删除任何本地或远端分支及文件。

4. **收果（`colab-results/<job_id>`）**
   - 远端推送 `colab-results/<job_id>`，内容严格限定在 `colab_bridge/results/<job_id>/` 下（含 `status.json`、三份日志与产出文件）。
   - 本地 `collect` 同时拉取 `colab-jobs/<job_id>` 与 `colab-results/<job_id>`，逐项核对：
     1. 派单分支未出现 `CANCEL`；
     2. 结果分支未修改 `colab_bridge/results/<job_id>/` 以外的任何路径；
     3. `status.json` 的 `job_id`、`source_sha` 与派单 `job.json` 完全一致，且 `status == "completed"`（`blocked` / `failed` / `timeout` 等均返回非 `0`）；
     4. 所有声明 `artifacts` 均存在（`.json` 无 BOM 且合法），且 `done_criteria` 指定文件包含全部非空 `require_keys`。
   - 仅当以上校验全部通过才返回 `0`，原子复制 `artifacts` 到 `<experiment_dir>/results/`，并将 `status.json`（及三份日志）保留在 `<experiment_dir>/results/colab_remote/<job_id>/status.json` 作为可追溯凭证。

## 2. 标准调用流程

```powershell
Set-Location c:\Users\33539\Desktop\auto\auto-research

# 1) 派单（仅受托探索子进程设置 AUTO_RESEARCH_MODE=explore；首次探针传 --stage probe）
$env:AUTO_RESEARCH_MODE = "explore"
python -X utf8 scripts/offline_queue/colab_remote.py submit `
  --job-id NV805_probe_202612161715 `
  --dir experiments/nv8_05_state_action_contractive_dsal `
  --stage probe `
  --gpu L4 --gpu-fallback T4 `
  --timeout-min 60 `
  --run-cmd 'python -u experiments/nv8_05_state_action_contractive_dsal/run_probe.py --out_json "$OUT_DIR/result.json"' `
  --done-file result.json --require-key comparison

# 2) 零 Token 后台等待（执行子代理用 run_command: WaitMsBeforeAsync=1000, NotificationTimeoutSeconds=14400）
python -X utf8 scripts/offline_queue/colab_remote.py wait --job-id NV805_probe_202612161715 --timeout-sec 14400

# 3) 校验并收回结果到 experiments/<dir>/results/
python -X utf8 scripts/offline_queue/colab_remote.py collect --job-id NV805_probe_202612161715

# 4) 如需取消在途任务
$env:AUTO_RESEARCH_MODE = "explore"
python -X utf8 scripts/offline_queue/colab_remote.py cancel --job-id NV805_probe_202612161715 --reason "superseded"
```

## 3. 退出码约定

- `0`：操作成功（`submit` 已推送派单 / `wait` 已检测到结果分支 / `collect` `status=completed` 且校验通过已落盘 / `cancel` 已推送取消标记）。
- `1`：运行时或验收失败（`collect` 发现 `blocked`/`failed`/`timeout`、缺文件、网络或 Git 失败）。
- `2`：门禁或契约拒绝（未设 `AUTO_RESEARCH_MODE=explore`、预检未过、工作树不干净、`source_sha` 未推送、重复 `job_id`、`source_sha` 不匹配、参数越界）。
- `3`：`wait` 达到等待上限超时（保留原状，可续等或排查，不删任何分支/文件）。
