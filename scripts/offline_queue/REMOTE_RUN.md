# 已连接远端的单次派单与收果

办公机优先从当前仓库运行。Windows 独立副本需一起更新本目录的 Python 文件，旁边保留同级的 `auto-research/` 与 `colab-grabber/`。不要替换在跑进程。这里的 `--node colab` 指办公机浏览器的本地 CDP，需有一个已连接的 Colab 标签页、已加载 grabber 和专用的首个代码单元，执行时会清空并重写该单元（`colab_exec.py status` 仅读状态）。远端 g1 算力池（`boden-4090d` 个人配额上限 3 卡，与远端 Colab `colab-g1` / `colab-g4` / `colab-l4` / `colab-t4`，池内仅 `G4/L4/T4`）已通过路径 A 统一接入 `run_remote_experiment.py`：`--node auto` 按“`l40s-1`（队列无 pending 时）→ 本机空闲 CDP `colab` → 远端 `boden-4090d`（活跃 `boden-4090d` 在途单 `< 3`）→ `colab-g1`（平台 Colab 不设张数上限，执行端只在有派单时开机、没有空闲 Colab 时排队）”顺序自动选卡，通过 `colab_remote.py` 的临时 `GIT_INDEX_FILE` 按 `.gitattributes` 规范化 LF 后**仅将当前实验目录与显式 `--extra-upload` 文件**（单文件 `≤20 MiB`、合计 `≤50 MiB`）推至 `colab-src/<job_id>` 并派发 `colab-jobs/<job_id>`（`boden-4090d` 默认携带 `"env": "sim311"` 复用预装共享 venv；不触碰本地 `HEAD` 与其他课题未入库文件，支持 `.pending` 超时续等与 `:8765` 登记；同实验全对比臂须守 `G12` 同卡跑完，底层协议见 `docs/COLAB_REMOTE.md`）。

在已授权的探索任务中，示例先用 `--dry-run`。调研、只读审核和写稿流程不调用此命令。

### Git 桥的派单、续收与冻结检查

- 科学预检与 `--dry-run` 无法证明远端写权限。真正新派前，桥接脚本对目标作业分支和需要推送的源码分支执行非交互 `git push --dry-run --porcelain`。认证失败、超时或响应不明确时不推送。这个检查不能预判真实推送时的分支保护规则、服务端钩子或网络中断。
- 统一运行器在原结果路径旁独占创建 `<结果>.dispatch`，记录本地派单身份。`CHECKING`、`NOT_DISPATCHED`、`SOURCE_UNCONFIRMED`、`JOB_UNCONFIRMED`、`SUBMITTED`、`HARVESTED` 分别表示检查中、检查未通过、源码阶段未确认、作业推送未确认、已提交和已核验收果。这是传输进度，不是结算证明。未确认的推送和无法核验的结果都需保留原记录和已有 `.pending`。不凭占位缺失推断未派，不换输出路径重试同一任务。
- 对同一路径，再次调用不会从 `.dispatch` 自动新派。已有 `.pending` 时按原指纹、原节点和原作业续收。已完成后重复执行也会被拦截。已有旧任务没有 `.dispatch` 时，原 `.pending` 仍可续收。经授权续收时应使用原命令加 `--resume-only`，缺占位直接拒绝，不回落到新派。此选项会尝试收果，不用于只读核查。
- 对冻结的 probe 或 confirm，运行 `python -X utf8 scripts/offline_queue/inspect_dispatch.py --claim <原阶段.claim.json> [--local-json <原结果路径>]`。工具只读取本地文件，输出身份校验、证据摘要和缺失项。退出 0 表示生成报告，2 表示有冲突或无法读取。两者均保留冻结。宿主与传输的 attempt 是不同身份，提供路径不能证明两者匹配。另需由授权端核实远端作业、版本、实际费用和预算，禁止据此改写 claim、订单、回执或额度。

```powershell
$env:AUTO_RESEARCH_MODE = "explore"
python -X utf8 scripts/offline_queue/run_remote_experiment.py --dir experiments/<dir> --script run_probe.py --stage probe --script-args "--out_json {out}" --remote-json result.json --require-key comparison --task <ID>_probe --node colab --dry-run
```

- 首次探针传 `--stage probe`，允许尚无结果清单，仍检查查新记录和已有清单。默认 `--stage confirm` 要求完整的 `audit_manifest.json`。
- 按实际脚本改输出参数名。`{out}` 会替换为此次任务的独立绝对路径，`--remote-dir` 是父目录。输入文件平铺在运行目录。远端校验哈希后，将已上传的 `tier1_harness.py` 和 `stage0_3d_runners.py` 硬链接到带 `__init__.py` 的 `experiments/common/`，兼容两种导入路径。其他依赖用 `--extra-upload`。固定写到其他目录、依赖完整项目结构或从旧输出续跑的脚本需先由本地适配。
- 上卡前严格预检一次。`auto` 只在 `l40s-1`、本机 CDP Colab、boden 与平台 Colab 之间选（顺序见上），远端状态读不到就退出；办公机其他直连卡只能显式指定。需由办公机配置 GPU Manager 并确认登记正常。已有浏览器、调度服务和远端依赖不会随 PR 部署。
- 等待零模型调用。只有本次 `REMOTE_JOB_HARVESTED` 且进程返回 0 才交下游。按任务重复指定 `--require-key` 校验必需的顶层字段，默认只确认完整传输和非空 JSON 容器。实验成败留给结果审核。默认短回执，可选 `--summarize`（需 NumPy）。
- P81 的 `run_p81_vlarl_cf.py` 在多阶段反复保存，最终 `comparison` 含 `STOP_FALSIFIED` 仍可正常收回。W2-01 的 `summary_p86_falsified.md` 记载 P83 任务提前中止，已有 `part2_methods` 可供复盘，不能冒充完整的 `comparison`。
- 等待超时返回 3，不杀进程，不向 GPU Manager 报结束。启动确认丢失、回执缺失或下载损坏也保留 `<结果>.pending` 和原结果。文件记录任务、节点、attempt、远端目录、请求指纹和已知 PID 或队列 job。Colab 仅备份最近 8 KiB 日志，完整日志在远端 `run.log`，队列任务走原日志。
- **同一办公机、同一结果路径续收**，原命令加 `--resume-only`，可以调大 `--max-wait`。有占位时直接等原任务，`auto` 不重选节点，PID 未知时只等该目录的 `.done`。输入内容、节点或参数冲突及并发领取返回 2。Git 桥仅在验证收果后移除 `.pending`，保留 `.dispatch`。无上述记录时，普通命令可能新派单。
- 旧格式、损坏的占位或远端永久丢失回执时，先核对远端目录、PID 或队列记录，确认远端任务和本地收果进程均已结束，再归档占位并核销管理器记录。不要仅凭本地等待超时删占位或换输出路径重跑。不同办公机和不同结果路径之间没有全局互斥。

离线回归运行 `python -X utf8 tests/test_remote_bridge.py`。Linux/macOS 可执行本地文件复制子进程来回放完整收果，Windows 跳过需要 bash 的部分。测试不访问浏览器、GPU 或真实队列。
