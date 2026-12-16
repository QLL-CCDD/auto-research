# Google Colab 自动排队抢 GPU 守护程序

零第三方 `pip` 依赖（纯 Python 标准库），通过本机 Chrome / Edge 原生 CDP 端口接管**任意** Google Colab Notebook，自动排队重试连接 GPU；抢到后播放系统提示音、弹出置顶提醒、自动运行单元格，并支持温和保活。

## 主要特性

1. **零额外依赖 & 独立持久登录态**
   - 直接调用本机已安装的 Chrome 或 Edge，并把用户数据保存在 `browser_profile/` 目录；
   - **只在首次运行时手动登录一次 Google 账号**，之后重新启动会自动保留登录态，不会干扰你日常使用的主浏览器。
2. **接管任意 Colab Notebook**
   - 启动时可命令行传 `--url <任意 Colab 链接>`；
   - 或直接运行 `start_grabber.cmd`：若浏览器里已打开多个 Colab 标签页会列出序号供选择，未打开时可直接粘贴链接或进入 Colab 首页手动打开任意 Notebook。
3. **防降级误点 & 合规安全底线**
   - 遇到「无法连接到 GPU 后端 / Cannot connect to GPU backend / 暂时没有可用 GPU」弹窗时，自动点击「取消 / 关闭 / 确定」，**绝不误点「不使用 GPU 连接 / Connect without GPU」**，防止被静默降级到 CPU。
   - 遇到 Google 登录页或任何 reCAPTCHA / 人机验证弹窗时，**绝不尝试绕过**，立刻暂停抢卡并声音 + 置顶弹窗通知你亲自在浏览器里完成验证，完成后自动恢复。
   - 常规排队默认每 `12 ± 4` 秒重试（随机抖动）；若提示配额/使用量受限则自动按 `90s → 135s → … → 300s` 指数退避，降低风控风险。
4. **抢到后自动运行单元格 & 温和保活**
   - 默认 `post_connect_action: "run_all"`：连上 GPU 后等待 3 秒稳定，自动发送 `Ctrl+F9` 触发「全部运行」（自动确认“并非由 Google 编写 → 仍然运行”）。
   - 也可切换为 `run_cells` 只运行指定索引单元格（例如 `--action run_cells --cells 0,1`），或 `none` 仅提醒不运行。

## 快速使用

### 方式一：直接双击启动
双击运行 [start_grabber.cmd](file:///C:/Users/33539/Desktop/auto/colab-grabber/start_grabber.cmd)：
1. 自动弹出一个专用 Chrome/Edge 窗口；
2. 首次使用先登录 Google，在 Colab 页面里右上角「更改运行时类型」选好目标 GPU（如 A100 / L4 / T4）；
3. 之后回到窗口或保持页面打开，守护程序会自动检测并开始排队抢卡。

### 方式二：命令行传任意链接或参数
```powershell
cd C:\Users\33539\Desktop\auto\colab-grabber

# 1) 传入任意 Colab 链接，抢到后自动全部运行并保活
python -u colab_grabber.py --url "https://colab.research.google.com/drive/你的NotebookID"

# 2) 自动接管已打开的、标题/链接包含某个关键词的 Colab 标签页
python -u colab_grabber.py --tab-match "smolvla"

# 3) 抢到后只运行第 0、1 个代码单元格
python -u colab_grabber.py --action run_cells --cells 0,1

# 4) 抢到后同时开启“运行中断线自动重抢”
python -u colab_grabber.py --regrab

# 5) 仅环境自检（不打开浏览器）
python colab_grabber.py --dry-check
```

## 常用配置说明（`config.json`）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `browser` | `"auto"` | `auto`（优先 Chrome 其次 Edge）/ `chrome` / `edge` 或完整 `.exe` 路径 |
| `cdp_port` | `9222` | 本机 CDP 调试端口（冲突时可改为 `9223`） |
| `retry_interval_sec` | `12.0` | 常规排队重试基础间隔（秒） |
| `retry_jitter_sec` | `4.0` | 随机抖动幅度（秒），避免固定节奏 |
| `usage_limit_backoff_sec` | `90.0` | 触发使用量限制提示时的初始退避秒数 |
| `post_connect_action` | `"run_all"` | `run_all`（全部运行） / `run_cells`（指定单元格） / `none`（仅提醒） |
| `run_cell_indices` | `[0]` | `run_cells` 模式下要按顺序触发的代码单元格序号（从 0 开始） |
| `keep_alive` | `true` | 抢到后是否保持温和心跳并在终端打印在线状态 |
| `auto_regrab_on_disconnect` | `false` | 运行中意外断线后是否自动重新排队抢卡 |
| `enable_sound` / `enable_popup` | `true` | 声音提醒 / Windows 置顶弹窗提醒开关 |

运行日志自动写入 `logs/grabber.jsonl`。
