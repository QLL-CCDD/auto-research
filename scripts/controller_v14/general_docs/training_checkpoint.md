# PyTorch 训练断点续接

在获准实现的 Astra High 任务内，把 [training_checkpoint.py](../training_checkpoint.py) 随原训练入口放入远端隔离工作目录。模块需要 Python 3.10 及以上、NumPy 和支持 `weights_only=True` 的 PyTorch，适用于单进程 CPU 或队列分配的一张可见 CUDA 卡。已有 `run_only` 签单沿原入口执行。接入时先在同一隔离环境做小样中断回归，再按原令牌、作业 ID、授权和时限运行。

## 首次运行与接续

- 入口每次调用 `run_training(checkpoint_dir, identity, schedule, build)`。路径使用原尝试持久私有工作目录中的固定子目录。首次合法启动自动创建 `.目录名.training-attempt.json`、私有检查点目录和本地认证密钥，并保存 step 0。后续用同一命令自动恢复。若完成记录已提交，返回缓存结果，不构建模型或执行训练与评估回调。
- 原题、请求 key、尝试 ID、协议及有效输入的 SHA-256、步数、间隔、绝对截止时间和回放策略须逐项匹配。协议和输入应绑定实际代码、配置、留出、数据及初始化权重。保留同级启动标记和整个检查点目录，任何一项缺失即停止。若宿主已确认曾启动，传 `resume_only=True` 可识别两者同时丢失的情况。
- 每个 step 完成整步优化，包括梯度累积、scaler 和 scheduler 更新，下步自行清理梯度。模块存储模型、子模块训练模式、优化器、调度器、scaler 及全局 Python、NumPy、Torch CPU/CUDA RNG。私有生成器、游标及回放缓冲区应通过数据、采样器、环境的 `state_dict()` 和 `load_state_dict()` 提供，确实无可变状态时填 `None`。状态用基础容器、标量和普通张量表达，构建器与状态钩子须能重复调用。
- 按 `every_steps` 保存并覆盖末步。已提交或已完整封存的暂存档经校验后接续，跳过对应训练。任务明确可回放且回调没有外部副作用时，设 `replay_uncommitted=True` 自动重放最后未提交区间或评估。原绝对截止时间始终有效。宿主核对原作业、已耗和剩余额度，用原进程组硬终止控制总资源，并给保存留出时间。
- `TrainingOutcome` 给出 `step`、`result`、`cached` 和 `replay_count`。`finish()` 返回可用 JSON 表达的正式结果或受调用端管理的原件定位，结果与完成状态一次落盘。由原宿主完成回执核验和对外投递，复用实际指标与队列耗时。恢复计数用于发现反复中断，实际消耗由队列收据统计。

## 接入示例

示例使用冻结的 NumPy 训练输入、单进程确定性采样、PyTorch 模型和调度器。`trainer_config.json` 由获准的任务入口准备，内含 `topic`、`request_key`、`attempt_id`、`total_steps`、`every_steps`、`deadline_unix`、`replay_uncommitted`、`seed` 和 `device`。每次启动读取同一份配置。示例固定读取 `train_data.npz` 内的 `x` 和 `y`，实际任务按原协议校验所有输入文件的摘要及留出。

```python
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from training_checkpoint import CheckpointSchedule, RunIdentity, Training, run_training


root = Path(__file__).resolve().parent
config_path = root / "trainer_config.json"
input_path = root / "train_data.npz"
config = json.loads(config_path.read_text(encoding="utf-8"))


def digest(path):
    hashed = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


identity = RunIdentity(
    config["topic"], config["request_key"], config["attempt_id"],
    digest(root / "protocol.json"), digest(input_path),
)
schedule = CheckpointSchedule(
    config["total_steps"], config["every_steps"], config["deadline_unix"],
    config["replay_uncommitted"],  # 纯训练和评估按原方案可回放时填写 true
)


class Sampler:
    def __init__(self, count, seed):
        self.count = count
        self.rng = torch.Generator().manual_seed(seed)

    def next(self):
        return int(torch.randint(self.count, (), generator=self.rng))

    def state_dict(self):
        return {"rng": self.rng.get_state()}

    def load_state_dict(self, state):
        self.rng.set_state(state["rng"])


def build():
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    device = torch.device(config["device"])
    with np.load(input_path, allow_pickle=False) as data:
        x = torch.as_tensor(data["x"], dtype=torch.float32, device=device)
        y = torch.as_tensor(data["y"], dtype=torch.float32, device=device).reshape(-1, 1)
    sampler = Sampler(len(x), config["seed"])
    model = torch.nn.Linear(x.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    def step(number):
        index = sampler.next()
        optimizer.zero_grad(set_to_none=True)
        (model(x[index]) - y[index]).square().mean().backward()
        optimizer.step()
        scheduler.step()

    @torch.no_grad()
    def finish():
        return {"train_mse": (model(x) - y).square().mean().item()}

    return Training(model, optimizer, step, finish, data=None, sampler=sampler,
                    environment=None, scheduler=scheduler)


if __name__ == "__main__":
    outcome = run_training(root / "training_checkpoint", identity, schedule, build,
                           resume_only=os.getenv("AUTORESEARCH_TRAINING_RESUME_ONLY") == "1")
    print(json.dumps({"step": outcome.step, "cached": outcome.cached,
                      "replays": outcome.replay_count, "result": outcome.result}))
```

## 同队列进程内监护

若需要训练子进程异常退出后无人值守地接续，原队列只启动一次父入口，父入口直接拉起训练脚本。父子沿用原进程组和截止时间。只有已许可回放、已收回异常退出的训练进程、存在完整检查点且原队列剩余额度确认有效，才可自动恢复一次。父入口把 `AUTORESEARCH_TRAINING_RESUME_ONLY=1` 传给恢复子进程。普通失败、超时、取消和缺有效检查点均停止。原队列应向整个进程组发送停止信号，并提供可读取的取消状态。入口只接收单进程训练命令，原启动和恢复均由队列记录原尝试实际消耗。

在 Linux 将上例保存为 `train.py`，下例保存为原队列入口 `supervise.py`。宿主从原授权写入 `cpu_seconds_limit`，并按原作业计量写入进入父进程前的 `cpu_seconds_already_used`，没有确切计量时填 `null`。父入口把自身和已收回子进程的 CPU 消耗都计入剩余额度。实际硬终止仍沿原队列的远端超时和进程组 CPU 上限，覆盖启动、清理和其它队列开销。

```python
import math
import resource
import signal
import sys
import time

from train import config, identity, root, schedule
from training_checkpoint import supervise_training


cpu_limit = float(config["cpu_seconds_limit"])
cpu_before_parent = config["cpu_seconds_already_used"]
stop_requested = False


def stop(signum, frame):
    global stop_requested
    stop_requested = True
    raise SystemExit(128 + signum)


def remaining_budget():
    if cpu_before_parent is None:
        return False
    before = float(cpu_before_parent)
    if not math.isfinite(cpu_limit) or not math.isfinite(before) or before < 0:
        return False
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    used = before + own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
    return used < cpu_limit and time.time() < schedule.deadline_unix


for event in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGXCPU):
    signal.signal(event, stop)

status = supervise_training(
    [sys.executable, str(root / "train.py")], root / "training_checkpoint", identity, schedule,
    remaining_budget=remaining_budget, cancelled=lambda: stop_requested,
)
raise SystemExit(status if status >= 0 else 128 - status)
```

## 存储要求与验收

远端检查点使用支持同盘原子重命名、文件和目录 `fsync`、进程锁的私有持久卷，为当前与下一份完整状态预留磁盘。密钥只存于尝试私有空间或私有恢复副本。加载先查认证和摘要，再使用 `weights_only=True`。目录和标记整体回滚时，由原队列与宿主记录识别状态丢失。

多进程、分片权重、状态不可导出的模拟器或后台预取加载器，以及无法幂等恢复的外部写入，都需要各自的持久化协议。设备与软件环境须与原尝试匹配。CUDA 首次接入时在获准卡上做同种子恢复小样。

运行 `python -B test_training_checkpoint.py -v` 可验证 CPU 上的进程中断、逐项状态一致、结果复用、损坏阻断、独占锁和同进程组自动恢复。
