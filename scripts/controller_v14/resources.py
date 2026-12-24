"""Check the five CPU research inputs without loading a simulator or writing either project."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from controller_paths import find_repo_root, runtime_root

HERE = runtime_root(Path(__file__).resolve().parent)
D = HERE.parent
AUTO = find_repo_root(Path(__file__).resolve().parent)
ROOT = Path(os.environ.get("A2R_ROOT") or AUTO.parents[1] / "a2r").resolve()
LOCK = HERE / "resources.json"
FACTORY = "a2r/benchmark/bimanual_rl/factory/"
SPEC = "a2r/benchmark/bimanual_rl/configs/tasks/cooperative/"
IMPL = "a2r/physics/impl/"
ROD = [FACTORY + f"warp_rod{x}.py" for x in ("", "_loop", "_consts")]
CLOTH = [IMPL + "warp_xpbd/" + x + ".py" for x in ("solver", "scene_colliders")]
LIVE = {
    "CPL": ROD + CLOTH,
    "DIS": [],
    "PRE": [],
    "DAM": [IMPL + "cohesive_film_peel/czm.py", IMPL + "serrated_film_tear/serrated_tear_plugin.py",
            SPEC + "bimanual_peel_panel_film.yaml", SPEC + "bimanual_tear_cling_wrap.yaml"],
    "BUD": ROD + CLOTH + ["scripts/warp_cloth_bench.py"],
}
OLD = "e2e44a3b6841adac65c7602b359e2f2274d8f60d"
PR = "99f2d0741eb2e16b457ba36bcb7a46de59eba7f3"
GIT = [OLD + ":" + x for x in ["scripts/warp_cloth_bench.py", ROD[0], ROD[2]]] + [PR + ":" + CLOTH[0]]
LOCAL = {
    "CPL": ["A2R-CPL/cpu_env/Scripts/python.exe", "A2R-CPL/v23/ports.py"],
    "DIS": ["A2R-DIS/cloth_cpu.py", "A2R-DIS/_local/warp/__init__.py", "A2R-DIS/v22/mech22.py"],
    "PRE": ["A2R-PRE/v16/data51/gs.npz", "A2R-PRE/v16/data41/gs.npz", "A2R-PRE/v21/solver21.py"],
    "DAM": ["A2R-DAM/v1/local_laws.py"],
    "BUD": ["A2R-PRE/cpu_deps/warp/__init__.py", "A2R-PRE/cpu_deps/torch/__init__.py", "A2R-BUD/v7/rod.py"],
}

# Human guidance at the existing per-version checkpoint. Never part of the
# resource fingerprint, scientific evidence, or the OK/REVIEW/UNKNOWN result.
DECISIONS = {
    "CPL": "换搭档后，神经界面相对同预算解析反馈能否降低双端闭环误差？分报失效端与代价。",
    "DIS": "跨离散设置时，学习修正比同信息解析校正多保留了什么响应？核最差件与装配代价。",
    "PRE": "同精度、含验收与回退，局部改善能否转为跨模块整轨收益？",
    "DAM": "同观测和标定预算下，换载荷或几何后，状态学习能否超越已知律？分开新增信息与模型收益。",
    "BUD": "同质量下，未来收益分配能否抵消分支、调度与回退成本？估算和实卡结果分开。v158 在实质里程碑优先核卡，按 mobility/README.md 登记并保护独占，禁止裸跑。待卡时继续独立物理研究。",
}

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], timeout=15, stderr=subprocess.PIPE)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect(lane):
    data = {f"repo/{name}": digest(ROOT / name) for name in LIVE[lane]}
    data.update({"auto/" + name: digest(D / name) for name in LOCAL[lane]})
    if lane == "DIS":
        for ref in GIT:
            data[ref] = git("rev-parse", "--verify", ref).decode().strip()
            git("cat-file", "-e", ref)
    return data

if __name__ == "__main__":
    if sys.argv[1:] == ["--capture"]:
        if not (ROOT / ".git").exists():
            raise SystemExit("a2r checkout unavailable")
        snapshot = {"root": str(ROOT), "commit": git("rev-parse","HEAD").decode().strip(),
                    "source": {k:inspect(k) for k in LIVE}}
        with LOCK.open("x", encoding="utf-8") as stream:
            json.dump(snapshot, stream, ensure_ascii=False, indent=2)
    expected = json.loads(LOCK.read_text(encoding="utf-8"))
    print("A2R_ROOT", ROOT, "baseline", expected["commit"][:12])
    failed = False
    for lane in (sys.argv[1:] if sys.argv[1:] and "--capture" not in sys.argv else LIVE):
        try:
            found = inspect(lane)
            changed = [k for k,v in found.items() if expected["source"][lane].get(k) != v]
            if lane == "DIS" and ROOT != Path(expected["root"]):
                changed.append("legacy cloth_cpu.py uses a literal repository path")
            if changed:
                failed = True
                print(lane, "REVIEW", *changed)
            else:
                print(lane, "OK", len(found))
                if sys.argv[1:] == [lane]:
                    try:
                        from retention import hint
                        hint(lane)
                    except (ImportError, OSError, ValueError) as err:
                        print("留存提示待核，见 controller_v14/retention.md", str(err)[:100])
                    # Use the same hold list as the existing dispatch guard.
                    try:
                        from pulse import AUTO_HOLD
                    except (ImportError, OSError, KeyError, ValueError):
                        print("去留提示不可用，按最新停令核实。资源核验不授予恢复权限。")
                    else:
                        if lane in AUTO_HOLD:
                            print(AUTO_HOLD[lane], "只核原件，不唤醒、不续算。")
                        else:
                            from core_checkpoint import reminder
                            reminder()
                            print("本线决策", DECISIONS[lane],
                                  "原 progress/brief 写改变行动的结果，同路不加无效探索。贡献变化分报失败层次。"
                                  "见 stage_review.md；用卡查 mobility/README.md。")
                            print(f"同协议合并读数和统计，长任务原会话按预计时长一次等待，异常即查。"
                                  f"只返增量，按需 focus.py lane {lane}。见 token_efficiency.md。")
                            print("恢复、切换和拟结束重读 continuity.md 研究窗段。局部失败只隔离该项，实查独立替代，"
                                  "按原进度行留证，有下一步立即做。整题受阻才列缺件、排除理由和恢复条件。停令或429即停。")
        except (OSError, subprocess.SubprocessError, KeyError) as error:
            print(lane, "UNKNOWN", str(error)[:190])
            failed = True
    sys.exit(int(failed))
