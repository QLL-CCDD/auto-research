"""NV502-04 Stage-0a Probe Runner: Official Frozen TD-MPC2 on DMControl (FP32, Zero-Backprop).

Strictly implements the Stage-0a baseline_once protocol:
  - Official frozen nicklashansen/tdmpc2 checkpoint (mt80/mt30, 5M/19M/48M)
  - Single-GPU FP32 (allow_tf32=False), zero training, zero backprop, NO Fisher-RLS, NO Meta-World
  - Phase 1 (~1 min): Checkpoint SHA-256 & architecture audit, SimNorm sparsity statistics,
    exclusive MPPI & True-Physics Oracle wall-clock timing & full-matrix budget extrapolation
  - Phase 2 (if budget-feasible): Full paired n=20 probe matrix across ID and non-actuator shifts
    (mass_3x, mass_5x, damping_high, friction_slip) for 7 arms:
      1. frozen_tdmpc2
      2. true_physics_oracle (diagnostic upper bound with snapshot-restore & isolation checks)
      3. mppi_no_prior_robust (num_pi_trajs=0 + fixed std/horizon robustification)
      4. action_affine_rls (ALRA-style zero-backprop closed-form affine action calibration)
      5. phys_state_rls (10-line linear residual RLS in visible obs space + frozen enc)
      6. logit_ema_bias (3-line pre-SimNorm logit EMA bias)
      7. euclid_latent_rls (Euclidean latent ridge RLS)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
for _extra_pydep in (
    "/root/gpufree-data/pydeps",
    "/root/gpufree-data/pydeps_mw",
):
    try:
        if Path(_extra_pydep).is_dir() and _extra_pydep not in sys.path:
            sys.path.append(_extra_pydep)
    except OSError:
        pass

try:
    from experiments.common import tier1_harness as th  # type: ignore
except ImportError:
    th = None  # type: ignore
import scoring_and_metrics as sm


def _enforce_strict_fp32(seed: int = 42) -> Dict[str, Any]:
    if th is not None:
        return th.enforce_strict_fp32(seed=seed, deterministic=True)
    import random
    random.seed(seed)
    np.random.seed(seed)
    info: Dict[str, Any] = {"seed": seed, "dtype": "float32", "allow_tf32": False}
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.set_default_dtype(torch.float32)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        info["torch_default_dtype"] = str(torch.get_default_dtype())
    except Exception as exc:
        info["torch_warning"] = repr(exc)
    return info


def _clean_no_proxy_env() -> Dict[str, str]:
    return {
        k: v for k, v in os.environ.items()
        if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy")
    }


def _ensure_dm_control() -> Dict[str, Any]:
    """Install version-matched monolithic mujoco + dm_control into isolated /tmp/nv502_dmc_deps_v4."""
    dep_dir = Path("/tmp/nv502_dmc_deps_v4")
    if dep_dir.is_dir():
        if str(dep_dir) in sys.path:
            sys.path.remove(str(dep_dir))
        sys.path.insert(0, str(dep_dir))
    smoke_err = ""
    try:
        import mujoco  # type: ignore
        import dm_control  # type: ignore
        from dm_control import suite  # type: ignore
        _probe_env = suite.load("cheetah", "run", task_kwargs={"random": 0})
        del _probe_env
        return {
            "installed_now": False,
            "mujoco": getattr(mujoco, "__version__", "ok"),
            "dm_control": getattr(dm_control, "__version__", "ok"),
            "dep_dir": str(dep_dir),
        }
    except Exception as exc:
        smoke_err = repr(exc)
        print(f"[NV502-04] dm_control/mujoco smoke check failed ({smoke_err}); installing matched pair into {dep_dir}", flush=True)

    import importlib
    import shutil
    import subprocess
    common_pkgs = [
        "dm-env", "dm-tree", "labmaze", "lxml",
        "absl-py", "pyopengl", "glfw", "protobuf", "tqdm", "etils",
    ]
    pkg_sets = [
        ("m327_dmc1025", ["mujoco==3.2.7", "dm_control==1.0.25", *common_pkgs]),
        ("m330_dmc1028", ["mujoco==3.3.0", "dm_control==1.0.28", *common_pkgs]),
        ("m326_dmc1024", ["mujoco==3.2.6", "dm_control==1.0.24", *common_pkgs]),
    ]
    t0 = time.monotonic()
    clean_env = _clean_no_proxy_env()
    last_err = ""
    for ptag, pkgs in pkg_sets:
        if dep_dir.exists():
            shutil.rmtree(dep_dir, ignore_errors=True)
        dep_dir.mkdir(parents=True, exist_ok=True)
        print(f"[NV502-04] Trying isolated pair {ptag} into {dep_dir}", flush=True)
        installed = False
        for mtag, extra_idx, env in (
            ("tuna", ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--trusted-host", "pypi.tuna.tsinghua.edu.cn"], clean_env),
            ("aliyun", ["-i", "https://mirrors.aliyun.com/pypi/simple/", "--trusted-host", "mirrors.aliyun.com"], clean_env),
            ("default", [], None),
        ):
            cmd = [
                sys.executable, "-m", "pip", "install", "-q", "--no-input",
                "--no-deps", "--upgrade", "--target", str(dep_dir), *extra_idx, *pkgs,
            ]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode == 0:
                installed = True
                break
            last_err = f"[{ptag}/{mtag}] rc={r.returncode} stderr={r.stderr[-300:]}"
            print(f"[NV502-04] pip attempt {last_err}", flush=True)
        if not installed:
            continue
        for mod_name in list(sys.modules.keys()):
            if mod_name == "mujoco" or mod_name.startswith("mujoco.") or mod_name == "dm_control" or mod_name.startswith("dm_control."):
                sys.modules.pop(mod_name, None)
        if str(dep_dir) in sys.path:
            sys.path.remove(str(dep_dir))
        sys.path.insert(0, str(dep_dir))
        importlib.invalidate_caches()
        try:
            import mujoco  # type: ignore
            import dm_control  # type: ignore
            from dm_control import suite  # type: ignore
            _probe_env = suite.load("cheetah", "run", task_kwargs={"random": 0})
            del _probe_env
            dt = round(time.monotonic() - t0, 2)
            print(f"[NV502-04] Verified {ptag}: mujoco={getattr(mujoco, '__version__', 'ok')} + dm_control={getattr(dm_control, '__version__', 'ok')} in {dt}s", flush=True)
            return {
                "installed_now": True,
                "pair_tag": ptag,
                "install_seconds": dt,
                "dep_dir": str(dep_dir),
                "mujoco": getattr(mujoco, "__version__", "ok"),
                "dm_control": getattr(dm_control, "__version__", "ok"),
                "prev_smoke_err": smoke_err,
            }
        except Exception as exc:
            last_err = f"[{ptag}/smoke] {exc!r}"
            print(f"[NV502-04] Smoke failed for {ptag}: {exc!r}", flush=True)
    raise RuntimeError(f"All isolated mujoco+dm_control pairs failed: {last_err}")


def _atomic_write_json_no_bom(path: Path, payload: Mapping[str, Any]) -> None:
    if th is not None:
        th.atomic_write_json_no_bom(path, payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


STAGE0A_ARMS = (
    "frozen_tdmpc2",
    "true_physics_oracle",
    "mppi_no_prior_robust",
    "action_affine_rls",
    "phys_state_rls",
    "logit_ema_bias",
    "euclid_latent_rls",
)
DEPLOYABLE_ARMS = (
    "mppi_no_prior_robust",
    "action_affine_rls",
    "phys_state_rls",
    "logit_ema_bias",
    "euclid_latent_rls",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_state(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype=np.float64).tobytes()
    return hashlib.sha256(raw).hexdigest()[:24]


def apply_dmc_physics_shift(env: Any, shift_cfg: Mapping[str, float]) -> Dict[str, float]:
    """Apply non-actuator physics shifts to a dm_control MuJoCo environment model in-place."""
    model = env.physics.model
    mass_s = float(shift_cfg.get("mass_scale", 1.0))
    inertia_s = float(shift_cfg.get("inertia_scale", mass_s))
    damp_s = float(shift_cfg.get("damping_scale", 1.0))
    fric_s = float(shift_cfg.get("friction_scale", 1.0))

    if mass_s != 1.0:
        model.body_mass[:] = model.body_mass[:] * mass_s
    if inertia_s != 1.0:
        model.body_inertia[:] = model.body_inertia[:] * inertia_s
    if damp_s != 1.0:
        model.dof_damping[:] = model.dof_damping[:] * damp_s
    if fric_s != 1.0:
        model.geom_friction[:, 0] = model.geom_friction[:, 0] * fric_s
    env.physics.reset()
    return {
        "mass_scale": mass_s,
        "inertia_scale": inertia_s,
        "damping_scale": damp_s,
        "friction_scale": fric_s,
    }


def make_dmc_env(task_name: str, seed: int, shift_cfg: Mapping[str, float]):
    from dm_control import suite  # type: ignore

    domain, task = task_name.split("-", 1)
    env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": int(seed)})
    apply_dmc_physics_shift(env, shift_cfg)
    return env


def flatten_dmc_obs(time_step: Any) -> np.ndarray:
    parts = [np.asarray(v, dtype=np.float32).ravel() for _, v in sorted(time_step.observation.items())]
    return np.concatenate(parts, axis=0)


def compute_simnorm_stats(z_samples: np.ndarray, simnorm_dim: int) -> Dict[str, Any]:
    """Compute SimNorm simplex sparsity & entropy statistics distinguishing FP32 underflow vs sparsity."""
    z = np.asarray(z_samples, dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    n, d = z.shape
    g = d // simnorm_dim
    zg = z[:, : g * simnorm_dim].reshape(n, g, simnorm_dim)
    flat = zg.ravel()
    q = np.percentile(flat, [1, 5, 10, 50, 90, 99]).tolist()
    eps = 1e-12
    zg_clip = np.clip(zg.astype(np.float64), eps, 1.0)
    ent = -(zg_clip * np.log(zg_clip)).sum(axis=-1)
    eff_supp = np.exp(ent)
    return {
        "num_vectors": int(n),
        "latent_dim": int(d),
        "simnorm_dim": int(simnorm_dim),
        "num_groups": int(g),
        "min_val": float(flat.min()),
        "max_val": float(flat.max()),
        "quantiles_p01_p05_p10_p50_p90_p99": [float(x) for x in q],
        "frac_exact_zero_fp32": float((flat == 0.0).mean()),
        "frac_subnormal_fp32": float(((flat > 0.0) & (flat < 1.1754944e-38)).mean()),
        "frac_lt_1e_7": float((flat < 1e-7).mean()),
        "frac_lt_1e_5": float((flat < 1e-5).mean()),
        "frac_lt_1e_3": float((flat < 1e-3).mean()),
        "mean_group_entropy": float(ent.mean()),
        "max_possible_entropy": float(math.log(simnorm_dim)),
        "mean_effective_support": float(eff_supp.mean()),
    }


def resolve_checkpoint(ckpt_arg: Optional[str], repo_id: str, filename: str) -> Tuple[Path, str, List[str]]:
    if ckpt_arg:
        p = Path(ckpt_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p, f"local:{p}", [p.name]

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    chosen = filename
    cache_dir = Path("/tmp/nv502_ckpts")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / chosen.replace("/", "__")
    if cached_path.is_file() and cached_path.stat().st_size > 100_000:
        print(f"[NV502-04] Using cached checkpoint {cached_path}", flush=True)
        return cached_path.resolve(), f"hf://{repo_id}/{chosen}", []

    # Direct HTTP download bypasses HF xet-read-token 429 rate limits
    import urllib.request

    for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(pk, None)

    urls = [
        f"https://hf-mirror.com/{repo_id}/resolve/main/{chosen}",
        f"https://huggingface.co/{repo_id}/resolve/main/{chosen}",
    ]
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            print(f"[NV502-04] Direct download {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            tmp_path = cached_path.with_suffix(".tmp")
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp_path.stat().st_size < 100_000:
                raise RuntimeError(f"Downloaded file too small ({tmp_path.stat().st_size} bytes)")
            os.replace(tmp_path, cached_path)
            print(f"[NV502-04] Downloaded {cached_path.stat().st_size / (1024*1024):.2f} MB OK", flush=True)
            return cached_path.resolve(), f"hf://{repo_id}/{chosen}", []
        except Exception as exc:
            last_err = exc
            print(f"[NV502-04] Direct download failed ({url}): {exc}", flush=True)

    # Final fallback: huggingface_hub with xet disabled
    from huggingface_hub import hf_hub_download  # type: ignore

    local_path = Path(
        hf_hub_download(repo_id=repo_id, filename=chosen, endpoint="https://hf-mirror.com")
    ).resolve()
    return local_path, f"hf://{repo_id}/{chosen}", []


def inspect_checkpoint(ckpt_path: Path, source_uri: str, repo_files: Sequence[str] = ()) -> Dict[str, Any]:
    import torch  # type: ignore

    sha = sha256_file(ckpt_path)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = obj.get("model", obj) if isinstance(obj, dict) else {}
    keys = sorted(state_dict.keys()) if isinstance(state_dict, dict) else []
    dyn_keys = [k for k in keys if "dynamics" in k]
    enc_keys = [k for k in keys if "encoder" in k]
    rew_keys = [k for k in keys if "reward" in k]
    q_keys = [k for k in keys if "Qs" in k or "_Qs" in k]
    pi_keys = [k for k in keys if "pi" in k]
    task_keys = [k for k in keys if "task" in k.lower()]

    def _shape_map(ks: Sequence[str]) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for k in ks[:24]:
            v = state_dict[k]
            if hasattr(v, "shape"):
                out[k] = list(v.shape)
        return out

    latent_dim = None
    for k in reversed(dyn_keys):
        if k.endswith(".weight") and state_dict[k].ndim == 2:
            latent_dim = int(state_dict[k].shape[0])
            break
    cfg = obj.get("cfg", {}) if isinstance(obj, dict) else {}
    if hasattr(cfg, "__dict__"):
        cfg = vars(cfg)
    elif not isinstance(cfg, dict):
        cfg = {}

    return {
        "source_uri": source_uri,
        "local_path": str(ckpt_path),
        "file_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha,
        "repo_files_sample": list(repo_files),
        "top_level_keys": sorted(obj.keys()) if isinstance(obj, dict) else [],
        "num_state_dict_tensors": len(keys),
        "inferred_latent_dim": latent_dim,
        "cfg_summary": {
            k: cfg.get(k)
            for k in ("model_size", "latent_dim", "simnorm_dim", "horizon", "action_repeat", "task", "tasks", "num_pi_trajs", "obs_shape", "action_dim")
            if k in cfg
        },
        "shapes": {
            "task": _shape_map(task_keys),
            "encoder": _shape_map(enc_keys),
            "dynamics": _shape_map(dyn_keys),
            "reward": _shape_map(rew_keys),
            "q": _shape_map(q_keys),
            "pi": _shape_map(pi_keys),
        },
        "counts": {
            "dynamics": len(dyn_keys),
            "encoder": len(enc_keys),
            "reward": len(rew_keys),
            "q": len(q_keys),
            "pi": len(pi_keys),
        },
    }


class OnlineAdaptorBase:
    """Zero-backprop online adaptor interface (reset independently per episode)."""

    def reset(self) -> None:
        pass

    def observe(self, obs_t: np.ndarray, z_t: np.ndarray, a_t: np.ndarray, obs_tp1: np.ndarray, z_tp1: np.ndarray, l_nom_tp1: np.ndarray, z_nom_tp1: np.ndarray) -> None:
        pass


class ActionAffineRLS(OnlineAdaptorBase):
    """ALRA-style zero-backprop closed-form affine action calibration via finite-diff action Jacobian."""

    def __init__(self, action_dim: int, lam: float = 1.0, rho: float = 0.98) -> None:
        self.d = action_dim
        self.p = 2 * action_dim  # (scale - 1) and bias
        self.lam = lam
        self.rho = rho
        self.reset()

    def reset(self) -> None:
        self.S = np.zeros((self.p, self.p), dtype=np.float64)
        self.b_vec = np.zeros((self.p,), dtype=np.float64)
        self.scale = np.ones(self.d, dtype=np.float32)
        self.bias = np.zeros(self.d, dtype=np.float32)
        self.steps = 0

    def observe_with_jac(self, a_t: np.ndarray, err_z: np.ndarray, jac_a: np.ndarray) -> None:
        """Update affine action params: err_z ≈ jac_a @ (diag(a_t) @ delta_s + delta_b)."""
        # Design matrix X: (latent_dim, 2*d)
        X = np.concatenate([jac_a * a_t[None, :], jac_a], axis=1).astype(np.float64)
        y = err_z.astype(np.float64)
        self.S = self.rho * self.S + X.T @ X
        self.b_vec = self.rho * self.b_vec + X.T @ y
        theta = np.linalg.solve(self.lam * np.eye(self.p) + self.S, self.b_vec)
        self.scale = np.clip(1.0 + theta[: self.d], 0.2, 3.0).astype(np.float32)
        self.bias = np.clip(theta[self.d :], -0.5, 0.5).astype(np.float32)
        self.steps += 1


class PhysStateRLS(OnlineAdaptorBase):
    """10-line linear residual RLS in visible physical observation space."""

    def __init__(self, obs_dim: int, action_dim: int, lam: float = 1.0, rho: float = 0.98) -> None:
        self.p = obs_dim + action_dim + 1
        self.obs_dim = obs_dim
        self.lam = lam
        self.rho = rho
        self.reset()

    def reset(self) -> None:
        self.S = np.zeros((self.p, self.p), dtype=np.float64)
        self.B = np.zeros((self.p, self.obs_dim), dtype=np.float64)
        self.W = np.zeros((self.p, self.obs_dim), dtype=np.float64)
        self.steps = 0

    def observe(self, obs_t, z_t, a_t, obs_tp1, z_tp1, l_nom_tp1, z_nom_tp1) -> None:
        phi = np.concatenate([obs_t, a_t, [1.0]]).astype(np.float64)
        delta = (obs_tp1 - obs_t).astype(np.float64)
        self.S = self.rho * self.S + np.outer(phi, phi)
        self.B = self.rho * self.B + np.outer(phi, delta)
        self.W = np.linalg.solve(self.lam * np.eye(self.p) + self.S, self.B)
        self.steps += 1

    def predict_next_obs(self, obs_t: np.ndarray, a_t: np.ndarray) -> np.ndarray:
        if self.steps == 0:
            return obs_t
        phi = np.concatenate([obs_t, a_t, [1.0]]).astype(np.float64)
        return (obs_t + phi @ self.W).astype(np.float32)


class LogitEMABias(OnlineAdaptorBase):
    """3-line pre-SimNorm logit EMA bias adaptor."""

    def __init__(self, latent_dim: int, alpha: float = 0.25) -> None:
        self.d = latent_dim
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.bias = np.zeros(self.d, dtype=np.float32)
        self.steps = 0

    def observe(self, obs_t, z_t, a_t, obs_tp1, z_tp1, l_nom_tp1, z_nom_tp1) -> None:
        err = (z_tp1 - z_nom_tp1).astype(np.float32)
        self.bias = (1.0 - self.alpha) * self.bias + self.alpha * err
        self.steps += 1


class EuclidLatentRLS(OnlineAdaptorBase):
    """Euclidean latent-space ridge RLS adaptor."""

    def __init__(self, latent_dim: int, action_dim: int, lam: float = 10.0, rho: float = 0.98) -> None:
        self.p = latent_dim + action_dim + 1
        self.d = latent_dim
        self.lam = lam
        self.rho = rho
        self.reset()

    def reset(self) -> None:
        self.S = np.zeros((self.p, self.p), dtype=np.float64)
        self.B = np.zeros((self.p, self.d), dtype=np.float64)
        self.W = np.zeros((self.p, self.d), dtype=np.float64)
        self.steps = 0

    def observe(self, obs_t, z_t, a_t, obs_tp1, z_tp1, l_nom_tp1, z_nom_tp1) -> None:
        phi = np.concatenate([z_t, a_t, [1.0]]).astype(np.float64)
        err = (z_tp1 - z_nom_tp1).astype(np.float64)
        self.S = self.rho * self.S + np.outer(phi, phi)
        self.B = self.rho * self.B + np.outer(phi, err)
        self.W = np.linalg.solve(self.lam * np.eye(self.p) + self.S, self.B)
        self.steps += 1

    def predict_delta_z(self, z_t: np.ndarray, a_t: np.ndarray) -> np.ndarray:
        if self.steps == 0:
            return np.zeros(self.d, dtype=np.float32)
        phi = np.concatenate([z_t, a_t, [1.0]]).astype(np.float64)
        return (phi @ self.W).astype(np.float32)


def verify_oracle_snapshot_isolation(env: Any, action_dim: int) -> Dict[str, Any]:
    """Verify MuJoCo get_state/set_state snapshot restore is bit-exact across independent candidates."""
    ts0 = env.reset()
    snap0 = env.physics.get_state().copy()
    rng = np.random.default_rng(12345)
    a1 = rng.uniform(-1.0, 1.0, size=(action_dim,)).astype(np.float64)
    a2 = rng.uniform(-1.0, 1.0, size=(action_dim,)).astype(np.float64)

    env.physics.set_state(snap0)
    env.physics.forward()
    ts_a1 = env.step(a1)
    s_after_a1 = env.physics.get_state().copy()

    env.physics.set_state(snap0)
    env.physics.forward()
    s_restored = env.physics.get_state().copy()
    restore_err = float(np.max(np.abs(s_restored - snap0)))

    _ = env.step(a2)
    env.physics.set_state(snap0)
    env.physics.forward()
    ts_a1_repeat = env.step(a1)
    s_after_a1_repeat = env.physics.get_state().copy()
    isolation_err = float(np.max(np.abs(s_after_a1_repeat - s_after_a1)))

    passed = (restore_err <= 1e-12) and (isolation_err <= 1e-12)
    return {
        "passed": passed,
        "restore_max_abs_err": restore_err,
        "candidate_isolation_max_abs_err": isolation_err,
        "obs_dim": int(flatten_dmc_obs(ts0).shape[0]),
        "reward_repeat_abs_err": float(abs(float(ts_a1.reward or 0.0) - float(ts_a1_repeat.reward or 0.0))),
    }


def _fd_action_jacobian(model: Any, z_t: Any, a_t: Any, eps: float = 1e-3) -> np.ndarray:
    """Zero-backprop finite-difference action Jacobian dz_{t+1}/da_t: (latent_dim, action_dim)."""
    import torch  # type: ignore

    act_dim = int(a_t.shape[-1])
    z_rep = z_t.unsqueeze(0).expand(2 * act_dim, -1)
    a_rep = a_t.unsqueeze(0).expand(2 * act_dim, -1).clone()
    for j in range(act_dim):
        a_rep[2 * j, j] = torch.clamp(a_rep[2 * j, j] + eps, -1.0, 1.0)
        a_rep[2 * j + 1, j] = torch.clamp(a_rep[2 * j + 1, j] - eps, -1.0, 1.0)
    _, z_out = model.dynamics_pre_simnorm(z_rep, a_rep)
    jac = torch.empty((z_t.shape[-1], act_dim), device=z_t.device, dtype=torch.float32)
    for j in range(act_dim):
        da = float(a_rep[2 * j, j] - a_rep[2 * j + 1, j])
        if abs(da) < 1e-8:
            jac[:, j] = 0.0
        else:
            jac[:, j] = (z_out[2 * j] - z_out[2 * j + 1]) / da
    return jac.detach().cpu().numpy()


def run_episode_arm(
    model: Any,
    task_name: str,
    bucket: str,
    shift_cfg: Mapping[str, float],
    seed: int,
    arm: str,
    *,
    device: Any,
    max_steps: int = 500,
    action_repeat: int = 2,
    horizon: int = 3,
    iterations: int = 4,
    num_samples: int = 64,
    num_elites: int = 16,
    num_pi_trajs: int = 8,
    online_budget_steps: int = 30,
    collect_simnorm_z: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run one deterministic FP32 closed-loop episode for a single (task, bucket, seed, arm)."""
    import torch  # type: ignore
    import tdmpc2_frozen as tdf

    t0 = time.monotonic()
    env = make_dmc_env(task_name, seed, shift_cfg)
    env_oracle = make_dmc_env(task_name, seed, shift_cfg) if arm == "true_physics_oracle" else None

    ts = env.reset()
    obs = flatten_dmc_obs(ts)
    init_fp = fingerprint_state(env.physics.get_state())

    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_spec().shape[0])
    latent_dim = int(model.latent_dim)

    # Independent per-episode adaptor (reset strictly at episode start)
    adaptor: Any = None
    if arm == "action_affine_rls":
        adaptor = ActionAffineRLS(act_dim, lam=1.0, rho=0.98)
    elif arm == "phys_state_rls":
        adaptor = PhysStateRLS(obs_dim, act_dim, lam=1.0, rho=0.98)
    elif arm == "logit_ema_bias":
        adaptor = LogitEMABias(latent_dim, alpha=0.25)
    elif arm == "euclid_latent_rls":
        adaptor = EuclidLatentRLS(latent_dim, act_dim, lam=10.0, rho=0.98)

    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed) * 10007 + 17)
    prev_mean = None
    total_return = 0.0
    online_updates = 0

    for step in range(max_steps):
        obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32)
        z_t = model.encode(obs_t.unsqueeze(0)).squeeze(0)
        if collect_simnorm_z is not None and step % 10 == 0:
            collect_simnorm_z.append(z_t.detach().cpu().numpy())

        step_fn = None
        oracle_eval_fn = None
        action_map_fn = None
        arm_num_pi = num_pi_trajs
        arm_min_std = 0.05
        arm_max_std = 2.0

        if arm == "mppi_no_prior_robust":
            arm_num_pi = 0
            arm_min_std = 0.15
            arm_max_std = 2.0
        elif arm == "action_affine_rls" and adaptor.steps > 0:
            s_t = torch.from_numpy(adaptor.scale).to(device=device, dtype=torch.float32)
            b_t = torch.from_numpy(adaptor.bias).to(device=device, dtype=torch.float32)
            action_map_fn = lambda a, s=s_t, b=b_t: torch.clamp(a * s + b, -1.0, 1.0)
        elif arm == "logit_ema_bias" and adaptor.steps > 0:
            b_t = torch.from_numpy(adaptor.bias).to(device=device, dtype=torch.float32)

            def _logit_step(z_in, a_in, _h, b=b_t):
                l_nom, _ = model.dynamics_pre_simnorm(z_in, a_in)
                return tdf.simnorm(l_nom + b, model.simnorm_dim)

            step_fn = _logit_step
        elif arm == "euclid_latent_rls" and adaptor.steps > 0:
            w_t = torch.from_numpy(adaptor.W.astype(np.float32)).to(device=device, dtype=torch.float32)

            def _euclid_step(z_in, a_in, _h, W=w_t):
                _, z_nom = model.dynamics_pre_simnorm(z_in, a_in)
                ones = torch.ones((z_in.shape[0], 1), device=device, dtype=torch.float32)
                phi = torch.cat([z_in, a_in, ones], dim=-1)
                return z_nom + phi @ W

            step_fn = _euclid_step
        elif arm == "phys_state_rls" and adaptor.steps > 0:
            w_t = torch.from_numpy(adaptor.W.astype(np.float32)).to(device=device, dtype=torch.float32)
            # Track physical obs batch across horizon inside a mutable box
            phys_box: Dict[str, Any] = {}

            def _phys_step(z_in, a_in, h_idx, W=w_t, o0=obs_t, box=phys_box):
                n_b = z_in.shape[0]
                if h_idx == 0 or box.get("s") is None or box["s"].shape[0] != n_b:
                    s_cur = o0.unsqueeze(0).expand(n_b, -1)
                else:
                    s_cur = box["s"]
                ones = torch.ones((n_b, 1), device=device, dtype=torch.float32)
                phi = torch.cat([s_cur, a_in, ones], dim=-1)
                s_next = s_cur + phi @ W
                box["s"] = s_next
                return model.encode(s_next)

            step_fn = _phys_step
        elif arm == "true_physics_oracle":
            snap = env.physics.get_state().copy()

            def _oracle_eval(eval_actions, snap0=snap):
                # eval_actions: (H, N, A)
                acts_np = eval_actions.detach().cpu().numpy().astype(np.float64)
                H, N, _ = acts_np.shape
                z_traj = np.empty((H + 1, N, obs_dim), dtype=np.float32)
                z_traj[0] = obs[None, :]
                for i in range(N):
                    env_oracle.physics.set_state(snap0)
                    env_oracle.physics.forward()
                    for h in range(H):
                        a_i = acts_np[h, i]
                        for _ in range(action_repeat):
                            ts_o = env_oracle.step(a_i)
                        z_traj[h + 1, i] = flatten_dmc_obs(ts_o)
                # Batch-encode all (H+1)*N observations on GPU with frozen encoder
                obs_flat = torch.from_numpy(z_traj.reshape((H + 1) * N, obs_dim)).to(device=device, dtype=torch.float32)
                z_all = model.encode(obs_flat).view(H + 1, N, latent_dim)
                vals = torch.zeros(N, device=device, dtype=torch.float32)
                disc = 1.0
                for h in range(H):
                    vals = vals + disc * model.reward(z_all[h], eval_actions[h])
                    disc *= 0.99
                a_last = model.pi(z_all[H], deterministic=True)
                vals = vals + disc * model.q_value(z_all[H], a_last)
                return vals

            oracle_eval_fn = _oracle_eval

        action, prev_mean = tdf.mppi_plan(
            model,
            z_t,
            device=device,
            horizon=horizon,
            iterations=iterations,
            num_samples=num_samples,
            num_elites=num_elites,
            num_pi_trajs=arm_num_pi,
            min_std=arm_min_std,
            max_std=arm_max_std,
            prev_mean=prev_mean,
            step_fn=step_fn,
            oracle_eval_fn=oracle_eval_fn,
            action_map_fn=action_map_fn,
            rng=rng,
        )

        ep_rew = 0.0
        for _ in range(action_repeat):
            ts = env.step(action.astype(np.float64))
            ep_rew += float(ts.reward or 0.0)
            if ts.last():
                break
        total_return += ep_rew
        next_obs = flatten_dmc_obs(ts)

        # Online adaptation strictly within first `online_budget_steps` real transitions
        if adaptor is not None and online_updates < online_budget_steps:
            a_t_gpu = torch.from_numpy(action).to(device=device, dtype=torch.float32)
            l_nom, z_nom = model.dynamics_pre_simnorm(z_t.unsqueeze(0), a_t_gpu.unsqueeze(0))
            z_tp1 = model.encode(torch.from_numpy(next_obs).to(device=device, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            z_nom_np = z_nom.squeeze(0).detach().cpu().numpy()
            l_nom_np = l_nom.squeeze(0).detach().cpu().numpy()
            z_tp1_np = z_tp1.detach().cpu().numpy()
            z_t_np = z_t.detach().cpu().numpy()
            if arm == "action_affine_rls":
                jac_a = _fd_action_jacobian(model, z_t, a_t_gpu)
                adaptor.observe_with_jac(action, z_tp1_np - z_nom_np, jac_a)
            else:
                adaptor.observe(obs, z_t_np, action, next_obs, z_tp1_np, l_nom_np, z_nom_np)
            online_updates += 1

        obs = next_obs
        if ts.last():
            break

    return {
        "return": float(total_return),
        "steps": int(step + 1),
        "online_updates": int(online_updates),
        "init_state_fp": init_fp,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="NV502-04 Stage-0a Official Frozen TD-MPC2 DMControl Probe")
    parser.add_argument("--manifest", type=Path, default=EXP_DIR / "seed_manifest.json")
    parser.add_argument("--ckpt", type=str, default=None, help="Local path to official TD-MPC2 checkpoint")
    parser.add_argument("--hf-repo", type=str, default="nicklashansen/tdmpc2")
    parser.add_argument("--hf-file", type=str, default="mt80-5M.pt")
    parser.add_argument("--tasks", type=str, default="cheetah-run,walker-run")
    parser.add_argument("--phase", choices=("inspect", "calibrate", "full"), default="inspect")
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--num-elites", type=int, default=16)
    parser.add_argument("--num-pi-trajs", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--soft-stop-seconds", type=float, default=1200.0)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    print(f"[NV502-04] Starting phase={args.phase} tasks={args.tasks} out_json={args.out_json}", flush=True)
    dmc_install_info = _ensure_dm_control()
    manifest_check = sm.verify_seed_manifest(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fp32_info = _enforce_strict_fp32(seed=42)

    env_versions: Dict[str, Any] = {"python": sys.version.split()[0], "executable": sys.executable, "dmc_install": dmc_install_info}
    for mod_name in ("torch", "mujoco", "dm_control", "huggingface_hub", "gymnasium"):
        try:
            m = __import__(mod_name)
            env_versions[mod_name] = getattr(m, "__version__", "installed")
        except Exception as exc:
            env_versions[mod_name] = f"MISSING: {exc}"
    import torch  # type: ignore

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env_versions["cuda_available"] = bool(torch.cuda.is_available())
    env_versions["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"[NV502-04] Env versions: {env_versions}", flush=True)

    selected_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    payload: Dict[str, Any] = {
        "topic": "NV502-04",
        "phase": args.phase,
        "status": "running",
        "selected_tasks": selected_tasks,
        "mppi_config": {
            "horizon": args.horizon,
            "iterations": args.iterations,
            "num_samples": args.num_samples,
            "num_elites": args.num_elites,
            "num_pi_trajs": args.num_pi_trajs,
            "max_steps": args.max_steps,
            "action_repeat": args.action_repeat,
            "online_id_budget_steps": manifest["online_id_budget_steps"],
        },
        "env_versions": env_versions,
        "fp32_enforcement": fp32_info,
        "seed_manifest_verification": {k: v for k, v in manifest_check.items() if k != "probe_seeds"},
        "checkpoints": {},
        "dmc_tasks_audit": {},
        "simnorm_sparsity": {},
        "episodes": {},
    }
    _atomic_write_json_no_bom(args.out_json, payload)

    if args.phase == "inspect":
        ckpt_path, source_uri, repo_files = resolve_checkpoint(args.ckpt, args.hf_repo, args.hf_file)
        payload["checkpoints"]["default"] = inspect_checkpoint(ckpt_path, source_uri, repo_files=repo_files)
        payload["status"] = "completed_inspect"
        payload["wall_seconds"] = round(time.monotonic() - t_start, 3)
        _atomic_write_json_no_bom(args.out_json, payload)
        return 0

    import tdmpc2_frozen as tdf

    seeds_to_run = manifest_check["probe_seeds"][:1] if args.phase == "calibrate" else manifest_check["probe_seeds"]
    shift_buckets: Dict[str, Dict[str, float]] = manifest["shift_buckets"]
    simnorm_z_samples: List[np.ndarray] = []

    # Load official single-task checkpoints & run pre-rollout hard assertions
    models: Dict[str, Any] = {}
    for task_name in selected_tasks:
        hf_file = f"dmcontrol/{task_name}-1.pt"
        ckpt_path, source_uri, _ = resolve_checkpoint(None, args.hf_repo, hf_file)
        ckpt_info = inspect_checkpoint(ckpt_path, source_uri)
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = obj.get("model", obj)
        model = tdf.FrozenTDMPC2(sd, simnorm_dim=8).to(device=device, dtype=torch.float32)
        models[task_name] = model
        payload["checkpoints"][task_name] = {
            "source_uri": source_uri,
            "sha256": ckpt_info["sha256"],
            "file_size_mb": ckpt_info["file_size_mb"],
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "latent_dim": model.latent_dim,
            "simnorm_dim": model.simnorm_dim,
            "num_q": model.num_q,
        }
        # Hard assertions: t=0 zero leakage, arm parity, Oracle snapshot isolation
        t0_obs_by_regime: Dict[str, np.ndarray] = {}
        oracle_iso: Dict[str, Any] = {}
        for bname, scfg in shift_buckets.items():
            env_chk = make_dmc_env(task_name, seeds_to_run[0], scfg)
            ts0 = env_chk.reset()
            t0_obs_by_regime[bname] = flatten_dmc_obs(ts0)
            if bname == "mass_3x":
                oracle_iso = verify_oracle_snapshot_isolation(env_chk, model.action_dim)
        t0_check = sm.assert_zero_t0_leakage(t0_obs_by_regime, atol=1e-6)
        arm_cfgs = {
            arm: {
                "action_dim": model.action_dim,
                "obs_dim": model.obs_dim,
                "max_steps": args.max_steps,
                "action_limit": 1.0,
                "control_hz": int(round(1.0 / (0.02 * args.action_repeat))),
            }
            for arm in STAGE0A_ARMS
        }
        parity_check = sm.assert_arm_parity(arm_cfgs)
        assert oracle_iso["passed"], f"Oracle snapshot isolation failed on {task_name}: {oracle_iso}"
        payload["dmc_tasks_audit"][task_name] = {
            "t0_leakage_check": t0_check,
            "arm_parity_check": parity_check,
            "oracle_snapshot_isolation": oracle_iso,
        }
        print(
            f"[NV502-04] Loaded {task_name}: obs={model.obs_dim} act={model.action_dim} "
            f"sha={ckpt_info['sha256'][:12]} t0_ok={t0_check['passed']} iso_ok={oracle_iso['passed']}",
            flush=True,
        )
    _atomic_write_json_no_bom(args.out_json, payload)

    # Execute paired seed-by-seed matrix with incremental JSON checkpointing
    completed_seeds: List[int] = []
    soft_stopped = False
    for seed_idx, seed in enumerate(seeds_to_run):
        if time.monotonic() - t_start >= args.soft_stop_seconds:
            soft_stopped = True
            print(f"[NV502-04] Soft-stop reached at {time.monotonic() - t_start:.1f}s before seed {seed}", flush=True)
            break
        seed_key = str(seed)
        payload["episodes"][seed_key] = {}
        for task_name in selected_tasks:
            payload["episodes"][seed_key][task_name] = {}
            model = models[task_name]
            for bname, scfg in shift_buckets.items():
                payload["episodes"][seed_key][task_name][bname] = {}
                for arm in STAGE0A_ARMS:
                    # Skip Oracle on ID bucket (ID is nominal physics, Oracle == nominal)
                    if bname == "id" and arm == "true_physics_oracle":
                        continue
                    collect_z = simnorm_z_samples if (seed_idx == 0 and arm == "frozen_tdmpc2" and bname in ("id", "mass_3x")) else None
                    res = run_episode_arm(
                        model,
                        task_name,
                        bname,
                        scfg,
                        seed,
                        arm,
                        device=device,
                        max_steps=args.max_steps,
                        action_repeat=args.action_repeat,
                        horizon=args.horizon,
                        iterations=args.iterations,
                        num_samples=args.num_samples,
                        num_elites=args.num_elites,
                        num_pi_trajs=args.num_pi_trajs,
                        online_budget_steps=manifest["online_id_budget_steps"],
                        collect_simnorm_z=collect_z,
                    )
                    payload["episodes"][seed_key][task_name][bname][arm] = res
                    print(
                        f"[NV502-04] seed={seed} ({seed_idx+1}/{len(seeds_to_run)}) {task_name} {bname} {arm}: "
                        f"ret={res['return']:.1f} steps={res['steps']} t={res['wall_seconds']:.2f}s",
                        flush=True,
                    )
        completed_seeds.append(seed)
        if simnorm_z_samples and not payload["simnorm_sparsity"]:
            payload["simnorm_sparsity"] = compute_simnorm_stats(np.stack(simnorm_z_samples, axis=0), simnorm_dim=8)
            print(
                f"[NV502-04] SimNorm stats: frac<1e-3={payload['simnorm_sparsity']['frac_lt_1e_3']:.3f} "
                f"eff_supp={payload['simnorm_sparsity']['mean_effective_support']:.2f}/8",
                flush=True,
            )
        payload["completed_seeds"] = completed_seeds
        payload["wall_seconds"] = round(time.monotonic() - t_start, 3)
        _atomic_write_json_no_bom(args.out_json, payload)

    # Compute registered scoring summary over completed seeds
    if completed_seeds:
        shift_only_buckets = [b for b in shift_buckets.keys() if b != "id"]
        per_slice: Dict[str, Any] = {}
        # Also aggregate equal-weighted across all (task, shift_bucket) per seed
        agg_f0: Dict[int, float] = {s: 0.0 for s in completed_seeds}
        agg_fs: Dict[int, float] = {s: 0.0 for s in completed_seeds}
        agg_os: Dict[int, float] = {s: 0.0 for s in completed_seeds}
        agg_bs: Dict[str, Dict[int, float]] = {a: {s: 0.0 for s in completed_seeds} for a in DEPLOYABLE_ARMS}
        agg_b0: Dict[str, Dict[int, float]] = {a: {s: 0.0 for s in completed_seeds} for a in DEPLOYABLE_ARMS}
        n_slices = len(selected_tasks) * len(shift_only_buckets)

        for task_name in selected_tasks:
            f0_map = {s: payload["episodes"][str(s)][task_name]["id"]["frozen_tdmpc2"]["return"] for s in completed_seeds}
            b0_maps = {
                a: {s: payload["episodes"][str(s)][task_name]["id"][a]["return"] for s in completed_seeds}
                for a in DEPLOYABLE_ARMS
            }
            for bname in shift_only_buckets:
                fs_map = {s: payload["episodes"][str(s)][task_name][bname]["frozen_tdmpc2"]["return"] for s in completed_seeds}
                os_map = {s: payload["episodes"][str(s)][task_name][bname]["true_physics_oracle"]["return"] for s in completed_seeds}
                bs_maps = {
                    a: {s: payload["episodes"][str(s)][task_name][bname][a]["return"] for s in completed_seeds}
                    for a in DEPLOYABLE_ARMS
                }
                per_slice[f"{task_name}__{bname}"] = sm.compute_bucket_metrics(
                    completed_seeds, f0_map, fs_map, os_map, bs_maps, b0_maps
                )
                for s in completed_seeds:
                    agg_f0[s] += f0_map[s] / n_slices
                    agg_fs[s] += fs_map[s] / n_slices
                    agg_os[s] += os_map[s] / n_slices
                    for a in DEPLOYABLE_ARMS:
                        agg_bs[a][s] += bs_maps[a][s] / n_slices
                        agg_b0[a][s] += b0_maps[a][s] / n_slices

        agg_metrics = sm.compute_bucket_metrics(completed_seeds, agg_f0, agg_fs, agg_os, agg_bs, agg_b0)
        sim_sparse = bool(payload["simnorm_sparsity"].get("frac_lt_1e_3", 0.0) >= 0.20)
        verdict = sm.evaluate_stage0a_verdict(
            agg_metrics, n_valid_seeds=len(completed_seeds), simnorm_sparse_verified=sim_sparse
        )
        payload["registered_summary"] = {
            "n_completed_seeds": len(completed_seeds),
            "aggregate_equal_weight": agg_metrics,
            "per_slice": per_slice,
            "stage0a_verdict": verdict,
        }
        print(
            f"[NV502-04] SUMMARY (n={len(completed_seeds)}): drop={agg_metrics['frozen_drop_pct']['point']:.1f}% "
            f"oracle_rec={agg_metrics['oracle_recovery_pct']['point']:.1f}% verdict={verdict['disposition']}",
            flush=True,
        )

    payload["status"] = "soft_stopped" if soft_stopped else f"completed_{args.phase}"
    payload["wall_seconds"] = round(time.monotonic() - t_start, 3)
    _atomic_write_json_no_bom(args.out_json, payload)
    print(json.dumps({"ok": True, "phase": args.phase, "status": payload["status"], "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
