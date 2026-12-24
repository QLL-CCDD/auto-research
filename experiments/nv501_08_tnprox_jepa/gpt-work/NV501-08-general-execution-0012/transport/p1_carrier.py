"""Pinned LeWM Cube carrier; only the measured simulator produces success labels."""

from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from p1_planners import ACT_DIM, BLOCK

HERE = Path(__file__).resolve().parent
WHEEL = "stable_worldmodel-0.1.1-py3-none-any.whl"
TABULATE_WHEEL = "tabulate-0.9.0-py3-none-any.whl"
TABULATE_SHA = "024ca478df22e9340661486f85298cff5f6dcdba14f3813e8830015b9ed1948f"
WHEEL_SHA = "00eaabd9e046e6364b3d1db47e5b365a0f628aea3a9376d6a407f75cbbbd2ef5"
WEIGHTS_SHA = "2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89"
REFERENCE_SEEDS = tuple(range(47001, 47061))
REFERENCE_TARGET = 12000
PLAY = Path("/root/gpufree-data/ogbench_data/cube-single-play-v0.npz")


def digest(path):
    value = sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(2**20), b""):
            value.update(part)
    return value.hexdigest()


def load_worldmodel_source():
    wheel = HERE / WHEEL
    if digest(wheel) != WHEEL_SHA:
        raise ValueError("Invalid SWM 0.1.1 wheel digest")
    folder = HERE / "swm_runtime"
    with zipfile.ZipFile(wheel) as archive:
        # Preserve the wheel's package-local XML files required by MuJoCo.
        archive.extractall(folder)
    tabulate = HERE / TABULATE_WHEEL
    if digest(tabulate) != TABULATE_SHA:
        raise ValueError("Invalid tabulate runtime wheel digest")
    sys.path.insert(0, str(tabulate))
    sys.path.insert(0, str(folder))
    import gymnasium as gym
    import stable_worldmodel

    if not gym.spec("swm/OGBCube-v0"):
        raise RuntimeError("Pinned stable-worldmodel did not register official Cube")
    return stable_worldmodel


def clean_kwargs(cfg, key):
    return {k: v for k, v in cfg[key].items() if k != "_target_"}


def load_model(device):
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Embedder, MLP, Predictor
    from transformers import ViTConfig, ViTModel

    weight_path = HERE / "weights.pt"
    checksum = digest(weight_path)
    if checksum != WEIGHTS_SHA:
        raise ValueError("Weights do not match official b0747c50 LFS SHA-256")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    enc = config["encoder"]
    if (enc["size"], enc["image_size"], enc["patch_size"]) != ("tiny", 224, 14):
        raise ValueError("Unexpected official encoder config")
    encoder = ViTModel(
        ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                  intermediate_size=768, image_size=224, patch_size=14),
        add_pooling_layer=False, use_mask_token=enc["use_mask_token"],
    )
    encoder.config.interpolate_pos_encoding = True
    projector = clean_kwargs(config, "projector")
    prediction_projector = clean_kwargs(config, "pred_proj")
    projector["norm_fn"] = partial(torch.nn.BatchNorm1d)
    prediction_projector["norm_fn"] = partial(torch.nn.BatchNorm1d)
    model = LeWM(encoder=encoder, predictor=Predictor(**clean_kwargs(config, "predictor")),
                 action_encoder=Embedder(**clean_kwargs(config, "action_encoder")),
                 projector=MLP(**projector), pred_proj=MLP(**prediction_projector))
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("state_dict", weights), strict=True)
    model.interpolate_pos_encoding = True
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32), checksum


@torch.no_grad()
def encode(model, images, device):
    if (images.ndim != 4 or images.shape[1:] != (224, 224, 3)
            or images.dtype != np.uint8):
        raise ValueError(f"Unexpected official render input {images.dtype} {images.shape}")
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device=device, dtype=torch.float32)
    x = x.permute(0, 3, 1, 2).div_(255)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    z = model.encode({"pixels": x[:, None]})["emb"][:, 0]
    if z.dtype != torch.float32 or z.shape != (len(images), 192):
        raise ValueError("Official LeWM encoding does not have 192D FP32 shape")
    return z


def make_env(terminate=True):
    import gymnasium as gym
    return gym.make(
        "swm/OGBCube-v0", env_type="single", ob_type="states", multiview=False, width=224,
        height=224, visualize_info=False, terminate_at_goal=terminate, mode="data_collection",
        max_episode_steps=1000,
    )


def render(env):
    frame = env.unwrapped.render(camera="front_pixels")
    return np.asarray(frame).copy()


def set_state(env, qpos, qvel):
    env.unwrapped.set_state(np.asarray(qpos, dtype=np.float64).copy(),
                            np.asarray(qvel, dtype=np.float64).copy())


def begin(env, pair, qpos, qvel, target, orientation, protocol):
    import mujoco
    env.reset(seed=pair["seed"])
    sim = env.unwrapped
    velocity = np.zeros_like(qvel) if protocol == "ngc_100" else qvel
    set_state(env, qpos, velocity)
    sim.set_target_pos(0, target.copy(), orientation.copy())
    mujoco.mj_forward(sim._model, sim._data)
    if not np.allclose(sim._data.qpos, qpos, rtol=0, atol=1e-10):
        raise ValueError(f"Initial qpos mismatch for {protocol} seed {pair['seed']}")
    if not np.allclose(sim._data.qvel, velocity, rtol=0, atol=1e-10):
        raise ValueError(f"Initial qvel mismatch for {protocol} seed {pair['seed']}")
    state = np.r_[sim._data.qpos, sim._data.qvel]
    identity = sha256(state.astype("<f8", copy=False).tobytes()).hexdigest()
    already_success = bool(sim._compute_successes()[0])
    if protocol == "ngc_100" and already_success:
        raise ValueError(f"Excluded NGC initial success for seed {pair['seed']}")
    return state, identity, already_success


def advance(env, actions, protocol):
    frames = []
    done = success = False
    cause = None
    steps = 0
    for steps, action in enumerate(actions, start=1):
        _, _, terminated, truncated, info = env.step(action)
        success = bool(info["success"])
        if terminated or truncated or success:
            done = True
            cause = "success" if success else ("terminated" if terminated else "truncated")
            break
        if protocol == "ngc_100" and steps % BLOCK == 0 and steps > len(actions) - 3 * BLOCK:
            frames.append(render(env))
    if not done and protocol == "official_default":
        frames = [render(env)]
    return success, done, cause, steps, frames


def replay_oracle(env, actions):
    for step, action in enumerate(actions, start=1):
        _, _, terminated, truncated, info = env.step(action)
        if bool(info["success"]):
            return {"success": True, "steps": step, "termination": "success"}
        if terminated or truncated:
            return {"success": False, "steps": step, "termination": "env_end"}
    return {"success": False, "steps": len(actions), "termination": "recorded_prefix_exhausted"}


def render_play(env):
    with np.load(PLAY, allow_pickle=False) as disk:
        qpos, qvel, terminal = (disk[k] for k in ("qpos", "qvel", "terminals"))
    sim = env.unwrapped
    if qpos.shape[1:] != sim._data.qpos.shape or qvel.shape[1:] != sim._data.qvel.shape:
        raise ValueError("Play NPZ and official sensor carrier have different state dimensions")
    ends = np.flatnonzero(terminal.reshape(-1)) + 1
    starts = np.r_[0, ends[:-1]]
    permutation = np.random.default_rng(REFERENCE_SEEDS[0]).permutation(len(ends))
    transitions = 0
    for ep in permutation:
        if transitions >= REFERENCE_TARGET:
            return
        first, end = int(starts[ep]), int(ends[ep])
        steps = min(REFERENCE_TARGET - transitions, end - first - 1)
        if steps < 1:
            continue
        frames = []
        for row in range(first, first + steps + 1):
            set_state(env, qpos[row], qvel[row])
            frames.append(render(env))
        transitions += steps
        yield frames, {"episode": int(ep), "start_row": first, "steps": steps}
    if transitions < REFERENCE_TARGET:
        raise ValueError(f"Only {transitions} valid play NPZ transitions")


def collect_reference(env):
    remaining = REFERENCE_TARGET
    for seed in REFERENCE_SEEDS:
        if remaining == 0:
            return
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        frames = [render(env)]
        steps = min(remaining, 210)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        for step in range(steps):
            if step % BLOCK == 0:
                action = rng.uniform(-1, 1, ACT_DIM).astype(np.float32)
            _, _, terminated, truncated, _ = env.step(action)
            frames.append(render(env))
            if terminated or truncated:
                break
        actual = len(frames) - 1
        remaining -= actual
        yield frames, {"seed": seed, "steps": actual}
    if remaining:
        raise ValueError(f"Offline seed capacity short by {remaining} transitions")


def cache_reference(model, device, eval_manifest, probe_seeds, holdout_seeds):
    if set(REFERENCE_SEEDS) & (set(probe_seeds) | set(holdout_seeds)):
        raise ValueError("Offline RNG window overlaps signed evaluation splits")
    env = make_env(terminate=False)
    z, delta, origins = [], [], []
    use_play = PLAY.is_file()
    try:
        env.reset(seed=REFERENCE_SEEDS[0])
        # The public play buffer is a separately named release and trajectory
        # population, distinct from quentinll's expert replay row grid.
        iterations = render_play(env) if use_play else collect_reference(env)
        for images, origin in iterations:
            latent = torch.cat([encode(model, np.stack(images[i:i + 32]), device)
                                for i in range(0, len(images), 32)])
            z.append(latent[:-1])
            delta.append(latent[1:] - latent[:-1])
            origins.append(origin)
    finally:
        env.close()
    return torch.cat(z), torch.cat(delta), {
        "type": "ogbench_public_cube_single_play" if use_play else "separate_seed_simulation",
        "source": str(PLAY) if use_play else "swm/OGBCube-v0",
        "sha256": digest(PLAY) if use_play else None,
        "source_seed_window": [REFERENCE_SEEDS[0], REFERENCE_SEEDS[-1]],
        "reference_transitions": sum(r["steps"] for r in origins),
        "reference_episode_segments": origins,
        "eval_source": eval_manifest["source_url"],
        "transitions_cross_episode": False,
    }
