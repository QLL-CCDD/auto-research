"""Single managed GPU execution of the signed NV501-08 five-planner P1."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
remote_deps = Path("/root/gpufree-data/pydeps")
if remote_deps.is_dir():
    sys.path.append(str(remote_deps))

import numpy as np
import torch

import p1_carrier as cube
from p1_geometry import Geometry, summarize_protocol
import p1_planners as planner
import tier1_harness as th

PROTOCOLS = {"official_default": (25, 50), "ngc_100": (100, 200)}
CEM_BATCH = 2
GRAD_BATCH = 32
BLOCKS_PER_REPLAN = 5
REPLAN_STEPS = BLOCKS_PER_REPLAN * planner.BLOCK
HARD_LOCAL_WALL = int(os.environ.get("P1_WALL", "3200"))
HARD_LOCAL_CPU = int(os.environ.get("P1_CPU", "4500"))


class ResourceStop(RuntimeError):
    pass


def dump(out, payload):
    th.atomic_write_json_no_bom(out, payload)


def fence():
    torch.cuda.synchronize()


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def check_cpu_wall(start, cpu_start):
    if time.monotonic() - start > HARD_LOCAL_WALL:
        raise ResourceStop("P1 elapsed limit reached; result time reserved")
    if time.process_time() - cpu_start > HARD_LOCAL_CPU:
        raise ResourceStop("P1 CPU limit reached; result time reserved")


def signal_handler(signum, frame):
    raise ResourceStop(f"Near-hard-limit signal {signum}")


def planner_result_to_cpu(result):
    return {
        "actions": result.actions.cpu().numpy().reshape(-1, REPLAN_STEPS, planner.ACT_DIM),
        "trajectory": result.trajectory.cpu().tolist(),
        "cost": result.cost.cpu().tolist(),
        "iterations": result.iterations.cpu().tolist(),
        "value_evals": result.value_evals.cpu().tolist(),
        "gradient_evals": result.gradient_evals.cpu().tolist(),
        "transition_evals": result.transition_evals.cpu().tolist(),
        "line_trials": result.line_trials.cpu().tolist(),
        "solve_prefix_batch_wall_seconds": [result.prefix_wall_seconds] * len(result.actions),
    }


def batched_solve(model, method, sweep, history, executed, goals, seeds, scales, protocol_idx, round_idx):
    batch_size = CEM_BATCH if method == "cem" else GRAD_BATCH
    merged = {k: [] for k in sweep}
    for start in range(0, len(seeds), batch_size):
        end = start + batch_size
        env_count = len(seeds[start:end])
        batch = planner.Batch(model, history[start:end], executed[start:end], goals[start:end], *scales)
        rngs = planner.rngs_for(seeds[start:end], protocol_idx, round_idx, history.device)
        fence()
        begin = time.monotonic()
        outputs = planner.solve(batch, method, sweep, rngs)
        fence()
        wall = time.monotonic() - begin
        for k, output in outputs.items():
            converted = planner_result_to_cpu(output)
            for row in range(env_count):
                raw = {key: values[row] for key, values in converted.items()}
                raw["solve_shared_batch_wall_seconds"] = wall
                raw["solve_batch_size"] = env_count
                raw["prefix_wall_amortized_per_row"] = raw["solve_prefix_batch_wall_seconds"] / env_count
                raw["prefix_shared_k"] = list(sweep)
                merged[k].append(raw)
    return merged


def start_pair(env, protocol, pair, index, arrays):
    prefix = f"{protocol}_"
    return cube.begin(env, pair, arrays[prefix + "qpos"][index], arrays[prefix + "qvel"][index],
                      arrays[prefix + "target_pos"][index], arrays[prefix + "target_quat"][index],
                      protocol)


def check_protocol(envs, protocol, pairs, data, holdout):
    references = [start_pair(env, protocol, pair, i, data) for i, (env, pair) in enumerate(zip(envs, pairs))]
    _, max_steps = PROTOCOLS[protocol]
    arm_config = {}
    for method in planner.METHODS:
        arm_config[method] = {
            "action_dim": envs[0].action_space.shape[0], "obs_dim": 192, "max_steps": max_steps,
            "action_limit": float(np.max(envs[0].action_space.high)),
            "control_hz": 1.0 / float(envs[0].unwrapped.control_timestep()),
            "replan_steps": REPLAN_STEPS, "model_horizon": planner.HORIZON,
        }
    if not (np.all(envs[0].action_space.low == -1) and np.all(envs[0].action_space.high == 1)):
        raise ValueError("Simulator action bounds differ from frozen common action projection")
    parity = th.assert_arm_parity(arm_config)
    same_state = {}
    same_pixels = {}
    probe_env = cube.make_env()
    try:
        # Check both exact paired resets and the actual render exposed to a
        # planner at identical state with the invisible target moved.
        for method in planner.METHODS:
            repeated = start_pair(probe_env, protocol, pairs[0], 0, data)
            same_state[method] = repeated[0]
            same_pixels[method] = cube.render(probe_env)
        sim = probe_env.unwrapped
        before = cube.render(probe_env)
        target_offset = data[f"{protocol}_target_pos"][0].copy()
        target_offset[0] += 0.05
        sim.set_target_pos(0, target_offset)
        import mujoco
        mujoco.mj_forward(sim._model, sim._data)
        after = cube.render(probe_env)
        goal_leak = th.assert_zero_t0_leakage({"paired_target": before, "moved_hidden_marker": after}, atol=1e-6)
    finally:
        probe_env.close()
    state_leakage = th.assert_zero_t0_leakage(same_state, atol=1e-6)
    pixel_leakage = th.assert_zero_t0_leakage(same_pixels, atol=1e-6)
    fingerprints = [r[1] for r in references]
    if len(set(fingerprints)) != len(pairs):
        raise ValueError(f"Repeated physical start states in {protocol}")
    if set(holdout) & {p["seed"] for p in pairs}:
        raise ValueError("Signed probe seeds intersect withheld seeds")
    return {"parity": parity, "arm_settings": arm_config, "state_t0": state_leakage,
            "pixels_t0": pixel_leakage, "hidden_marker_t0": goal_leak,
            "start_state_ids": fingerprints, "already_success_at_start": [r[2] for r in references]}


def run_cell(envs, records, model, method, k, protocol, pairs, data,
             latent_start, goals, scales, p_idx, initial, check_budget):
    _, max_steps = PROTOCOLS[protocol]
    active = []
    raw_rows = []
    try:
        for i, (env, pair) in enumerate(zip(envs, pairs)):
            _, state_id, t0_success = start_pair(env, protocol, pair, i, data)
            row = dict(pair, method=method, k=k, state_id=state_id, t0_success=t0_success,
                       steps=0, replans=[], success=False, termination=None)
            raw_rows.append(row)
            active.append(i)
        history = latent_start[:, None]
        executed = history.new_empty((len(active), 0, planner.BLOCK * planner.ACT_DIM))
        check_budget()
        step_seconds = 0.
        for round_index in range(math.ceil(max_steps / REPLAN_STEPS)):
            if not active:
                break
            check_budget()
            if round_index == 0 and initial is not None:
                chosen = initial[k]
            else:
                chosen = batched_solve(model, method, (k,), history, executed, goals[active],
                                       [pairs[i]["seed"] for i in active], scales, p_idx, round_index)[k]
            next_active, images, prev_blocks = [], [], []
            start_time = time.monotonic()
            for idx, plan in zip(active, chosen):
                row = raw_rows[idx]
                actions = plan.pop("actions")
                remaining = max_steps - row["steps"]
                actions = actions[:remaining]
                success, done, cause, count, frames = cube.advance(envs[idx], actions, protocol)
                row["steps"] += count
                row["replans"].append(dict(plan, actions=actions[:count].tolist(),
                                           primitive_steps_executed=count, round=round_index,
                                           rollout_context_frames=history.shape[1]))
                if done or row["steps"] >= max_steps:
                    row["success"] = success
                    row["termination"] = cause or "protocol_timeout"
                else:
                    next_active.append(idx)
                    images.extend(frames)
                    if protocol == "ngc_100":
                        last = actions[-2 * planner.BLOCK:]
                        prev_blocks.append(((last - scales[0].cpu().numpy()) / scales[1].cpu().numpy())
                                           .reshape(2, planner.BLOCK * planner.ACT_DIM))
            step_seconds += time.monotonic() - start_time
            active = next_active
            if active:
                if protocol == "official_default":
                    history = cube.encode(model, np.stack(images), goals.device)[:, None]
                    executed = history.new_empty((len(active), 0, planner.BLOCK * planner.ACT_DIM))
                else:
                    if len(images) != 3 * len(active):
                        raise ValueError("NGC stride-five observation history incomplete")
                    z = [cube.encode(model, np.stack(images[i:i + 32]), goals.device)
                         for i in range(0, len(images), 32)]
                    history = torch.cat(z).reshape(len(active), 3, -1)
                    executed = tensor(np.asarray(prev_blocks))
        return {"primitive_step_and_render_wall_seconds": step_seconds}
    finally:
        records.extend(raw_rows)


def apply_geometry(geometry, rows, guard):
    for method in planner.METHODS:
        plans = [p for row in rows if row["method"] == method for p in row["replans"]]
        for start in range(0, len(plans), 96):
            guard()
            chunk = plans[start:start + 96]
            values = geometry.score(tensor([p["trajectory"] for p in chunk]))
            for i, plan in enumerate(chunk):
                for key, matrix in values.items():
                    plan[key] = matrix[i]


def profile(model, latents, goals, seeds, scales, remaining_wall, remaining_cpu, env_sample):
    """Measure all solvers on-device before executing the paired matrix.

    Estimate using timeout-depth for all episodes; no measured success or label
    enters a budget decision. Profile calls are accounted as preflight work.
    """
    measurements = {}
    wall_started, cpu_started = time.monotonic(), time.process_time()
    for method in planner.METHODS:
        W = CEM_BATCH if method == "cem" else GRAD_BATCH
        width = min(len(seeds), W)
        # Subsequent NGC replans use the longest legal context.
        history = latents[:width, None].expand(-1, 3, -1).contiguous()
        actions = latents.new_zeros((width, 2, planner.BLOCK * planner.ACT_DIM))
        sweep = (None,) if method == "cem" else (10,)
        fence()
        # Include once-only optimizer/runtime initialization in the spent
        # budget, without multiplying it by the number of gradient steps.
        warm_w, warm_c = time.monotonic(), time.process_time()
        batched_solve(model, method, sweep, history, actions, goals[:width],
                      seeds[:width], scales, 2, 0)
        fence()
        warm_w, warm_c = time.monotonic()-warm_w, time.process_time()-warm_c
        start_w, start_c = time.monotonic(), time.process_time()
        result = batched_solve(model, method, sweep, history, actions, goals[:width],
                               seeds[:width], scales, 2, 0)
        elapsed_w, elapsed_c = time.monotonic() - start_w, time.process_time() - start_c
        rows = result[sweep[0]]
        if not all(math.isfinite(r["cost"]) for r in rows):
            raise ValueError(f"Non-finite planner probe loss in {method}")
        fitting = sum(math.ceil(limit / REPLAN_STEPS) for _, limit in PROTOCOLS.values())
        if method == "cem":
            factor = math.ceil(len(seeds) / W) * fitting
        else:
            logical = fitting * sum(planner.K_VALUES)
            if method != "trust_region":
                logical -= len(PROTOCOLS) * (sum(planner.K_VALUES) - max(planner.K_VALUES))
            factor = math.ceil(len(seeds) / W) * logical / 10
        measurements[method] = {
            "warmup_wall": warm_w, "warmup_cpu": warm_c,
            "batch_size": width, "calibration_budget": sweep[0],
            "full_timeout_scale_factor": factor, "wall_seconds": elapsed_w,
            "cpu_seconds": elapsed_c, "forecast_all_timeout_wall": elapsed_w * factor,
            "forecast_all_timeout_cpu": elapsed_c * factor,
            "transition_evals": sum(r["transition_evals"] for r in rows),
            "line_search_trials": sum(r["line_trials"] for r in rows),
        }
    # Budget accounting reserves time for environment actions, rendering,
    # geometry and serialization. Actual consumption is also checked per replan.
    # All 17 configurations, nominal replay, and a separate reference cache.
    # Include 20% slack above measured simulation + render cost. No early wins.
    steps = len(seeds)*sum(17*limit+offset for offset,limit in PROTOCOLS.values())
    renders = len(seeds)*17*(2 + 8*3)
    env_wall, env_cpu = [steps*env_sample["step"][j]+renders*env_sample["render"][j]
                         for j in range(2)]
    reserve_wall = max(410, 1.2*env_wall + 275)
    reserve_cpu = max(575, 1.2*env_cpu + 375)
    wall = sum(row["forecast_all_timeout_wall"] for row in measurements.values()) + reserve_wall
    cpu = sum(row["forecast_all_timeout_cpu"] for row in measurements.values()) + reserve_cpu
    remaining_wall -= time.monotonic() - wall_started
    remaining_cpu -= time.process_time() - cpu_started
    return {"by_method": measurements, "wall_reserve_seconds": reserve_wall,
            "env_calibration":env_sample, "all_timeout_sim_steps":steps,"render_bound":renders,
            "env_wall_estimate":env_wall,"env_cpu_estimate":env_cpu,
            "cpu_reserve_seconds": reserve_cpu, "projected_all_timeout_wall_seconds": wall,
            "projected_all_timeout_cpu_seconds": cpu, "remaining_wall_seconds": remaining_wall,
            "remaining_cpu_seconds": remaining_cpu, "throughput_wall_seconds": time.monotonic() - wall_started,
            "throughput_cpu_seconds": time.process_time() - cpu_started,
            "complete_matrix_fits": wall <= remaining_wall and cpu <= remaining_cpu}


def gate_summary(methods, oracle, pairs, holdout, state_ids):
    rates = {}
    for name, summary in methods.items():
        cell = summary["cells"][str(summary["global_peak_k"])]
        rates[name] = cell["success"] / cell["n"]
    nominal = np.mean([a["success"] for a in oracle]).item()
    definitions = {"probe_state_ids":state_ids,"probe_seeds":[p["seed"] for p in pairs],
                   "holdout_state_ids":None,"holdout_partition_file":"tnprox_seed_partition.json",
                   "nominal": "official-success recorded-expert-prefix replay, same reset",
                   "nominal_sr": nominal, "baseline_srs": rates}
    try:
        receipt = th.evaluate_gate0_probe(nominal, rates, [p["seed"] for p in pairs],
                                          holdout, probe_state_ids=state_ids,
                                          holdout_state_ids=None)
    except ValueError as exc:
        return dict(definitions, verdict="UNRESOLVED_MISSING_FROZEN_HOLDOUT_STATE_IDS", detail=str(exc))
    return dict(definitions, receipt=receipt)


def stop_evidence(summary, spectra, time_fair=None):
    protocols = list(summary)
    saturation = {}
    rates = {}
    for p in protocols:
        methods = summary[p]["methods"]
        saturation[p], rates[p] = {}, {}
        for m in ("lbfgs", "trust_region", "grasp", "adam"):
            method = methods[m]
            key = str(method["global_peak_k"])
            density = method["density"]
            subset = {d: (density[d]["success_by_k"][key] / density[d]["n_seeds"]
                          if density[d]["n_seeds"] else None) for d in ("all", "low")}
            saturation[p][m] = subset
            rates[p][m] = method["inversion"]["ten_pp_inverted_u"]
    s1 = any(all(all(v is not None and v >= 0.85 for v in saturation[p][m].values())
                 for p in protocols) for m in ("lbfgs", "grasp"))
    auc = {p: {m: {d: a["normal_residual_by_step"]["auc"]
                    for d, a in summary[p]["methods"][m]["density"].items()}
               for m in planner.METHODS if m != "cem"} for p in protocols}
    gaps = [r["energy_rank_gap_ratio"] for r in spectra if r["energy_rank_gap_ratio"] is not None]
    return {
        "saturation_line_1": {"observed": s1, "rates": saturation},
        "tuned_inversion_line_2": {"inversions": rates, "rates_at_peak": saturation,
                                  "comparable_cost_check": time_fair,
                                  "observed": None},
        "normal_separation_line_3": {"auroc_threshold": 0.65, "auroc": auc,
                                     "cells_below_threshold": [
                                         [p, m, d] for p, arm in auc.items() for m, layers in arm.items()
                                         for d, value in layers.items() if value is not None and value < 0.65],
                                     "observed": None},
        "latent_gap_line_4": {"energy_rank_gap_interpretation": "Raw spectra retained for independent review",
                              "median_gap_ratio": float(np.median(gaps)) if gaps else None,
                              "observed": None},
    }


def run(out, payload, start, cpu_start):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    device = torch.device("cuda:0")
    cube.load_worldmodel_source()
    evaluation_meta = json.loads((cube.HERE / "eval_pairs.json").read_text(encoding="utf-8"))
    evaluation_path = cube.HERE / "eval_pairs.npz"
    if cube.digest(evaluation_path) != evaluation_meta["eval_pairs_sha256"]:
        raise ValueError("Evaluation pair NPZ hash mismatch")
    partition_file = cube.HERE / "tnprox_seed_partition.json"
    if cube.digest(partition_file) != evaluation_meta["partition_sha256"]:
        raise ValueError("Seed partition hash mismatch")
    partition = json.loads(partition_file.read_text(encoding="utf-8"))
    probe, holdout = partition["probe_seeds"], partition["holdout_seeds"]
    pairs = evaluation_meta["pairs"]
    if (
        probe != list(range(8101, 8133)) or set(probe) & set(holdout)
        or any([p["seed"] for p in pairs[protocol]] != probe for protocol in PROTOCOLS)
    ):
        raise ValueError("Evaluation indices violate the frozen seed partition")
    assets = dict(np.load(evaluation_path, allow_pickle=False))
    model, sha = cube.load_model(device)
    payload["preflight"] = {"torch": torch.__version__, "GPU": torch.cuda.get_device_name(device),
                            "fp32": True, "allow_tf32": False, "checkpoint_sha256": sha,
                            "checkpoint_strict_load": True}
    payload["evaluation_pairs"] = evaluation_meta
    scales = (tensor(assets["action_mean"]), tensor(assets["action_scale"]))
    goal_z, start_z, envs = {}, {}, []
    payload["approach"] = {
        "horizon_model_blocks": planner.HORIZON, "primitive_steps_per_model_block": planner.BLOCK,
        "replan_primitive_steps": REPLAN_STEPS, "k": planner.K_VALUES, "arms": planner.METHODS,
        "cem": {"samples": planner.CEM_POP, "elite": planner.CEM_ELITE,
                "iterations": planner.CEM_STEPS, "control": "official workload; compare realized cost"},
        "initialization": "shared physical zero action center; no proposal",
        "trust_region": {"physical_l2_radius": planner.TR_RADIUS, "adam_lr": planner.ADAM_LR},
        "grasp": {"state_lr": planner.GRASP_STATE_LR, "action_lr": planner.GRASP_ACTION_LR,
                  "state_noise_std": planner.GRASP_NOISE, "sync_period": planner.GRASP_SYNC_PERIOD,
                  "sync_steps": planner.GRASP_SYNC_STEPS, "adaptation": "one-step lifted predictor over finite history; action/state gradients decoupled"},
    }
    prep_wall, prep_cpu = time.monotonic(), time.process_time()
    guard = lambda: check_cpu_wall(start, cpu_start)
    try:
        envs = [cube.make_env() for _ in probe]
        for protocol in PROTOCOLS:
            goal_z[protocol] = cube.encode(model, assets[f"{protocol}_goal_pixels"], device)
            start_z[protocol] = cube.encode(model, assets[f"{protocol}_start_pixels"], device)
            payload["preflight"][protocol] = check_protocol(envs, protocol, pairs[protocol], assets, holdout)
        guard()
        payload["env_preflight_seconds"] = [time.monotonic()-prep_wall, time.process_time()-prep_cpu]
        dump(out, payload)
        calibration=cube.make_env(terminate=False)
        try:
            # Probe reset only. The warm-up has no success-dependent branch.
            start_pair(calibration,"ngc_100",pairs["ngc_100"][0],0,assets)
            cube.render(calibration)
            noop=np.zeros(planner.ACT_DIM,dtype=np.float32)
            sample={}
            for key,n,fn in [("step",64,lambda:calibration.step(noop)),
                             ("render",12,lambda:cube.render(calibration))]:
                w,c=time.monotonic(),time.process_time()
                for _ in range(n): fn()
                sample[key]=[(time.monotonic()-w)/n,(time.process_time()-c)/n]
        finally:
            calibration.close()
        survey = profile(model, start_z["ngc_100"], goal_z["ngc_100"], probe, scales,
                         HARD_LOCAL_WALL - (time.monotonic() - start),
                         HARD_LOCAL_CPU - (time.process_time() - cpu_start),sample)
        payload["throughput_preflight"] = survey
        if not survey["complete_matrix_fits"]:
            raise ResourceStop("Frozen complete matrix projected beyond the caps at measured FP32 throughput")
        preflight_env_wall, preflight_env_cpu = time.monotonic() - prep_wall, time.process_time() - prep_cpu
        reference_wall, reference_cpu = time.monotonic(), time.process_time()
        z, dz, ref_meta = cube.cache_reference(model, device, evaluation_meta, probe, holdout)
        geometry = Geometry(z, dz)
        payload["reference_source"] = ref_meta
        payload["density"] = {p: dict(zip(("boundaries", "goal_distances", "strata"), geometry.density(goal_z[p])))
                              for p in PROTOCOLS}
        payload["spectra"] = geometry.spectra()
        fence()
        payload["one_time_cost"] = {"env_validation_and_planner_profile_wall_seconds": preflight_env_wall,
                                    "env_validation_and_planner_profile_cpu_seconds": preflight_env_cpu,
                                    "offline_cache_density_spectra_wall_seconds": time.monotonic() - reference_wall,
                                    "offline_cache_density_spectra_cpu_seconds": time.process_time() - reference_cpu}
        dump(out, payload)
        for protocol_index, (protocol, (offset, _)) in enumerate(PROTOCOLS.items()):
            rows = payload["records"][protocol] = []
            oracle = []
            for i, (env, pair) in enumerate(zip(envs, pairs[protocol])):
                start_pair(env, protocol, pair, i, assets)
                oracle.append(dict(cube.replay_oracle(env, assets[f"{protocol}_replay"][i, :offset]),
                                   seed=pair["seed"]))
            payload["nominal_replay"][protocol] = oracle
            for method in planner.METHODS:
                guard()
                budgets = (None,) if method == "cem" else planner.K_VALUES
                can_share = method in ("adam", "lbfgs", "grasp")
                initial = None
                if can_share:
                    prefix_start=time.monotonic(),time.process_time()
                    first_history = start_z[protocol][:, None]
                    empty = first_history.new_empty((len(probe), 0, planner.ACT_DIM * planner.BLOCK))
                    initial = batched_solve(model, method, budgets, first_history, empty,
                                            goal_z[protocol], probe, scales, protocol_index, 0)
                    payload.setdefault("shared_prefix_cost",[]).append(dict(protocol=protocol,method=method,
                        wall_seconds=time.monotonic()-prefix_start[0],cpu_seconds=time.process_time()-prefix_start[1]))
                for k in budgets:
                    guard()
                    stage_wall, stage_cpu = time.monotonic(), time.process_time()
                    stats = run_cell(envs, rows, model, method, k, protocol, pairs[protocol], assets,
                                     start_z[protocol], goal_z[protocol], scales, protocol_index, initial, guard)
                    stats.update({"protocol": protocol, "method": method, "k": k,
                                  "wall_seconds": time.monotonic() - stage_wall,
                                  "cpu_seconds": time.process_time() - stage_cpu,
                                  "first_solve_inherited": can_share})
                    payload["online_cost"].append(stats)
                    dump(out, payload)
                    print(f"P1_CELL {protocol} {method} {k} wall={stats['wall_seconds']:.2f}", flush=True)
            if len(rows) != 17 * len(probe) or any(not r["termination"] for r in rows):
                raise RuntimeError("P1 did not complete all same-seed protocol cells")
            diag_wall, diag_cpu = time.monotonic(), time.process_time()
            apply_geometry(geometry, rows, guard)
            spectrum = summarize_protocol(rows, pairs[protocol], payload["density"][protocol]["strata"])
            spectrum["gate0"] = gate_summary(spectrum["methods"], oracle, pairs[protocol], holdout,
                                             payload["preflight"][protocol]["start_state_ids"])
            spectrum["oracle_headroom_at_global_peak"] = {}
            strata = payload["density"][protocol]["strata"]
            for name, method_summary in spectrum["methods"].items():
                peak = str(method_summary["global_peak_k"])
                headroom = spectrum["oracle_headroom_at_global_peak"][name] = {}
                for layer, values in method_summary["density"].items():
                    indexes = [i for i, group in enumerate(strata) if layer == "all" or layer == group]
                    n = len(indexes)
                    nominal_wins = sum(oracle[i]["success"] for i in indexes)
                    wins = values["success_by_k"][peak]
                    headroom[layer] = {"n": n, "nominal_success": nominal_wins,
                                       "method_success": wins,
                                       "nominal_minus_method_fraction": (nominal_wins - wins) / n if n else None}
            spectrum["diagnostics_wall_seconds"] = time.monotonic() - diag_wall
            spectrum["diagnostics_cpu_seconds"] = time.process_time() - diag_cpu
            payload["summary_by_protocol"][protocol] = spectrum
            dump(out, payload)
        payload["stop_evidence"] = stop_evidence(payload["summary_by_protocol"], payload["spectra"])
        payload["matrix_complete"] = True
        payload["status"] = "completed"
    finally:
        for env in envs:
            env.close()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", required=True, type=Path)
    args = args.parse_args()
    start, cpu_start = time.monotonic(), time.process_time()
    payload = {
        "request": "NV501-08-general-execution-0012-f5fd44d30c", "matrix_complete": False,
        "runtime": json.loads(os.environ.get("P1_RUNTIME","{}")),
        "status": "running", "records": {}, "nominal_replay": {}, "online_cost": [],
        "summary_by_protocol": {},
    }
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(HARD_LOCAL_WALL)
    try:
        run(args.out, payload, start, cpu_start)
    except ResourceStop as exc:
        payload.update(status="budget_incomplete", error=str(exc))
    except Exception as exc:
        traceback.print_exc()
        payload.update(status="infrastructure", error=str(exc), traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        payload["process_wall_seconds"] = time.monotonic() - start
        payload["process_cpu_seconds"] = time.process_time() - cpu_start
        payload["n_rows_written"] = sum(map(len, payload["records"].values()))
        dump(args.out, payload)
    print(payload["status"], payload.get("error", ""), payload["process_wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
