"""CPU-only engineering check on training/calibration seeds, without a queue submission."""

import json
import time

from probe import CAL_SEEDS, EnvBatch, HERE, activate, cpu_seconds, torch_setup


def main():
    start = time.perf_counter()
    deps = activate(HERE / 'deps')
    import numpy as np
    from probe_env import collect
    from probe_metrics import auroc, distribution
    from probe_planners import ARMS, HORIZON, Ensemble, Planner, fit_model, full_safety_jacobian, weighted_elites

    torch = torch_setup()
    arrays, collection = collect(256)
    model = Ensemble(arrays[0].shape[1], arrays[1].shape[1])
    fit = fit_model(model, arrays, 0.2, lambda: None, time.perf_counter, lambda: None)
    obs = torch.tensor(arrays[0][:2])
    balance = torch.full((2,), 5.0)
    plans = {}
    for arm in ARMS:
        planner = Planner(arm, model, CAL_SEEDS[:2], 12, np.full(2, -1, dtype=np.float32), np.ones(2, dtype=np.float32))
        action, diag = planner.step(obs, balance, 1000)
        assert action.shape == (2, 2) and diag.shape == (2, 6)
        assert torch.isfinite(action).all() and torch.isfinite(diag).all()
        assert (action.abs() <= 1).all()
        plans[arm] = {'action_shape': list(action.shape), 'diagnostic_shape': list(diag.shape)}
    jac = full_safety_jacobian(model, obs, torch.zeros((2, 2, HORIZON, 2)))
    assert jac.shape == (4, HORIZON, HORIZON, 2) and torch.isfinite(jac).all()
    mask = torch.triu(torch.ones((HORIZON, HORIZON), dtype=torch.bool), diagonal=1)
    assert (jac[:, mask] == 0).all()
    for lex in (False, True):
        indices, weights, count, fallback = weighted_elites(
            torch.tensor([[30., 2., 1.], [10., 9., 8.]]), torch.tensor([[2., 0., 1.], [4., 3., 2.]]),
            torch.tensor([[0.], [0.]]), 2, lex,
        )
        assert indices[:, 0].tolist() == [1, 2] and count.tolist() == [1, 0]
        assert fallback.tolist() == [False, True] and weights[0].tolist() == [1.0, 0.0]
    assert auroc([0, 1, 1], [1, 1, 2])['auroc'] == 0.75
    with EnvBatch(CAL_SEEDS) as batch:
        observed, bounds = batch.exchange('reset', CAL_SEEDS)
        assert np.stack(observed).shape == (24, obs.shape[1])
        repeated, _ = batch.exchange('reset', CAL_SEEDS)
        t0_diff = float(np.max(np.abs(np.asarray(observed) - repeated)))
        assert t0_diff <= 1e-6, f'paired t=0 observations differ by {t0_diff}'
        low, _, hz = bounds[0]
        environment_ms = []
        scene_cpu_before = batch.cpu
        for _ in range(20):
            tick = time.perf_counter()
            batch.exchange('step', [np.zeros_like(low)] * 24)
            environment_ms.append(1000 * (time.perf_counter() - tick))
        scene_cpu = batch.cpu - scene_cpu_before
    print(json.dumps({'outcome': 'engineering_smoke_pass', 'CPU_only': True, 'calibration_seeds': list(CAL_SEEDS),
                      'versions': deps['versions'], 'collection': collection, 'short_fit': fit, 'planners': plans,
                      'jacobian_shape': list(jac.shape), 'control_hz': hz, 'max_initial_pair_difference': t0_diff,
                      'parallel_simulator_ms': distribution(environment_ms),
                      'scene_cpu_seconds_for_480_steps': scene_cpu, 'wall_seconds': time.perf_counter() - start,
                      'cpu_seconds': cpu_seconds()}), flush=True)


if __name__ == '__main__':
    main()
