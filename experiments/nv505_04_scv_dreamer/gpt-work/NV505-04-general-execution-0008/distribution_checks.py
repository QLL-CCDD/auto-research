"""Stage-0 checks for the shared action distribution and sample isolation."""

import math

import torch
from dreamer import log_prob


def distribution_checks(device):
    rng = torch.Generator(device=device).manual_seed(505041)
    results = {}
    values = torch.tensor([-25., -8., -2., -0.25, 0., 0.25, 2., 8., 25.], device=device)
    mean, std = torch.full_like(values, 0.35), torch.full_like(values, 0.81)
    expected_jacobian = [
        2 * (math.log(2) - abs(u) - math.log1p(math.exp(-2 * abs(u))))
        for u in values.tolist()
    ]
    normal = torch.distributions.Normal(mean, std)
    expected_density = [
        -0.5 * ((u - 0.35) / 0.81) ** 2 - math.log(0.81) - math.log(2 * math.pi) / 2 - jac
        for u, jac in zip(values.tolist(), expected_jacobian)
    ]
    observed = log_prob(mean.unsqueeze(-1), std.unsqueeze(-1), values.unsqueeze(-1))
    observed_jacobian = normal.log_prob(values) - observed
    # The largest FP32 subtraction here is of order 500.
    for key, actual, expect, atol in (
        ("log_prob", observed, expected_density, 1.3e-4),
        ("log_jacobian", observed_jacobian, expected_jacobian, 6e-5),
    ):
        errors = [abs(x - y) for x, y in zip(actual.tolist(), expect)]
        results[key] = {
            "pre_tanh": values.tolist(), "observed": actual.tolist(), "reference": expect,
            "max_abs_error": max(errors), "atol": atol, "passed": max(errors) <= atol,
        }

    mean = torch.tensor(0.35, device=device, requires_grad=True)
    log_std = torch.tensor(math.log(0.81), device=device, requires_grad=True)
    std = log_std.exp()
    u = mean + std * 0.4
    du, dlog_scale = torch.autograd.grad(
        log_prob(mean[None], std[None], u.detach()[None]), (mean, log_std),
    )
    score = torch.stack((du, dlog_scale))
    reference_score = torch.tensor([0.4 / 0.81, 0.4 ** 2 - 1], device=device)
    score_error = float((score - reference_score).abs().max())
    results["score_fixed_pretanh"] = {
        "observed": score.tolist(), "reference": reference_score.tolist(),
        "max_abs_error": score_error, "atol": 2e-6, "passed": score_error <= 2e-6,
    }

    # For f(tanh(u)) = tanh(u)^2 compare score and pathwise derivatives
    # for both location and log-scale under the same Gaussian draws.
    draws = 131072
    eps = torch.randn(draws, device=device, generator=rng)
    mean, std = mean.detach(), std.detach()
    action = (mean + std * eps).tanh()
    payoff = action.square()
    score_samples = torch.stack((payoff * eps / std, payoff * (eps.square() - 1)))
    path_mu = 2 * action * (1 - payoff)
    path_samples = torch.stack((path_mu, path_mu * std * eps))
    differences = score_samples - path_samples
    discrepancy = differences.mean(-1)
    se = differences.std(dim=-1, unbiased=True) / math.sqrt(draws)
    threshold = 5 * se + 2e-6
    results["reparameterization_identity"] = {
        "keys": ["mean", "log_std"], "draws": draws, "seed": 505041,
        "score_mean": score_samples.mean(-1).tolist(), "pathwise_mean": path_samples.mean(-1).tolist(),
        "paired_mean_difference": discrepancy.tolist(), "paired_standard_error": se.tolist(),
        "tolerance": threshold.tolist(), "passed": bool((discrepancy.abs() <= threshold).all()),
    }

    # Generic sample provenance fixture. No coefficient or SCV estimator is constructed.
    batches = torch.tensor([0, 0, 1, 1, 2, 2], device=device)
    trajectories = torch.tensor([7, 8, 7, 9, 10, 11], device=device)
    observations = torch.tensor([1., 3., 7., 11., 13., 17.], device=device)
    keep = (batches != batches[0]) & (trajectories != trajectories[0])
    perturbed = observations.clone()
    perturbed[~keep] += 200
    reference = (11. + 13. + 17.) / 3
    observed, after = float(observations[keep].mean()), float(perturbed[keep].mean())
    results["cross_batch_independence_fixture"] = {
        "batch_ids": batches.tolist(), "trajectory_ids": trajectories.tolist(),
        "held_out_index": 0, "excluded_indices": (~keep).nonzero().flatten().tolist(),
        "included_indices": keep.nonzero().flatten().tolist(),
        "observations": observations.tolist(), "perturbed": perturbed.tolist(),
        "unperturbed_mean": observed, "perturbed_mean": after, "reference": reference,
        "atol": 2e-6, "passed": abs(observed - reference) <= 2e-6 and observed == after,
    }
    return results
