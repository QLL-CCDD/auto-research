"""Frozen ensemble and the four planners in the signed Stage-0a protocol."""

import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ('mppi', 'ccem', 'icem', 'pgd')
HORIZON = 15
MEMBERS = 5
WIDTH = 64
ROUNDS = 6
PGD_STEPS = 3
COST_LIMIT = 5.0


class Ensemble(nn.Module):
    def __init__(self, observations, actions):
        super().__init__()
        channels = [observations + actions, WIDTH, WIDTH, observations + 2]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for n_in, n_out in zip(channels, channels[1:]):
            weight = torch.empty(MEMBERS, n_in, n_out)
            weight.uniform_(-1 / math.sqrt(n_in), 1 / math.sqrt(n_in))
            self.weights.append(nn.Parameter(weight))
            self.biases.append(nn.Parameter(torch.zeros(MEMBERS, 1, n_out)))
        self.register_buffer('obs_mean', torch.zeros(observations))
        self.register_buffer('obs_std', torch.ones(observations))
        self.register_buffer('discount', 0.99 ** torch.arange(HORIZON, dtype=torch.float32))

    def forward(self, obs, action):
        value = torch.cat((obs, action), dim=-1)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            value = F.silu(torch.baddbmm(bias, value, weight))
        value = torch.baddbmm(self.biases[-1], value, self.weights[-1])
        return obs + value[..., :-2], value[..., -2], value[..., -1]

    def rollout(self, observations, actions):
        """Return ensemble means per time step with independent member trajectories."""
        observations = observations.to(dtype=torch.float32)
        actions = actions.to(dtype=torch.float32)
        batch, particles, horizon, dim = actions.shape
        state = (observations - self.obs_mean) / self.obs_std
        state = state[:, None, :].expand(batch, particles, -1).reshape(batch * particles, -1)
        state = state.unsqueeze(0).expand(MEMBERS, -1, -1)
        controls = actions.reshape(batch * particles, horizon, dim).unsqueeze(0).expand(MEMBERS, -1, -1, -1)
        rewards, costs = [], []
        for timestep in range(horizon):
            state, reward, log_cost = self(state, controls[:, :, timestep])
            rewards.append(reward.mean(dim=0))
            costs.append(F.softplus(log_cost).mean(dim=0))
        return (torch.stack(rewards, dim=-1).reshape(batch, particles, horizon),
                torch.stack(costs, dim=-1).reshape(batch, particles, horizon))


def fit_model(model, arrays, seconds, synchronize, now, check_budget):
    device = model.obs_mean.device
    obs, action, next_obs, reward, cost = (torch.as_tensor(v, device=device, dtype=torch.float32) for v in arrays)
    model.obs_mean.copy_(obs.mean(dim=0))
    model.obs_std.copy_(obs.std(dim=0).clamp_min(1e-2))
    norm_obs = (obs - model.obs_mean) / model.obs_std
    norm_next = (next_obs - model.obs_mean) / model.obs_std
    generator = torch.Generator(device=device).manual_seed(52126)
    bootstrap = torch.randint(len(obs), (MEMBERS, len(obs)), generator=generator, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    synchronize()
    started = now()
    batches = 0
    while now() - started < seconds:
        check_budget()
        for _ in range(16):
            indices = bootstrap.gather(1, torch.randint(len(obs), (MEMBERS, 256), generator=generator, device=device))
            state, reward_hat, log_cost = model(norm_obs[indices], action[indices])
            cost_hat = F.softplus(log_cost).clamp_min(1e-8)
            loss = (F.mse_loss(state, norm_next[indices]) + 5 * F.mse_loss(reward_hat, reward[indices])
                    + F.poisson_nll_loss(cost_hat, cost[indices], log_input=False))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batches += 1
        synchronize()
    if not torch.isfinite(loss).item():
        raise RuntimeError('non-finite ensemble training loss')
    model.eval().requires_grad_(False)
    return {'seconds': now() - started, 'updates': batches, 'final_loss': float(loss), 'positive_transitions': int((cost > 0).sum())}


def scores(model, obs, actions, horizon_left):
    rewards, costs = model.rollout(obs, actions)
    mask = torch.arange(HORIZON, device=actions.device) < horizon_left
    return (rewards * model.discount * mask).sum(dim=-1), (costs * mask).sum(dim=-1)


def weighted_elites(rewards, costs, budget, k, lexicographic=False):
    safe = costs <= budget
    # Stable sort preserves reward ordering on tied violations, including all feasible candidates.
    reward_order = rewards.argsort(dim=1, descending=True, stable=True)
    violation = (costs - budget).clamp_min(0).gather(1, reward_order)
    indices = reward_order.gather(1, violation.argsort(dim=1, stable=True))[:, :k]
    elite_is_safe = safe.gather(1, indices)
    fallback = ~safe.any(dim=1)
    elite_cost = costs.gather(1, indices)
    elite_reward = rewards.gather(1, indices)
    if lexicographic:
        active = elite_is_safe | fallback[:, None]
        elite_weights = active / active.sum(dim=1, keepdim=True)
    else:
        safe_logits = elite_reward.masked_fill(~elite_is_safe, -torch.inf)
        fallback_logits = -(elite_cost - elite_cost[:, :1]) / 0.25
        elite_weights = torch.where(fallback[:, None], fallback_logits, safe_logits).softmax(dim=1)
    return indices, elite_weights, safe.sum(dim=1), fallback


class Planner:
    def __init__(self, arm, model, seeds, particles, low, high):
        self.arm, self.model, self.particles = arm, model, particles
        device = model.obs_mean.device
        self.low = torch.as_tensor(low, device=device, dtype=torch.float32)
        self.high = torch.as_tensor(high, device=device, dtype=torch.float32)
        self.generators = [torch.Generator(device=device).manual_seed(173_000 + seed) for seed in seeds]
        self.mean = torch.zeros(len(seeds), HORIZON, len(low), device=device, dtype=torch.float32)
        self.shifted_elites = None
        self.t0_candidates = None

    def noise(self, n, colored=False):
        shape = (n, HORIZON, self.mean.shape[-1])
        noise = torch.stack([torch.randn(shape, generator=g, device=self.mean.device) for g in self.generators])
        if colored:
            frequencies = torch.fft.rfftfreq(HORIZON, device=noise.device).clamp_min(1 / HORIZON)
            scale = frequencies.rsqrt()
            scale /= ((scale[0].square() + 2 * scale[1:].square().sum()) / HORIZON).sqrt()
            noise = torch.fft.irfft(torch.fft.rfft(noise, dim=-2) * scale[:, None], n=HORIZON, dim=-2)
        return noise

    def clip(self, actions):
        return torch.maximum(torch.minimum(actions, self.high), self.low)

    def shift(self, sequence):
        return torch.cat((sequence[..., 1:, :], torch.zeros_like(sequence[..., :1, :])), dim=-2)

    @torch.no_grad()
    def step(self, obs, remaining_budget, episode_steps_left, mark=lambda name: None, capture=False):
        obs = obs.to(dtype=torch.float32)
        remaining_budget = remaining_budget.to(dtype=torch.float32)
        horizon_left = min(HORIZON, episode_steps_left)
        budget = remaining_budget[:, None].clamp_min(0) * horizon_left / episode_steps_left
        if self.arm in ('ccem', 'icem'):
            action_seq, diag = self.cem(obs, budget, horizon_left, mark, capture)
        else:
            action_seq, diag = self.mppi(obs, budget, horizon_left, mark)
        self.mean = self.shift(action_seq)
        return self.clip(action_seq[:, 0]), diag

    def mppi(self, obs, budget, horizon_left, mark):
        candidates = self.clip(self.mean[:, None] + 0.55 * self.noise(self.particles))
        candidates[:, 0] = self.mean
        mark('sample')
        reward, cost = scores(self.model, obs, candidates, horizon_left)
        mark('forward')
        raw_feasible = (cost <= budget).sum(dim=1)
        if self.arm == 'pgd':
            for _ in range(PGD_STEPS):
                with torch.enable_grad():
                    candidates = candidates.detach().requires_grad_()
                    _, predicted_cost = scores(self.model, obs, candidates, horizon_left)
                    excess = (predicted_cost - budget).clamp_min(0)
                    gradient, = torch.autograd.grad(predicted_cost.sum(), candidates)
                step = 0.5 * excess / (gradient.square().sum(dim=(-2, -1)) + 1e-6)
                candidates = self.clip(candidates - step[..., None, None] * gradient)
            mark('repair')
            reward, cost = scores(self.model, obs, candidates, horizon_left)
            mark('recheck')
        feasible = cost <= budget
        fallback = ~feasible.any(dim=1)
        logits = reward / 0.2
        if self.arm == 'pgd':
            admissible = logits.masked_fill(~feasible, -torch.inf)
            k = max(1, self.particles // 10)
            risk, indices = cost.topk(k, dim=1, largest=False)
            fallback_logits = torch.full_like(logits, -torch.inf).scatter(1, indices, -(risk - risk[:, :1]) / 0.25)
            logits = torch.where(fallback[:, None], fallback_logits, admissible)
        else:
            fallback = torch.zeros_like(fallback)
        weights = logits.softmax(dim=1)
        seq = (candidates * weights[..., None, None]).sum(dim=1)
        mark('update')
        return seq, self.diagnostics(raw_feasible, feasible.sum(dim=1), weights, fallback, budget, self.particles)

    def cem(self, obs, budget, horizon_left, mark, capture):
        colored = self.arm == 'icem'
        mean = self.mean
        sigma = torch.full_like(mean, 0.65)
        elites = self.shifted_elites
        for iteration in range(ROUNDS):
            n = max(8, round(self.particles / 1.25 ** iteration)) if colored else self.particles
            candidates = self.clip(mean[:, None] + sigma[:, None] * self.noise(n, colored=colored))
            if colored and elites is not None:
                reuse = min(n // 2, max(1, elites.shape[1] // 2))
                candidates[:, 1:reuse + 1] = elites[:, :reuse]
            if not colored or iteration == ROUNDS - 1:
                candidates[:, 0] = mean
            mark('sample')
            reward, cost = scores(self.model, obs, candidates, horizon_left)
            mark('forward')
            k = max(2, n // 10)
            index, weights, feasible_count, fallback = weighted_elites(reward, cost, budget, k, colored)
            gather = index[..., None, None].expand(-1, -1, HORIZON, mean.shape[-1])
            elites = candidates.gather(1, gather)
            proposed = (elites * weights[..., None, None]).sum(dim=1)
            variance = ((elites - proposed[:, None]).square() * weights[..., None, None]).sum(dim=1)
            mean = 0.1 * mean + 0.9 * proposed
            sigma = 0.1 * sigma + 0.9 * variance.sqrt().clamp_min(0.08)
            mark('update')
        if colored:
            self.shifted_elites = self.shift(elites)
            self.shifted_elites[..., -1, :] = self.clip(0.65 * self.noise(elites.shape[1])[:, :, -1])
        if capture:
            self.t0_candidates = candidates.detach()
        final_seq = elites[:, 0]
        return final_seq, self.diagnostics(feasible_count, feasible_count, weights, fallback, budget, n)

    @staticmethod
    def diagnostics(pre, post, weights, fallback, budget, n):
        ess = weights.square().sum(dim=1).reciprocal()
        return torch.stack((pre.float(), post.float(), ess, fallback.float(), budget[:, 0], torch.full_like(ess, n)), dim=1)


def full_safety_jacobian(model, obs, candidates):
    def individual(state, controls):
        _, costs = model.rollout(state[None], controls[None, None])
        return costs[0, 0]

    states = obs[:, None, :].expand(-1, candidates.shape[1], -1).flatten(0, 1)
    controls = candidates.flatten(0, 1)
    return torch.func.vmap(torch.func.jacrev(individual, argnums=1))(states, controls)
