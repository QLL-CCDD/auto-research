"""Frozen FP32 LeWM planners with a shared feasible action box."""

from dataclasses import dataclass
import math
import time

import torch

HORIZON = 5
BLOCK = 5
ACT_DIM = 5
DIM = HORIZON * BLOCK * ACT_DIM
HISTORY = 3
K_VALUES = (10, 30, 100, 250)
METHODS = ("adam", "lbfgs", "trust_region", "grasp", "cem")
CEM_STEPS, CEM_POP, CEM_ELITE = 30, 300, 30
ADAM_LR = 0.05
TR_RADIUS = 0.5 * math.sqrt(DIM)
LBFGS_MEMORY = 10
LINE_SEARCH_MAX = 8
GRASP_STATE_LR = 0.08
GRASP_ACTION_LR = 0.08
GRASP_NOISE = 0.004
GRASP_SYNC_PERIOD = 10
GRASP_SYNC_STEPS = 2


@dataclass
class Plan:
    actions: torch.Tensor
    trajectory: torch.Tensor
    cost: torch.Tensor
    iterations: torch.Tensor
    value_evals: torch.Tensor
    gradient_evals: torch.Tensor
    transition_evals: torch.Tensor
    line_trials: torch.Tensor
    prefix_wall_seconds: float


class Batch:
    def __init__(self, model, state, history_actions, goal, mean, scale):
        self.started = time.monotonic()
        self.model = model
        self.state = state
        self.history_actions = history_actions
        self.goal = goal
        self.mean = mean
        self.scale = scale
        self.batch_size = len(state)
        self.value_evals = torch.zeros(len(state), dtype=torch.int64, device=state.device)
        self.gradient_evals = torch.zeros_like(self.value_evals)
        self.transition_evals = torch.zeros_like(self.value_evals)

    def center(self):
        return self.state.new_zeros((self.batch_size, DIM))

    def standardize(self, raw):
        x = raw.reshape(*raw.shape[:-1], HORIZON, BLOCK, ACT_DIM)
        return ((x - self.mean) / self.scale).flatten(-2)

    def rollout(self, raw, grad=False):
        batch = self.batch_size
        trajectories_per_row = raw.numel() // (batch * DIM)
        self.value_evals += trajectories_per_row
        self.transition_evals += trajectories_per_row * HORIZON
        if grad:
            self.gradient_evals += trajectories_per_row
        action = self.standardize(raw).reshape(batch * trajectories_per_row, HORIZON, BLOCK * ACT_DIM)
        states = self.state.repeat_interleave(trajectories_per_row, dim=0)
        previous = self.history_actions.repeat_interleave(trajectories_per_row, dim=0)
        action_embeddings = self.model.action_encoder(torch.cat((previous, action), dim=1))
        predicted = list(states.unbind(1))
        history = states.shape[1]
        for tick in range(HORIZON):
            end = history + tick
            start = max(0, end - HISTORY)
            context = torch.stack(predicted[start:end], dim=1)
            predicted.append(self.model.predict(context, action_embeddings[:, start:end])[:, -1])
        return torch.stack(predicted[-HORIZON:], dim=1).reshape(
            *raw.shape[:-1], HORIZON, self.state.shape[-1]
        )

    def cost(self, raw, grad=False):
        final = self.rollout(raw, grad=grad)[..., -1, :]
        goal = self.goal if raw.ndim == 2 else self.goal[:, None]
        return (final - goal).square().sum(dim=-1)

    def lifted_predictions(self, raw, virtual):
        """Independent one-step calls with stop-gradient on state windows."""
        state = torch.cat((self.state, virtual.detach()), dim=1)
        action = torch.cat((self.history_actions, self.standardize(raw)), dim=1)
        embeddings = self.model.action_encoder(action)
        history = self.state.shape[1]
        prediction = []
        for n_context in range(history, HISTORY + 1):
            end_steps = [history + tick for tick in range(HORIZON)
                         if min(history + tick, HISTORY) == n_context]
            if not end_steps:
                continue
            idx = [[i for i in range(end - n_context, end)] for end in end_steps]
            out = self.model.predict(
                state[:, idx].flatten(0, 1), embeddings[:, idx].flatten(0, 1)
            )[:, -1]
            prediction.append(out.reshape(len(raw), len(idx), -1))
        self.value_evals += 1
        self.gradient_evals += 1
        self.transition_evals += HORIZON
        return torch.cat(prediction, dim=1)

    @torch.no_grad()
    def finish(self, actions, iterations, line_trials=None):
        z = self.rollout(actions)
        loss = (z[:, -1] - self.goal).square().sum(dim=-1)
        if isinstance(iterations, int):
            iterations = torch.full_like(self.value_evals, iterations)
        if line_trials is None:
            line_trials = torch.zeros_like(self.value_evals)
        result = Plan(actions.detach().clone(), z, loss, iterations.detach().clone(),
                      self.value_evals.clone(), self.gradient_evals.clone(),
                      self.transition_evals.clone(), line_trials.clone(), 0.)
        if z.is_cuda:
            torch.cuda.synchronize(z.device)
        result.prefix_wall_seconds = time.monotonic() - self.started
        return result


def rngs_for(seeds, protocol_index, round_index, device):
    out = []
    for seed in seeds:
        rng = torch.Generator(device=device)
        rng.manual_seed(int(seed + 100_003 * protocol_index + 13_007 * round_index))
        out.append(rng)
    return out


def project(x, radius=None):
    x = x.clamp(-1, 1)
    if radius is not None:
        x = x * (radius / x.norm(dim=-1, keepdim=True).clamp_min(radius))
    return x


def adam(batch, budgets, trust=False):
    actions = batch.center().requires_grad_(True)
    optimizer = torch.optim.Adam([actions], lr=ADAM_LR)
    results = {}
    if trust and len(budgets) != 1:
        raise ValueError("Cosine schedule depends on K, so trust-region cannot share prefixes")
    for iteration in range(1, max(budgets) + 1):
        if trust:
            frac = (iteration - 1) / max(max(budgets) - 1, 1)
            optimizer.param_groups[0]["lr"] = ADAM_LR * (0.05 + 0.95 * (1 + math.cos(math.pi * frac)) / 2)
        loss = batch.cost(actions, grad=True)
        actions.grad, = torch.autograd.grad(loss.sum(), actions)
        optimizer.step()
        with torch.no_grad():
            actions.copy_(project(actions, TR_RADIUS if trust else None))
        if iteration in budgets:
            results[iteration] = batch.finish(actions, iteration)
    return results


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def lbfgs_direction(grad, history):
    q = grad
    weighted = []
    for s, y, rho in reversed(history):
        alpha = rho * dot(s, q)
        weighted.append(alpha)
        q = q - alpha * y
    scales = torch.ones_like(q[:, :1])
    for s, y, rho in history:
        scales = torch.where(rho > 0, (dot(s, y) / dot(y, y).clamp_min(1e-14)).clamp(1e-4, 100), scales)
    r = scales * q
    for (s, y, rho), alpha in zip(history, reversed(weighted)):
        r = r + s * (alpha - rho * dot(y, r))
    return -r


def loss_grad(batch, actions):
    actions = actions.detach().requires_grad_(True)
    value = batch.cost(actions, grad=True)
    grad, = torch.autograd.grad(value.sum(), actions)
    return value.detach(), grad.detach()


def lbfgs(batch, budgets):
    actions = batch.center()
    cost, grad = loss_grad(batch, actions)
    history = []
    completed = torch.zeros_like(batch.value_evals)
    line_trials = torch.zeros_like(completed)
    active = torch.ones(len(actions), dtype=torch.bool, device=actions.device)
    results = {}
    for iteration in range(1, max(budgets) + 1):
        if torch.any(active).item():
            direction = lbfgs_direction(grad, history)
            projected_displacement = project(actions + direction) - actions
            direction = torch.where(dot(grad, projected_displacement) < 0, direction, -grad)
            next_actions = actions
            todo = active.clone()
            with torch.no_grad():
                for ls in range(LINE_SEARCH_MAX):
                    proposal = project(actions + (0.5 ** ls) * direction)
                    step = proposal - actions
                    slope = dot(grad, step)[:, 0]
                    trial_cost = batch.cost(proposal)
                    accept = (slope < 0) & torch.isfinite(trial_cost) & (
                        trial_cost <= cost + 1e-4 * slope
                    ) & todo
                    line_trials += todo
                    next_actions = torch.where(accept[:, None], proposal, next_actions)
                    todo &= ~accept
                    if not torch.any(todo).item():
                        break
            active &= ~todo
            new_cost, new_grad = loss_grad(batch, next_actions)
            s, y = next_actions - actions, new_grad - grad
            sy = dot(s, y)
            valid = sy > (1e-8 * s.norm(dim=-1, keepdim=True) * y.norm(dim=-1, keepdim=True)).clamp_min(1e-14)
            rho = torch.where(valid, sy.clamp_min(1e-14).reciprocal(), 0)
            history.append((s, y, rho))
            if len(history) > LBFGS_MEMORY:
                history.pop(0)
            actions, cost, grad = next_actions, new_cost, new_grad
            completed += active
        if iteration in budgets:
            results[iteration] = batch.finish(actions, completed, line_trials)
    return results


def noise_like(x, rngs):
    return torch.stack([torch.randn(x.shape[1:], dtype=x.dtype, device=x.device, generator=r)
                        for r in rngs])


def grasp(batch, budgets, rngs):
    actions = batch.center().requires_grad_(True)
    with torch.no_grad():
        virtual = batch.rollout(actions)[:, :-1].clone()
    virtual.requires_grad_(True)
    results = {}
    for iteration in range(1, max(budgets) + 1):
        predicted = batch.lifted_predictions(actions, virtual)
        target = torch.cat((virtual, batch.goal[:, None]), dim=1)
        dynamics = (predicted - target).square().sum(-1).mean(1)
        dense = (predicted - batch.goal[:, None]).square().sum(-1).mean(1)
        ds, = torch.autograd.grad(dynamics.sum(), virtual, retain_graph=True)
        da, = torch.autograd.grad((dynamics + 0.05 * dense).sum(), actions)
        with torch.no_grad():
            actions.copy_(project(actions - GRASP_ACTION_LR * da))
            virtual.add_(-GRASP_STATE_LR * ds + GRASP_NOISE * noise_like(virtual, rngs))
        if iteration % GRASP_SYNC_PERIOD == 0:
            for _ in range(GRASP_SYNC_STEPS):
                grad, = torch.autograd.grad(batch.cost(actions, grad=True).sum(), actions)
                with torch.no_grad():
                    actions.copy_(project(actions - 0.01 * grad))
        if iteration in budgets:
            results[iteration] = batch.finish(actions, iteration)
    return results


@torch.no_grad()
def cem(batch, rngs):
    center = batch.center()
    # The released solver starts with unit variance in standardized actions.
    stdev = batch.scale.repeat(HORIZON * BLOCK).expand_as(center).clone()
    for _ in range(CEM_STEPS):
        noise = noise_like(center[:, None].expand(-1, CEM_POP, -1), rngs)
        population = project(center[:, None] + stdev[:, None] * noise)
        population[:, 0] = center
        values = batch.cost(population)
        elites = population.gather(1, values.topk(CEM_ELITE, largest=False).indices[:, :, None].expand(-1, -1, DIM))
        center = elites.mean(dim=1)
        stdev = elites.std(dim=1, unbiased=True).clamp_min(1e-6)
    return {None: batch.finish(center, CEM_STEPS)}


def solve(batch, method, budgets, rngs):
    if method == "adam":
        return adam(batch, budgets)
    if method == "trust_region":
        return adam(batch, budgets, trust=True)
    if method == "lbfgs":
        return lbfgs(batch, budgets)
    if method == "grasp":
        return grasp(batch, budgets, rngs)
    if method == "cem":
        return cem(batch, rngs)
    raise ValueError(f"Unknown planner {method}")
