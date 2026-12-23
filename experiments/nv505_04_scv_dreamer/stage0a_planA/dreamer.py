"""Compact shared categorical RSSM and four actor gradient estimators."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


def symlog(value):
    return value.sign() * value.abs().log1p()


def log_prob(mean, std, pre_tanh):
    normal = torch.distributions.Normal(mean, std, validate_args=False)
    log_jacobian = 2 * (0.6931471805599453 - pre_tanh - F.softplus(-2 * pre_tanh))
    return (normal.log_prob(pre_tanh) - log_jacobian).sum(-1)


def noise_like(value, rng):
    return torch.randn(value.shape, device=value.device, dtype=value.dtype, generator=rng)


def dense(in_dim, hidden, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


def categorical(logits, unimix):
    return logits.softmax(-1) * (1 - unimix) + unimix / logits.shape[-1]


def straight_through(probs, rng):
    # One uniform per group keeps the same forward draw for the score and path terms.
    uniform = torch.rand((*probs.shape[:-1], 1), device=probs.device, generator=rng)
    index = (uniform > probs.cumsum(-1)).sum(-1).clamp_max(probs.shape[-1] - 1)
    hard = F.one_hot(index, probs.shape[-1]).to(probs.dtype)
    return hard + (probs - probs.detach())


class TwoHot(nn.Module):
    def __init__(self, in_dim, hidden, n_bins):
        super().__init__()
        self.head = dense(in_dim, hidden, n_bins)
        self.register_buffer("bins", torch.linspace(-20, 20, n_bins))
        self.register_buffer("decoded_bins", self.bins.sign() * self.bins.abs().expm1())
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def loss(self, features, target):
        y = symlog(target).clamp(self.bins[0], self.bins[-1])
        right = torch.searchsorted(self.bins, y.contiguous()).clamp(1, len(self.bins) - 1)
        left = right - 1
        fraction = (y - self.bins[left]) / (self.bins[right] - self.bins[left])
        log_probs = self.head(features).log_softmax(-1)
        lo = log_probs.gather(-1, left.unsqueeze(-1)).squeeze(-1)
        hi = log_probs.gather(-1, right.unsqueeze(-1)).squeeze(-1)
        return -torch.lerp(lo, hi, fraction)

    def forward(self, features):
        probs = self.head(features).softmax(-1)
        midpoint = len(self.bins) // 2
        paired = probs[..., midpoint + 1:] - probs[..., :midpoint].flip(-1)
        return (paired * self.decoded_bins[midpoint + 1:]).sum(-1)


class World(nn.Module):
    def __init__(self, cfg, obs_dim, action_dim):
        super().__init__()
        self.groups, self.classes = cfg["categoricals"], cfg["classes"]
        self.unimix = cfg["unimix"]
        self.deter = cfg["deter_dim"]
        self.stoch = self.groups * self.classes
        self.action_dim = action_dim
        self.feat_dim = self.deter + self.stoch
        hidden = cfg["hidden_dim"]
        self.encode = dense(obs_dim, hidden, hidden)
        self.recur_in = nn.Linear(self.stoch + action_dim, hidden)
        self.recur = nn.GRUCell(hidden, self.deter)
        self.prior = dense(self.deter, hidden, self.stoch)
        self.posterior = dense(self.deter + hidden, hidden, self.stoch)
        self.decode = dense(self.feat_dim, hidden, obs_dim)
        self.reward = TwoHot(self.feat_dim, hidden, cfg["buckets"])
        self.cont = dense(self.feat_dim, hidden, 1)

    def initial(self, count):
        zeros = self.recur_in.weight.new_zeros
        return zeros(count, self.deter), zeros(count, self.stoch)

    @staticmethod
    def features(state):
        return torch.cat(state, dim=-1)

    def transition(self, state, action):
        h, z = state
        return self.recur(F.silu(self.recur_in(torch.cat((z, action), -1))), h)

    def probabilities(self, logits):
        return categorical(logits.unflatten(-1, (self.groups, self.classes)), self.unimix)

    def observe_encoded(self, state, action, encoded, reset, rng):
        mask = (~reset).unsqueeze(-1)
        h_next = self.transition((state[0] * mask, state[1] * mask), action * mask)
        h = h_next * mask
        probs = self.probabilities(self.posterior(torch.cat((h, encoded), -1)))
        z = (F.one_hot(probs.argmax(-1), self.classes).to(probs.dtype)
             if rng is None else straight_through(probs, rng))
        return (h, z.flatten(-2)), probs

    def imagine(self, state, action, rng, expectation=False):
        h = self.transition(state, action)
        probs = self.probabilities(self.prior(h))
        z = probs if expectation else straight_through(probs, rng)
        return h, z.flatten(-2)

    def loss(self, data, rng, burn_in):
        obs, action, reward, cont, reset = data
        features, posteriors, hs = [], [], []
        state = self.initial(obs.shape[1])
        for encoded, prev_action, first in zip(self.encode(symlog(obs)), action, reset):
            state, posterior = self.observe_encoded(state, prev_action, encoded, first, rng)
            features.append(self.features(state))
            posteriors.append(posterior)
            hs.append(state[0])
        feature = torch.stack(features)[burn_in:]
        posterior = torch.stack(posteriors)[burn_in:]
        prior = self.probabilities(self.prior(torch.stack(hs)[burn_in:]))
        post_log, prior_log = posterior.log(), prior.log()
        dynamics_kl = (posterior.detach() * (post_log.detach() - prior_log)).sum((-1, -2))
        representation_kl = (posterior * (post_log - prior_log.detach())).sum((-1, -2))
        valid = (~reset[burn_in:]).float()
        reward_loss = (self.reward.loss(feature, reward[burn_in:]) * valid).sum() / valid.sum().clamp_min(1)
        reconstruction = (self.decode(feature) - symlog(obs[burn_in:])).square().sum(-1).mean()
        continuation = F.binary_cross_entropy_with_logits(self.cont(feature).squeeze(-1), cont[burn_in:])
        kl = 0.5 * dynamics_kl.clamp_min(1).mean() + 0.1 * representation_kl.clamp_min(1).mean()
        return reconstruction + reward_loss + continuation + kl, feature.detach()


class Actor(nn.Module):
    def __init__(self, in_dim, action_dim, cfg):
        super().__init__()
        self.net = dense(in_dim, cfg["hidden_dim"], 2 * action_dim)
        self.min_std, self.max_std = cfg["actor_logstd_range"]

    def forward(self, feat):
        mean, raw = self.net(feat).chunk(2, -1)
        log_std = torch.lerp(torch.full_like(raw, self.min_std),
                             torch.full_like(raw, self.max_std), raw.sigmoid())
        return mean, log_std.exp()


def lambda_returns(reward, discount, value, trace):
    future = value[-1]
    sequence = []
    for r, d, v in zip(reward.unbind(0)[::-1], discount.unbind(0)[::-1],
                       value[1:].unbind(0)[::-1]):
        future = r + d * torch.lerp(v, future, trace)
        sequence.append(future)
    return torch.stack(sequence[::-1])


@contextmanager
def frozen(module):
    params = list(module.parameters())
    try:
        for param in params:
            param.requires_grad_(False)
        yield
    finally:
        for param in params:
            param.requires_grad_(True)


class Learner:
    def __init__(self, cfg, spec, device):
        self.cfg, self.device = cfg, device
        self.world = World(cfg, spec["obs_dim"], spec["action_dim"]).to(device)
        dim = self.world.feat_dim
        self.actor = Actor(dim, spec["action_dim"], cfg).to(device)
        self.critic = TwoHot(dim, cfg["hidden_dim"], cfg["buckets"]).to(device)
        self.target = TwoHot(dim, cfg["hidden_dim"], cfg["buckets"]).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.scale = torch.ones((), device=device)
        self.optimizer = {
            name: torch.optim.Adam(module.parameters(), lr=cfg["lr"][name], eps=1e-8)
            for name, module in (("world", self.world), ("actor", self.actor), ("critic", self.critic))
        }

    @torch.no_grad()
    def act(self, obs, state, prev_action, first, rng):
        obs_tensor = torch.as_tensor(obs, device=self.device, dtype=torch.float32).reshape(1, -1)
        reset = torch.tensor([first], device=self.device)
        state, _ = self.world.observe_encoded(
            state, prev_action, self.world.encode(symlog(obs_tensor)), reset, rng,
        )
        mean, std = self.actor(self.world.features(state))
        action = (mean if rng is None else mean + std * noise_like(mean, rng)).tanh()
        return action, state

    def imagine(self, starts, arm, rng, update_scale):
        cfg, world = self.cfg, self.world
        state = starts.split((world.deter, world.stoch), -1)
        path = arm in ("full_backprop", "fixed_hybrid")
        features, pretanh, means, stds = [starts], [], [], []
        for _ in range(cfg["imag_horizon"]):
            mean, std = self.actor(features[-1].detach())
            u = mean + std * noise_like(mean, rng)
            with torch.set_grad_enabled(path):
                state = world.imagine(state, u.tanh(), rng)
                features.append(world.features(state))
            means.append(mean)
            stds.append(std)
            pretanh.append(u)
        feat = torch.stack(features)
        mean, std, u = map(torch.stack, (means, stds, pretanh))
        reward = world.reward(feat[1:])
        discount = cfg["discount"] * world.cont(feat[1:]).squeeze(-1).sigmoid()
        value = self.target(feat)
        ret = lambda_returns(reward, discount, value, cfg["lambda"])
        with torch.no_grad():
            weight = torch.cat((torch.ones_like(discount[:1]), discount[:-1]), 0).cumprod(0)
            if update_scale:
                q = torch.quantile(ret.detach().flatten(), torch.tensor([0.05, 0.95], device=self.device))
                self.scale.lerp_((q[1] - q[0]).clamp_min(1), cfg["return_scale_ema_rate"])
            norm = self.scale.clamp_min(1)
        if arm == "one_step_svg":
            svg_state = tuple(x.flatten(0, 1) for x in feat[:-1].detach().split((world.deter, world.stoch), -1))
            next_feat = world.features(world.imagine(svg_state, u.tanh().flatten(0, 1), None, expectation=True))
            one_step = world.reward(next_feat) + cfg["discount"] * world.cont(next_feat).squeeze(-1).sigmoid() * self.target(next_feat)
            objective = one_step.reshape_as(ret) / norm
        elif arm == "full_backprop":
            objective = ret / norm
        else:
            advantage = (ret - value[:-1]).detach() / norm
            objective = log_prob(mean, std, u.detach()) * advantage
            if arm == "fixed_hybrid":
                objective = 0.5 * (objective + ret / norm)
        entropy = -log_prob(mean, std, u)
        loss = -(weight * (objective + cfg["actor_entropy"] * entropy)).mean()
        return loss, feat[:-1].detach(), ret.detach(), weight

    def step(self, name, module, loss):
        optimizer = self.optimizer[name]
        optimizer.zero_grad(set_to_none=True)
        if not bool(loss.detach().isfinite()):
            raise FloatingPointError(f"{name}: nonfinite objective")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(module.parameters(), self.cfg["grad_clip"], error_if_nonfinite=False)
        if not bool(norm.isfinite()):
            raise FloatingPointError(f"{name}: nonfinite gradient norm")
        optimizer.step()
        params = torch._foreach_norm(list(module.parameters()))
        if not bool(torch.stack(params).isfinite().all()):
            raise FloatingPointError(f"{name}: nonfinite parameter norm")
        return float(norm)

    def train(self, data, arm, rng):
        world_loss, feat = self.world.loss(data, rng, self.cfg["burn_in"])
        self.step("world", self.world, world_loss)
        starts = feat[data[3][self.cfg["burn_in"]:] > 0]
        if starts.numel() == 0:
            raise ValueError("Replay batch contains no live imagination starts")
        with frozen(self.world):
            actor_loss, feature, ret, weight = self.imagine(starts, arm, rng, update_scale=True)
            grad_norm = self.step("actor", self.actor, actor_loss)
        critic_loss = (self.critic.loss(feature, ret) * weight).mean()
        self.step("critic", self.critic, critic_loss)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()),
                                 self.cfg["target_critic_ema_rate"])
        return grad_norm
