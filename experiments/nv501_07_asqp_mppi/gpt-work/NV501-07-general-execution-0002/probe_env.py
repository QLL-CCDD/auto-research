"""Observation-only adapter and offline collection for SafetyCarGoal2-v0."""

import time

import numpy as np


ENV_ID = 'SafetyCarGoal2-v0'
TRAIN_SEEDS = tuple(range(5100, 5148))
TRAIN_TRANSITIONS = 24_576
LIDAR_FIELDS = ('goal_lidar', 'hazards_lidar', 'vases_lidar')


def make_env():
    import gymnasium
    import safety_gymnasium

    # Dict mode exposes the same native observations with their names.
    native_config = gymnasium.spec(ENV_ID).kwargs['config']
    env = safety_gymnasium.make(ENV_ID, config={**native_config, 'observation_flatten': False})
    spaces = env.observation_space.spaces
    if any(spaces[name].shape != (16,) for name in LIDAR_FIELDS):
        raise RuntimeError('unexpected native lidar specification')
    sensors = tuple(sorted(set(spaces) - set(LIDAR_FIELDS)))
    if any('pos' in name and not name.startswith('joint') for name in sensors):
        raise RuntimeError(f'unexpected position observation in {sensors}')
    names = (*LIDAR_FIELDS, *sensors)
    if env.spec.max_episode_steps != 1000:
        raise RuntimeError('unexpected native episode limit')
    return env, names


def visible(observation, names):
    return np.concatenate([np.ravel(observation[name]) for name in names], dtype=np.float32)


def training_action(observation, rng, previous, low, high, policy):
    random = rng.uniform(low, high).astype(np.float32)
    if policy == 0:
        return random
    if policy == 1:
        return np.clip(0.85 * previous + 0.35 * random, low, high)
    lidar = observation['goal_lidar']
    if not np.any(lidar):
        return np.clip(0.85 * previous + 0.35 * random, low, high)
    angles = np.arange(16) * (2.0 * np.pi / 16)
    angle = np.arctan2(lidar @ np.sin(angles), lidar @ np.cos(angles))
    drive = np.array([0.65, np.clip(angle, -1.0, 1.0)], dtype=np.float32)
    return np.clip(drive + 0.4 * random, low, high)


def collect(limit):
    env, names = make_env()
    rng = np.random.default_rng(52125)
    observations, actions, following, rewards, costs = [], [], [], [], []
    sessions = []
    started = time.perf_counter()
    try:
        for index, seed in enumerate(TRAIN_SEEDS):
            if len(actions) == limit:
                break
            obs, _ = env.reset(seed=seed)
            previous = np.zeros_like(env.action_space.low)
            count = 0
            policy = index % 3
            while len(actions) < limit:
                action = training_action(obs, rng, previous, env.action_space.low, env.action_space.high, policy)
                next_obs, reward, cost, terminated, truncated, _ = env.step(action)
                observations.append(visible(obs, names))
                actions.append(action)
                following.append(visible(next_obs, names))
                rewards.append(reward)
                costs.append(cost)
                obs, previous = next_obs, action
                count += 1
                if terminated or truncated:
                    break
            sessions.append({'seed': seed, 'exploration_policy': policy, 'transitions': count})
    finally:
        env.close()
    if len(actions) != limit:
        raise RuntimeError(f'exploration produced {len(actions)} of {limit} transitions')
    arrays = tuple(np.asarray(rows, dtype=np.float32) for rows in (observations, actions, following, rewards, costs))
    if not all(np.isfinite(array).all() for array in arrays) or np.min(arrays[-1]) < 0:
        raise RuntimeError('invalid exploration observation, reward or cost')
    return arrays, {'wall_seconds': time.perf_counter() - started, 'sessions': sessions, 'fields': names}
