#!/usr/bin/env python3
"""Lightweight torch-free Box2D worker for BipedalWalker 10/90 multiprocessing VectorEnv."""
from __future__ import annotations

import os
import numpy as np


def bw_worker_loop(conn, n_slots: int) -> None:
    """Spawned worker process holding n_slots pairs of (BipedalWalker-v3, BipedalWalkerHardcore-v3).

    Imports ONLY numpy and gymnasium (zero torch/CUDA) -> ~35 MiB RSS per worker.
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import gymnasium as gym

    slots_norm = [gym.make("BipedalWalker-v3") for _ in range(n_slots)]
    slots_hard = [gym.make("BipedalWalkerHardcore-v3") for _ in range(n_slots)]
    active_hc = [False] * n_slots
    ep_ret = np.zeros(n_slots, dtype=np.float64)
    ep_len = np.zeros(n_slots, dtype=np.int64)

    obs_buf = np.empty((n_slots, 24), dtype=np.float32)
    rew_buf = np.empty((n_slots,), dtype=np.float32)
    done_buf = np.zeros((n_slots,), dtype=bool)
    fret_buf = np.zeros((n_slots,), dtype=np.float32)
    flen_buf = np.zeros((n_slots,), dtype=np.int64)

    while True:
        cmd, payload = conn.recv()
        if cmd == "reset_all":
            for i, (tseed, is_hc) in enumerate(payload):
                active_hc[i] = bool(is_hc)
                env = slots_hard[i] if is_hc else slots_norm[i]
                o, _ = env.reset(seed=int(tseed))
                obs_buf[i] = o
                ep_ret[i] = 0.0
                ep_len[i] = 0
            conn.send(obs_buf.copy())
        elif cmd == "step":
            for i in range(n_slots):
                env = slots_hard[i] if active_hc[i] else slots_norm[i]
                o, r, term, trunc, _ = env.step(payload[i])
                ep_ret[i] += float(r)
                ep_len[i] += 1
                d = bool(term or trunc)
                obs_buf[i] = o
                rew_buf[i] = float(r)
                done_buf[i] = d
                if d:
                    fret_buf[i] = float(ep_ret[i])
                    flen_buf[i] = int(ep_len[i])
            conn.send((obs_buf.copy(), rew_buf.copy(), done_buf.copy(), fret_buf.copy(), flen_buf.copy()))
        elif cmd == "reset_subset":
            out = []
            for slot_idx, tseed, is_hc in payload:
                active_hc[slot_idx] = bool(is_hc)
                env = slots_hard[slot_idx] if is_hc else slots_norm[slot_idx]
                o, _ = env.reset(seed=int(tseed))
                ep_ret[slot_idx] = 0.0
                ep_len[slot_idx] = 0
                out.append((slot_idx, np.asarray(o, dtype=np.float32)))
            conn.send(out)
        elif cmd == "close":
            for e in slots_norm + slots_hard:
                e.close()
            conn.close()
            break
