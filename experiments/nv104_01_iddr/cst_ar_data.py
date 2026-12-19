"""CST-AR: Concurrent State-Tracking (S3 non-Abelian group) + Dynamic-Overwrite MQAR benchmark.

Zero t=0 leakage, strictly deterministic per-seed generation, matched inputs for all non-oracle arms.
Supports:
  - Concurrent tasks at L_train=64 and 2x/4x/8x extrapolation (L=128, 256, 512) under rho in {0.0, 0.5, 0.7}.
  - Pure state-tracking guardrail and pure dynamic-overwrite MQAR guardrail.
  - Three query types per sequence: Q_STATE (group state), Q_KV (latest value), Q_COND ((val + state) mod 6).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# S3 group elements as permutations of (0, 1, 2):
# 0: (0,1,2) id
# 1: (1,0,2) swap(0,1)
# 2: (0,2,1) swap(1,2)
# 3: (2,1,0) swap(0,2)
# 4: (1,2,0) 3-cycle
# 5: (2,0,1) 3-cycle inv
S3_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
)


def _build_s3_mul_table() -> np.ndarray:
    perm_to_idx = {p: i for i, p in enumerate(S3_PERMS)}
    table = np.zeros((6, 6), dtype=np.int64)
    for i, p in enumerate(S3_PERMS):
        for j, q in enumerate(S3_PERMS):
            # compose: apply p then q -> (q[p[0]], q[p[1]], q[p[2]])
            comp = (q[p[0]], q[p[1]], q[p[2]])
            table[i, j] = perm_to_idx[comp]
    return table


S3_MUL = _build_s3_mul_table()

# Token vocabulary layout (total = 48 tokens):
# 0: PAD / BOS (shared neutral start token across all regimes -> zero t=0 leakage)
# 1..6: OP_0..OP_5 (S3 group operations; OP_0 = identity)
# 7..18: KEY_0..KEY_11 (12 persistent tracked keys)
# 19..24: VAL_0..VAL_5 (6 values)
# 25..36: DKEY_0..DKEY_11 (12 distractor keys for interference writes)
# 37..42: NOISE_0..NOISE_5 (neutral filler distractors)
# 43: Q_STATE (predict current S3 state in 0..5)
# 44: Q_KV    (followed by KEY_i, predict latest VAL of KEY_i in 0..5)
# 45: Q_COND  (followed by KEY_i, predict (latest_VAL(KEY_i) + S3_state) mod 6)
# 46: SEP
# 47: RESERVED
VOCAB_SIZE = 48
NUM_CLASSES = 6

TOK_BOS = 0
TOK_OP_BASE = 1          # 6 ops: 1..6
TOK_KEY_BASE = 7         # 12 tracked keys: 7..18
NUM_TRACKED_KEYS = 12
TOK_VAL_BASE = 19        # 6 values: 19..24
TOK_DKEY_BASE = 25       # 12 distractor keys: 25..36
NUM_DKEYS = 12
TOK_NOISE_BASE = 37      # 6 filler tokens: 37..42
TOK_Q_STATE = 43
TOK_Q_KV = 44
TOK_Q_COND = 45
TOK_SEP = 46

# Stream IDs (ONLY exposed to privileged oracle_routed; NEVER fed to fair comparison arms):
# 0 = neutral / query / filler, 1 = state_op stream, 2 = kv_memory stream
STREAM_NEUTRAL = 0
STREAM_STATE = 1
STREAM_KV = 2


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    seq_len: int
    rho: float
    mode: str = "concurrent"  # "concurrent" | "pure_state" | "pure_mqar"


def generate_cst_ar_batch(
    batch_size: int,
    seq_len: int,
    rho: float,
    rng: np.random.Generator,
    mode: str = "concurrent",
    n_tracked_active: int = 4,
    mid_queries: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate a deterministic batch of CST-AR sequences.

    Guaranteed t=0 invariance: tokens[:, 0] == TOK_BOS for EVERY regime/mode.
    Final 6 positions hold 3 structured queries:
      [pos -6]: Q_STATE          -> target at -6 is current S3 state
      [pos -5]: SEP
      [pos -4]: Q_KV, [pos -3]: KEY_q1   -> target at -3 is mem[q1]
      [pos -2]: Q_COND, [pos -1]: KEY_q2 -> target at -1 is (mem[q2] + state) % 6
    (In pure_state mode, only Q_STATE targets are active; in pure_mqar mode, only Q_KV targets are active.)
    """
    assert seq_len >= 24, f"seq_len too short: {seq_len}"
    tokens = np.full((batch_size, seq_len), TOK_BOS, dtype=np.int64)
    stream_ids = np.full((batch_size, seq_len), STREAM_NEUTRAL, dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)
    qtype = np.zeros((batch_size, seq_len), dtype=np.int64)  # 1=state, 2=kv, 3=cond

    query_tail = 6
    body_end = seq_len - query_tail

    for b in range(batch_size):
        state = 0  # S3 identity
        mem = np.zeros(NUM_TRACKED_KEYS, dtype=np.int64)
        active_keys = rng.choice(NUM_TRACKED_KEYS, size=n_tracked_active, replace=False)

        # Position 0 is ALWAYS TOK_BOS (strict t=0 invariance across all regimes)
        pos = 1

        # Initialize active keys early (except in pure_state mode) so every queried key is defined
        if mode != "pure_state":
            for k in active_keys:
                if pos + 1 >= body_end:
                    break
                v = int(rng.integers(0, NUM_CLASSES))
                tokens[b, pos] = TOK_KEY_BASE + int(k)
                tokens[b, pos + 1] = TOK_VAL_BASE + v
                stream_ids[b, pos] = STREAM_KV
                stream_ids[b, pos + 1] = STREAM_KV
                mem[k] = v
                pos += 2

        # Fill body up to body_end with interleaved group ops, key overwrites, and distractors
        # Optional mid-sequence supervision during training to accelerate convergence without changing eval
        mid_query_done = False
        mid_trigger = body_end // 2

        while pos < body_end:
            rem = body_end - pos
            if mid_queries and (not mid_query_done) and pos >= mid_trigger and rem >= 8:
                mid_query_done = True
                if mode != "pure_mqar":
                    tokens[b, pos] = TOK_Q_STATE
                    targets[b, pos] = state
                    qtype[b, pos] = 1
                    pos += 1
                if mode != "pure_state" and pos + 2 <= body_end:
                    qk = int(rng.choice(active_keys))
                    tokens[b, pos] = TOK_Q_KV
                    tokens[b, pos + 1] = TOK_KEY_BASE + qk
                    targets[b, pos + 1] = mem[qk]
                    qtype[b, pos + 1] = 2
                    pos += 2
                if mode == "concurrent" and pos + 2 <= body_end:
                    qk2 = int(rng.choice(active_keys))
                    tokens[b, pos] = TOK_Q_COND
                    tokens[b, pos + 1] = TOK_KEY_BASE + qk2
                    targets[b, pos + 1] = (int(mem[qk2]) + state) % NUM_CLASSES
                    qtype[b, pos + 1] = 3
                    pos += 2
                continue

            u = float(rng.random())
            if mode == "pure_state":
                if u < rho:
                    tokens[b, pos] = TOK_NOISE_BASE + int(rng.integers(0, 6))
                    stream_ids[b, pos] = STREAM_NEUTRAL
                    pos += 1
                else:
                    op = int(rng.integers(1, 6))  # non-trivial S3 op
                    tokens[b, pos] = TOK_OP_BASE + op
                    stream_ids[b, pos] = STREAM_STATE
                    state = int(S3_MUL[state, op])
                    pos += 1
            elif mode == "pure_mqar":
                if u < rho and rem >= 2:
                    dk = int(rng.integers(0, NUM_DKEYS))
                    dv = int(rng.integers(0, NUM_CLASSES))
                    tokens[b, pos] = TOK_DKEY_BASE + dk
                    tokens[b, pos + 1] = TOK_VAL_BASE + dv
                    stream_ids[b, pos] = STREAM_NEUTRAL
                    stream_ids[b, pos + 1] = STREAM_NEUTRAL
                    pos += 2
                elif rem >= 2:
                    k = int(rng.choice(active_keys))
                    v = int(rng.integers(0, NUM_CLASSES))
                    tokens[b, pos] = TOK_KEY_BASE + k
                    tokens[b, pos + 1] = TOK_VAL_BASE + v
                    stream_ids[b, pos] = STREAM_KV
                    stream_ids[b, pos + 1] = STREAM_KV
                    mem[k] = v
                    pos += 2
                else:
                    tokens[b, pos] = TOK_NOISE_BASE + int(rng.integers(0, 6))
                    pos += 1
            else:
                # Concurrent mode: rho fraction is distractor writes/fillers; (1-rho) split between S3 ops and KV overwrites
                if u < rho:
                    if rem >= 2 and rng.random() < 0.65:
                        dk = int(rng.integers(0, NUM_DKEYS))
                        dv = int(rng.integers(0, NUM_CLASSES))
                        tokens[b, pos] = TOK_DKEY_BASE + dk
                        tokens[b, pos + 1] = TOK_VAL_BASE + dv
                        stream_ids[b, pos] = STREAM_NEUTRAL
                        stream_ids[b, pos + 1] = STREAM_NEUTRAL
                        pos += 2
                    else:
                        tokens[b, pos] = TOK_NOISE_BASE + int(rng.integers(0, 6))
                        stream_ids[b, pos] = STREAM_NEUTRAL
                        pos += 1
                else:
                    # Signal event: 65% S3 group op (1 token), 35% tracked KV overwrite (2 tokens)
                    if rem >= 2 and rng.random() < 0.35:
                        k = int(rng.choice(active_keys))
                        v = int(rng.integers(0, NUM_CLASSES))
                        tokens[b, pos] = TOK_KEY_BASE + k
                        tokens[b, pos + 1] = TOK_VAL_BASE + v
                        stream_ids[b, pos] = STREAM_KV
                        stream_ids[b, pos + 1] = STREAM_KV
                        mem[k] = v
                        pos += 2
                    else:
                        op = int(rng.integers(1, 6))
                        tokens[b, pos] = TOK_OP_BASE + op
                        stream_ids[b, pos] = STREAM_STATE
                        state = int(S3_MUL[state, op])
                        pos += 1

        # Final 6 query positions (evaluated uniformly across all lengths)
        p = body_end
        q_k1 = int(rng.choice(active_keys))
        q_k2 = int(rng.choice(active_keys))

        tokens[b, p] = TOK_Q_STATE
        tokens[b, p + 1] = TOK_SEP
        tokens[b, p + 2] = TOK_Q_KV
        tokens[b, p + 3] = TOK_KEY_BASE + q_k1
        tokens[b, p + 4] = TOK_Q_COND
        tokens[b, p + 5] = TOK_KEY_BASE + q_k2

        if mode in ("concurrent", "pure_state"):
            targets[b, p] = state
            qtype[b, p] = 1
        if mode in ("concurrent", "pure_mqar"):
            targets[b, p + 3] = mem[q_k1]
            qtype[b, p + 3] = 2
        if mode == "concurrent":
            targets[b, p + 5] = (int(mem[q_k2]) + state) % NUM_CLASSES
            qtype[b, p + 5] = 3

    return {
        "tokens": tokens,
        "stream_ids": stream_ids,
        "targets": targets,
        "qtype": qtype,
    }


def build_eval_suite(eval_seed: int, n_samples: int = 256) -> Dict[str, Dict[str, np.ndarray]]:
    """Build fixed, deterministic evaluation suite spanning 1x/2x/4x/8x extrapolation and pure guardrails."""
    regimes: List[RegimeSpec] = [
        RegimeSpec("in_dist_L64_rho50", seq_len=64, rho=0.50, mode="concurrent"),
        RegimeSpec("extrap_L128_rho50", seq_len=128, rho=0.50, mode="concurrent"),
        RegimeSpec("extrap_L256_rho50", seq_len=256, rho=0.50, mode="concurrent"),
        RegimeSpec("extrap_L256_rho70", seq_len=256, rho=0.70, mode="concurrent"),
        RegimeSpec("extrap_L512_rho70", seq_len=512, rho=0.70, mode="concurrent"),
        RegimeSpec("guard_pure_state_L256", seq_len=256, rho=0.20, mode="pure_state"),
        RegimeSpec("guard_pure_mqar_L256", seq_len=256, rho=0.50, mode="pure_mqar"),
    ]
    suite: Dict[str, Dict[str, np.ndarray]] = {}
    for idx, spec in enumerate(regimes):
        rng = np.random.default_rng(eval_seed * 1009 + idx * 97 + 17)
        suite[spec.name] = generate_cst_ar_batch(
            batch_size=n_samples,
            seq_len=spec.seq_len,
            rho=spec.rho,
            rng=rng,
            mode=spec.mode,
            mid_queries=False,
        )
    return suite


def fingerprint_eval_suite(suite: Dict[str, Dict[str, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for name in sorted(suite.keys()):
        h.update(name.encode("utf-8"))
        h.update(suite[name]["tokens"].tobytes())
        h.update(suite[name]["targets"].tobytes())
    return h.hexdigest()[:24]


def get_t0_obs_by_regime(suite: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Return t=0 observation vector per regime for tier1_harness.assert_zero_t0_leakage."""
    return {
        name: batch["tokens"][:, 0].astype(np.float64)
        for name, batch in suite.items()
    }
