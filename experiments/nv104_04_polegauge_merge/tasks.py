"""Multi-Scale Cross-Timescale Merging Benchmark for NV104-04 (PoleGauge-Merge).

Provides two physically opposing timescale tasks sharing the EXACT same vocabulary,
sequence length (L=192), embedding space, and 8-class prediction head:
  - Task L (Long-Horizon Delayed Recall):
      Writes 8 key-value bindings in the first 16 tokens, followed by ~152 steps of
      distractor tokens, then queries all 8 keys at the end. Requires long-memory poles
      (a -> 0.995+) to preserve prefix bindings across 150+ steps without exponential decay.
  - Task S (High-Frequency Local Overwrite):
      Repeatedly overwrites the SAME 8 keys with fresh random values every ~16 tokens
      throughout the entire L=192 sequence (10+ full overwrites per key!), and places
      queries throughout the second half asking for the MOST RECENT value (written 2-12
      steps ago). Old historical values of the SAME key act as lethal interference:
      requires short-memory poles (a ~ 0.5-0.8) to rapidly flush stale writes.
  - Pretrain Mix (Shared Base Pretraining):
      General multi-scale sequence modeling (medium-horizon recall + moderate overwrite)
      used to train the shared base checkpoint theta_0 before independent task fine-tuning.

Strict G5 isolation:
  - Separate rng seeds for train / val (hyperparameter selection) / test (final reporting)
  - Disjoint probe_seeds=[0,1] vs holdout_seeds=[100,101,102,103,104] verified via SHA-256.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np

NUM_KEYS = 8
NUM_VALUES = 8  # output classes: 0..7

# Token vocabulary layout (all tokens in [0, VOCAB_SIZE))
TOK_PAD = 0
TOK_BOS = 1       # Unified BOS token when unified_bos=True (zero task-identity side-channel)
TOK_TASK_L = 1
TOK_TASK_S = 2
TOK_TASK_PRE = 3
TOK_QUERY = 4
TOK_KEY_BASE = 5                     # 5..12  (8 keys)
TOK_VAL_BASE = TOK_KEY_BASE + NUM_KEYS  # 13..20 (8 values)
TOK_NOISE_BASE = TOK_VAL_BASE + NUM_VALUES  # 21..52 (32 distractor tokens)
NUM_NOISE = 32
VOCAB_SIZE = TOK_NOISE_BASE + NUM_NOISE  # 53


def generate_task_long_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    unified_bos: bool = True,
    delay_override: int | None = None,
) -> Dict[str, np.ndarray]:
    """Long-horizon delayed key-value recall (L=192 -> 159 distractor tokens, recall lag 161..189 steps)."""
    assert seq_len >= 64, "seq_len must be >= 64 for Task L"
    if delay_override is not None:
        eff_len = 1 + 2 * NUM_KEYS + int(delay_override) + 2 * NUM_KEYS
    else:
        eff_len = seq_len
    tokens = np.empty((batch_size, eff_len), dtype=np.int64)
    targets = np.full((batch_size, eff_len), -100, dtype=np.int64)

    for b in range(batch_size):
        tokens[b, 0] = TOK_BOS if unified_bos else TOK_TASK_L
        # Permute all 8 keys and bind each to a random value in 0..7
        keys = rng.permutation(NUM_KEYS)
        vals = rng.integers(0, NUM_VALUES, size=NUM_KEYS)
        kv_map = {int(k): int(v) for k, v in zip(keys, vals)}

        pos = 1
        for k, v in zip(keys, vals):
            tokens[b, pos] = TOK_KEY_BASE + int(k)
            tokens[b, pos + 1] = TOK_VAL_BASE + int(v)
            pos += 2  # pos = 17 after 8 pairs

        # Query region at the tail: 8 queries x 2 tokens = 16 tokens
        q_start = eff_len - 2 * NUM_KEYS
        n_noise = q_start - pos
        tokens[b, pos:q_start] = rng.integers(TOK_NOISE_BASE, TOK_NOISE_BASE + NUM_NOISE, size=n_noise)

        q_keys = rng.permutation(NUM_KEYS)
        q_pos = q_start
        for qk in q_keys:
            tokens[b, q_pos] = TOK_QUERY
            tokens[b, q_pos + 1] = TOK_KEY_BASE + int(qk)
            targets[b, q_pos + 1] = kv_map[int(qk)]
            q_pos += 2

    return {"tokens": tokens, "targets": targets}


def generate_task_short_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    unified_bos: bool = True,
) -> Dict[str, np.ndarray]:
    """High-frequency local overwrite task: same keys repeatedly overwritten with fresh values.

    Note: A naive LastValue heuristic achieves ~41.67% (1/3 + 2/3 * 1/8) without key matching,
    and random guess is 12.5%. We explicitly measure LastValue & LocalWindow heuristics and
    counterfactual clean-history variants to diagnose whether models rely on short decay poles.
    """
    assert seq_len >= 64, "seq_len must be >= 64 for Task S"
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)

    for b in range(batch_size):
        tokens[b, 0] = TOK_BOS if unified_bos else TOK_TASK_S
        latest_val = np.full(NUM_KEYS, -1, dtype=np.int64)
        # Structure: repeated rounds of 4-6 key-value overwrites + short local query
        # In the first half: pure dense overwrites (builds strong historical interference!)
        # In the second half: overwrite 4 keys then immediately query 2 of those just-written keys
        pos = 1
        half_len = seq_len // 2

        while pos + 2 <= half_len:
            k = int(rng.integers(0, NUM_KEYS))
            v = int(rng.integers(0, NUM_VALUES))
            # Force fresh value != previous value when possible so stale memory gives WRONG answer
            if latest_val[k] != -1 and v == latest_val[k]:
                v = (v + int(rng.integers(1, NUM_VALUES))) % NUM_VALUES
            tokens[b, pos] = TOK_KEY_BASE + k
            tokens[b, pos + 1] = TOK_VAL_BASE + v
            latest_val[k] = v
            pos += 2

        # Second half: short bursts of 3 overwrites (6 tokens) followed by 1 query (2 tokens)
        # Every queried key was overwritten 1..3 writes ago (2..6 tokens ago) AND had ~5-8
        # conflicting older values earlier in the sequence!
        while pos + 8 <= seq_len:
            burst_keys = rng.choice(NUM_KEYS, size=3, replace=False)
            for k in burst_keys:
                k_int = int(k)
                v = int(rng.integers(0, NUM_VALUES))
                if latest_val[k_int] != -1 and v == latest_val[k_int]:
                    v = (v + int(rng.integers(1, NUM_VALUES))) % NUM_VALUES
                tokens[b, pos] = TOK_KEY_BASE + k_int
                tokens[b, pos + 1] = TOK_VAL_BASE + v
                latest_val[k_int] = v
                pos += 2
            qk = int(burst_keys[int(rng.integers(0, len(burst_keys)))])
            tokens[b, pos] = TOK_QUERY
            tokens[b, pos + 1] = TOK_KEY_BASE + qk
            targets[b, pos + 1] = int(latest_val[qk])
            pos += 2

        if pos < seq_len:
            tokens[b, pos:] = rng.integers(TOK_NOISE_BASE, TOK_NOISE_BASE + NUM_NOISE, size=seq_len - pos)

    return {"tokens": tokens, "targets": targets}


def generate_pretrain_mix_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    unified_bos: bool = True,
) -> Dict[str, np.ndarray]:
    """Generic medium-horizon pretraining distribution (32 noise tokens between 4-pair write & query)."""
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)

    for b in range(batch_size):
        tokens[b, 0] = TOK_BOS if unified_bos else TOK_TASK_PRE
        # Medium-length segments of ~48 tokens: write 4 pairs, ~28 noise tokens, query 4 keys
        pos = 1
        while pos + 48 <= seq_len:
            seg_keys = rng.choice(NUM_KEYS, size=4, replace=False)
            seg_vals = rng.integers(0, NUM_VALUES, size=4)
            kv = {int(k): int(v) for k, v in zip(seg_keys, seg_vals)}
            for k, v in zip(seg_keys, seg_vals):
                tokens[b, pos] = TOK_KEY_BASE + int(k)
                tokens[b, pos + 1] = TOK_VAL_BASE + int(v)
                pos += 2
            n_gap = 32
            tokens[b, pos : pos + n_gap] = rng.integers(TOK_NOISE_BASE, TOK_NOISE_BASE + NUM_NOISE, size=n_gap)
            pos += n_gap
            for qk in rng.permutation(seg_keys):
                tokens[b, pos] = TOK_QUERY
                tokens[b, pos + 1] = TOK_KEY_BASE + int(qk)
                targets[b, pos + 1] = kv[int(qk)]
                pos += 2
        if pos < seq_len:
            tokens[b, pos:] = rng.integers(TOK_NOISE_BASE, TOK_NOISE_BASE + NUM_NOISE, size=seq_len - pos)

    return {"tokens": tokens, "targets": targets}


def generate_task_short_clean_history_cf(
    short_batch: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Counterfactual Task S: keep second half (bursts + queries + answers) IDENTICAL,
    replace first-half dense stale overwrites with distractor noise tokens.
    """
    toks = short_batch["tokens"].copy()
    tgts = short_batch["targets"].copy()
    seq_len = toks.shape[1]
    half_len = seq_len // 2
    # In generate_task_short_batch, pos advances by 2 while pos + 2 <= half_len
    n_prefix_writes = ((half_len - 1) // 2) * 2
    end_pos = 1 + n_prefix_writes
    for b in range(toks.shape[0]):
        toks[b, 1:end_pos] = rng.integers(TOK_NOISE_BASE, TOK_NOISE_BASE + NUM_NOISE, size=end_pos - 1)
    return {"tokens": toks, "targets": tgts}


def eval_last_value_heuristic(data: Dict[str, np.ndarray]) -> float:
    """Shortcut diagnostic: ignore key identity and always predict the most recent value token."""
    toks, tgts = data["tokens"], data["targets"]
    correct, total = 0, 0
    for b in range(toks.shape[0]):
        last_v = 0
        for t in range(toks.shape[1]):
            tk = int(toks[b, t])
            if TOK_VAL_BASE <= tk < TOK_VAL_BASE + NUM_VALUES:
                last_v = tk - TOK_VAL_BASE
            if tgts[b, t] != -100:
                total += 1
                if last_v == int(tgts[b, t]):
                    correct += 1
    return float(correct / max(total, 1))


def eval_local_window_heuristic(data: Dict[str, np.ndarray], window_tokens: int = 8) -> float:
    """Shortcut diagnostic: exact key-value lookup restricted strictly to the last `window_tokens`."""
    toks, tgts = data["tokens"], data["targets"]
    correct, total = 0, 0
    for b in range(toks.shape[0]):
        for t in range(toks.shape[1]):
            if tgts[b, t] != -100:
                total += 1
                qk = int(toks[b, t]) - TOK_KEY_BASE
                pred = -1
                lo = max(1, t - window_tokens)
                for s in range(t - 2, lo - 1, -1):
                    if int(toks[b, s]) == TOK_KEY_BASE + qk and s + 1 < t:
                        tv = int(toks[b, s + 1])
                        if TOK_VAL_BASE <= tv < TOK_VAL_BASE + NUM_VALUES:
                            pred = tv - TOK_VAL_BASE
                            break
                if pred == int(tgts[b, t]):
                    correct += 1
                elif pred == -1:
                    # uniform expected random fallback = 1/NUM_VALUES
                    correct += 1.0 / float(NUM_VALUES)
    return float(correct / max(total, 1))


def build_eval_splits(
    seed: int,
    seq_len: int = 192,
    n_val: int = 128,
    n_test: int = 256,
    n_cal: int = 64,
    unified_bos: bool = True,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build strictly disjoint val / test / calibration splits + counterfactual diagnostics."""
    rng_val = np.random.default_rng(seed * 1000003 + 11111)
    rng_test = np.random.default_rng(seed * 1000003 + 22222)
    rng_cal = np.random.default_rng(seed * 1000003 + 33333)
    rng_cf = np.random.default_rng(seed * 1000003 + 44444)

    cal_l = generate_task_long_batch(n_cal // 2, seq_len, rng_cal, unified_bos=unified_bos)
    cal_s = generate_task_short_batch(n_cal - n_cal // 2, seq_len, rng_cal, unified_bos=unified_bos)
    cal_mix_tokens = np.concatenate([cal_l["tokens"], cal_s["tokens"]], axis=0)

    test_l = generate_task_long_batch(n_test, seq_len, rng_test, unified_bos=unified_bos)
    test_s = generate_task_short_batch(n_test, seq_len, rng_test, unified_bos=unified_bos)
    cf_short_clean = generate_task_short_clean_history_cf(test_s, rng_cf)

    # Delay-curve counterfactuals for Task L (delays 64, 112, 160 distractor tokens)
    cf_long_delays = {
        f"delay_{d}": generate_task_long_batch(min(128, n_test), seq_len, rng_cf, unified_bos=unified_bos, delay_override=d)
        for d in (64, 112, 160)
    }

    return {
        "val_long": generate_task_long_batch(n_val, seq_len, rng_val, unified_bos=unified_bos),
        "val_short": generate_task_short_batch(n_val, seq_len, rng_val, unified_bos=unified_bos),
        "test_long": test_l,
        "test_short": test_s,
        "cal_long": cal_l,
        "cal_short": cal_s,
        "cal_mix": {"tokens": cal_mix_tokens},
        "cf_short_clean_hist": cf_short_clean,
        "cf_long_delays": cf_long_delays,
    }


def _seq_hashes(tokens: np.ndarray) -> set[str]:
    return {hashlib.sha256(row.tobytes()).hexdigest()[:16] for row in tokens}


def assert_zero_sequence_overlap(
    splits_probe: Dict[int, Dict[str, Dict[str, np.ndarray]]],
    splits_holdout: Dict[int, Dict[str, Dict[str, np.ndarray]]],
) -> Dict[str, int]:
    """P0-7 hard guard: per-sequence token-hash disjointness across val/test/cal & probe vs holdout."""
    probe_all: set[str] = set()
    holdout_all: set[str] = set()
    keys = ("val_long", "val_short", "test_long", "test_short", "cal_long", "cal_short")

    for s, sp in splits_probe.items():
        per_split = {k: _seq_hashes(sp[k]["tokens"]) for k in keys}
        # Within-seed disjointness between val, test, cal
        for a, b in (("val_long", "test_long"), ("val_long", "cal_long"), ("test_long", "cal_long"),
                     ("val_short", "test_short"), ("val_short", "cal_short"), ("test_short", "cal_short")):
            inter = per_split[a] & per_split[b]
            if inter:
                raise AssertionError(f"Probe seed {s} sequence leak between {a} and {b}: {len(inter)} overlaps")
        for hs in per_split.values():
            probe_all |= hs

    for s, sp in splits_holdout.items():
        for k in keys:
            holdout_all |= _seq_hashes(sp[k]["tokens"])

    cross = probe_all & holdout_all
    if cross:
        raise AssertionError(f"G5 violation: {len(cross)} exact sequence overlaps between probe and holdout!")
    return {
        "probe_unique_seqs": len(probe_all),
        "holdout_unique_seqs": len(holdout_all),
        "probe_holdout_overlap": 0,
    }


def fingerprint_splits(splits: Dict[str, Dict[str, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for k in ("val_long", "val_short", "test_long", "test_short", "cal_long", "cal_short"):
        h.update(k.encode("utf-8"))
        h.update(splits[k]["tokens"].tobytes())
        if "targets" in splits[k]:
            h.update(splits[k]["targets"].tobytes())
    return h.hexdigest()[:24]


def get_real_t0_obs(splits: Dict[str, Dict[str, np.ndarray]], n_sample: int = 32) -> Dict[str, np.ndarray]:
    """P0-7 fix: extract REAL t=0 token observations from actual generated sequences (not dummy zeros).

    When unified_bos=True, every regime starts with TOK_BOS=1 so assert_zero_t0_leakage passes on real data.
    When unified_bos=False (explicit task tag control), TOK_TASK_L=1 != TOK_TASK_S=2 intentionally.
    """
    return {
        "test_long": splits["test_long"]["tokens"][:n_sample, 0].astype(np.float32),
        "test_short": splits["test_short"]["tokens"][:n_sample, 0].astype(np.float32),
        "val_long": splits["val_long"]["tokens"][:n_sample, 0].astype(np.float32),
        "val_short": splits["val_short"]["tokens"][:n_sample, 0].astype(np.float32),
        "cal_long": splits["cal_long"]["tokens"][:n_sample, 0].astype(np.float32),
        "cal_short": splits["cal_short"]["tokens"][:n_sample, 0].astype(np.float32),
    }
