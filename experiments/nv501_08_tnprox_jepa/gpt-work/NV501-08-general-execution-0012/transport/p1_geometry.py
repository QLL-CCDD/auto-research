"""P1 exact support geometry and clustered analysis."""

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
import torch

from p1_planners import K_VALUES, METHODS

DENSITY_K = 15
PCA_K = 64
REF_ANCHORS = 256
STATIC_EPS = 1e-4
RANK_ENERGY = 0.90
SPECTRAL_GAP = 1.5
BOOTSTRAPS = 1000
DENSITY_LABELS = ("all", "low", "mid", "high")


@torch.no_grad()
def nearest(query, reference, n, exclude=None):
    distance, index = [], []
    for start in range(0, len(query), 96):
        stop = start + 96
        # FP32 direct Euclidean distances; no approximate index or TF32.
        d = torch.cdist(query[start:stop], reference, compute_mode="donot_use_mm_for_euclid_dist")
        if exclude is not None:
            d.scatter_(1, exclude[start:stop, None], float("inf"))
        values, indices = d.topk(n, dim=1, largest=False, sorted=True)
        distance.append(values)
        index.append(indices)
    return torch.cat(distance), torch.cat(index)


class Geometry:
    def __init__(self, reference, transition):
        if reference.shape != transition.shape or reference.shape[1] != 192:
            raise ValueError("Expected row-aligned start and nonzero-candidate transition latents")
        if len(reference) < 10000 or not torch.isfinite(reference).all() or not torch.isfinite(transition).all():
            raise ValueError("Invalid or insufficient offline reference latents")
        self.reference = reference
        self.transition = transition
        self.local_bases = {}

    @torch.no_grad()
    def density(self, goals):
        ref_ids = torch.arange(len(self.reference), device=self.reference.device)
        distance, _ = nearest(self.reference, self.reference, DENSITY_K, exclude=ref_ids)
        # Thresholds are estimated on leave-one-out reference states only.
        values = distance[:, -1].cpu().numpy()
        bounds = np.quantile(values, [1 / 3, 2 / 3])
        distances, _ = nearest(goals, self.reference, DENSITY_K)
        distances = distances[:, -1].cpu().numpy()
        strata = np.asarray(["high", "mid", "low"])[np.searchsorted(bounds, distances, side="right")]
        return bounds.tolist(), distances.tolist(), strata.tolist()

    @torch.no_grad()
    def _fit(self, ids, full):
        _, neighbors = nearest(self.reference[ids], self.reference, PCA_K, exclude=ids)
        for group in neighbors.split(16):
            z = self.reference[group]
            center = z.mean(dim=1)
            a = z - center[:, None]
            # Both padded rows and the SVD tolerance are explicit in the report.
            _, singular, vh = torch.linalg.svd(a, full_matrices=False)
            energy = singular.square()
            e = energy.cumsum(-1) / energy.sum(-1, keepdim=True).clamp_min(1e-20)
            ranks = (e < RANK_ENERGY).sum(-1).add(1).clamp(1, PCA_K - 1)
            tolerance = torch.finfo(z.dtype).eps * max(a.shape[-2:]) * singular[:, :1]
            num_ranks = (singular > tolerance).sum(-1)
            ranks = torch.minimum(ranks, num_ranks)
            if full:
                delta = self.transition[group]
                norm = delta.norm(dim=-1, keepdim=True)
                nonzero = norm > STATIC_EPS
                raw = torch.where(nonzero, delta, 0)
                unit = torch.where(nonzero, delta / norm.clamp_min(STATIC_EPS), 0)
                _, raw_s, raw_vh = torch.linalg.svd(raw, full_matrices=False)
                _, dir_s, dir_vh = torch.linalg.svd(unit, full_matrices=False)
            for index in range(len(group)):
                rank = int(ranks[index])
                if not full:
                    yield center[index], vh[index, :rank]
                    continue
                state_spectrum = singular[index]
                weights = state_spectrum.square()
                state_cum = weights.cumsum(0) / weights.sum().clamp_min(1e-20)
                dir_values = dir_s[index]
                dir_rank = int((dir_values > (dir_values[0] * 192 * torch.finfo(z.dtype).eps)).sum())
                raw_values = raw_s[index]
                raw_rank = int((raw_values > (raw_values[0] * 192 * torch.finfo(z.dtype).eps)).sum())
                energy_rank = min(dir_rank, 1 + int((dir_values.square().cumsum(0)
                                  < RANK_ENERGY * dir_values.square().sum()).sum()))
                raw_energy_rank = min(raw_rank, 1 + int((raw_values.square().cumsum(0)
                                      < RANK_ENERGY * raw_values.square().sum()).sum()))
                coverage = None
                raw_coverage = None
                if rank and energy_rank:
                    basis = vh[index, :rank]
                    coverage = ((basis @ dir_vh[index, :energy_rank].T).square().sum() / rank).item()
                if rank and raw_energy_rank:
                    basis = vh[index, :rank]
                    raw_coverage = ((basis @ raw_vh[index, :raw_energy_rank].T).square().sum() / rank).item()
                gap = None
                if rank:
                    gap = (state_spectrum[rank - 1] / state_spectrum[rank].clamp_min(1e-12)).item()
                yield {
                    "state_singular_values": state_spectrum.tolist(),
                    "state_cumulative_explained_variance": state_cum.tolist(),
                    "raw_transition_singular_values": raw_values.tolist(),
                    "unit_direction_singular_values": dir_values.tolist(),
                    "state_energy_rank": rank, "unit_direction_energy_rank": energy_rank,
                    "raw_transition_energy_rank": raw_energy_rank,
                    "raw_transition_numeric_rank": raw_rank,
                    "unit_direction_numeric_rank": dir_rank,
                    "state_numeric_rank": int(num_ranks[index]),
                    "nonzero_transition_count": int(nonzero[index].sum()),
                    "neighbor_count": len(group[index]), "neighbor_ids": group[index].tolist(),
                    "energy_rank_gap_ratio": gap, "gap_threshold": SPECTRAL_GAP,
                    "state_rank_minus_direction_rank": rank - energy_rank,
                    "state_direction_span_coverage": coverage,
                    "state_raw_transition_span_coverage": raw_coverage,
                }

    @torch.no_grad()
    def spectra(self):
        anchors = torch.linspace(0, len(self.reference) - 1, REF_ANCHORS,
                                 device=self.reference.device).long()
        return [dict(spec, reference_row=i)
                for i, spec in zip(anchors.cpu().tolist(), self._fit(anchors, full=True))]

    @torch.no_grad()
    def score(self, trajectories):
        raw = trajectories.flatten(0, 1)
        distance, ids = nearest(raw, self.reference, 1)
        anchor_ids = ids[:, 0]
        anchors = anchor_ids.unique().tolist()
        new = [i for i in anchors if i not in self.local_bases]
        if new:
            for i, fit in zip(new, self._fit(torch.tensor(new, device=raw.device), full=False)):
                self.local_bases[i] = fit
        loss = raw.new_empty(len(raw))
        for i in anchors:
            center, basis = self.local_bases[i]
            rows = anchor_ids == i
            centered = raw[rows] - center
            resid = centered - (centered @ basis.T) @ basis
            loss[rows] = resid.norm(dim=-1)
        shape = trajectories.shape[:2]
        return {
            "nearest_distance_by_step": distance.reshape(shape).cpu().tolist(),
            "normal_residual_by_step": loss.reshape(shape).cpu().tolist(),
            "reference_anchor_by_step": anchor_ids.reshape(shape).cpu().tolist(),
        }


def auc(labels, scores):
    npos = int(labels.sum())
    nneg = len(labels) - npos
    if not npos or not nneg:
        return None
    rank = rankdata(scores)
    return float((rank[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist() if len(x) else None


def groups_for(pairs):
    # Row seeds in the same source episode form one bootstrap cluster.
    source = defaultdict(list)
    for index, pair in enumerate(pairs):
        source[pair["episode"]].append(index)
    return list(source.values())


def bootstrap_groups(pairs):
    rng = np.random.default_rng(404_501_08)
    groups = groups_for(pairs)
    out = []
    for _ in range(BOOTSTRAPS):
        out.append(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
    return out


def pair_summary(delta, boot):
    return {"net": float(delta.mean()) if len(delta) else None,
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()), "ci95": interval(boot)}


def select_peak(s):
    return int(np.argmax(np.mean(s, axis=-1)))


def collapse_auc(peak, high, score, indices):
    p = peak[indices]
    h = high[indices]
    return auc(~h[p], score[indices][p])


def summarize_method(episodes, pairs, strata, bootstrap):
    by_config = {k: {r["seed"]: r for r in v} for k, v in episodes.items()}
    seeds = [p["seed"] for p in pairs]
    if any(set(v) != set(seeds) for v in by_config.values()):
        raise ValueError("Incomplete paired method records")
    keys = sorted(by_config, key=lambda k: -1 if k is None else k)
    success = np.asarray([[by_config[k][s]["success"] for s in seeds] for k in keys], dtype=bool)
    cost = np.asarray([[by_config[k][s]["replans"][0]["cost"] for s in seeds] for k in keys])
    kstar = select_peak(success)
    high = len(keys) - 1
    highest = [by_config[keys[high]][seed] for seed in seeds]
    boot_peaks = [select_peak(success[:, i]) for i in bootstrap]
    result = {
        "global_peak_k": keys[kstar], "cells": {}, "density": {},
        "mean_first_plan_predicted_terminal_cost": {str(k): float(x) for k, x in zip(keys, cost.mean(axis=1))},
    }
    for k in keys:
        rows = list(by_config[k].values())
        result["cells"][str(k)] = {
            "n": len(rows), "success": sum(r["success"] for r in rows),
            "terminal_cost_initial_plan_mean": float(cost[keys.index(k)].mean()),
            "model_transition_calls": sum(p["transition_evals"] for r in rows for p in r["replans"]),
            "prefix_wall_amortized_seconds": sum(p["prefix_wall_amortized_per_row"]
                                                  for r in rows for p in r["replans"]),
        }
    rate = success.mean(axis=1)
    if len(keys) > 1:
        result["inversion"] = {
            "low_to_peak": float(rate[kstar] - rate[0]),
            "peak_to_250_drop": float(rate[kstar] - rate[high]),
            "postpeak_drop_by_k": {str(keys[j]): float(rate[kstar] - rate[j])
                                  for j in range(kstar + 1, len(keys))},
            "ten_pp_inverted_u": bool(0 < kstar < high and rate[kstar] > rate[0]
                                      and rate[kstar] - rate[high] >= 0.10),
            "common_model_cost_decreases_peak_to_250": bool(cost[high].mean() < cost[kstar].mean()),
            "nondecreasing_cost_pairs": [[keys[j-1],keys[j]] for j in range(1,len(keys))
                                         if cost[j].mean()>=cost[j-1].mean()],
        }
    strata = np.asarray(strata)
    for layer in DENSITY_LABELS:
        mask = np.ones(len(seeds), dtype=bool) if layer == "all" else strata == layer
        rows = np.flatnonzero(mask)
        sliced_boot = [indices[mask[indices]] for indices in bootstrap]
        selected_fixed, reselected = [], []
        for selection, bpeak in zip(sliced_boot, boot_peaks):
            if len(selection):
                reselected.append((success[bpeak, selection].astype(float) - success[high, selection]).mean())
                selected_fixed.append((success[kstar, selection].astype(float) - success[high, selection]).mean())
        peak_minus_high = success[kstar, rows].astype(float) - success[high, rows]
        p, h = success[kstar, rows], success[high, rows]
        local = {
            "n_seeds": len(rows), "n_source_episodes": len({pairs[i]["episode"] for i in rows}),
            "success_by_k": {str(k): int(np.count_nonzero(success[j, rows])) for j, k in enumerate(keys)},
            "cost_by_k": {str(k): float(cost[j, rows].mean()) if len(rows) else None for j,k in enumerate(keys)},
            "sr_ci95_by_k": {str(k): interval([success[j, b].mean() for b in sliced_boot if len(b)])
                             for j,k in enumerate(keys)},
            "peak_to_high": pair_summary(peak_minus_high, reselected),
            "fixed_peak_to_high_ci95": interval(selected_fixed),
            "collapse_count": int((p & ~h).sum()), "retained_success_count": int((p & h).sum()),
            "both_fail_count": int((~p & ~h).sum()), "reverse_gain_count": int((~p & h).sum()),
            "collapse_seeds": [seeds[i] for i in rows if success[kstar, i] and not success[high, i]],
        }
        result["density"][layer] = local
        if len(keys) == 1:
            continue
        for score_key in ("normal_residual_by_step", "nearest_distance_by_step"):
            scores = np.asarray([np.mean([x for plan in r["replans"]
                                         for x in plan[score_key]]) for r in highest])
            boot, fixed_boot = [], []
            for sample, peak in zip(sliced_boot, boot_peaks):
                candidate = collapse_auc(success[peak], success[high], scores, sample)
                fixed = collapse_auc(success[kstar], success[high], scores, sample)
                if candidate is not None:
                    boot.append(candidate)
                if fixed is not None:
                    fixed_boot.append(fixed)
            local[score_key] = {
                "auc": collapse_auc(success[kstar], success[high], scores, rows),
                "ci95": interval(boot), "fixed_peak_ci95": interval(fixed_boot),
                "bootstrap_estimable_reselected": len(boot),
                "bootstrap_estimable_fixed": len(fixed_boot),
                "scores_by_seed": {str(seeds[i]):float(scores[i]) for i in rows},
            }
    return result


def summarize_protocol(records, pairs, strata):
    out = {}
    bootstrap = bootstrap_groups(pairs)
    best_by_method = {}
    for method in METHODS:
        family = {k: [r for r in records if r["method"] == method and r["k"] == k]
                  for k in ((None,) if method == "cem" else K_VALUES)}
        out[method] = summarize_method(family, pairs, strata, bootstrap)
        best_by_method[method] = out[method]["global_peak_k"]
    comparison = {}
    for method in METHODS:
        comparison[method] = {}
        k = best_by_method[method]
        baseline = best_by_method["adam"]
        ours = {r["seed"]: r["success"] for r in records if r["method"] == method and r["k"] == k}
        vanilla = {r["seed"]: r["success"] for r in records if r["method"] == "adam" and r["k"] == baseline}
        selections = {arm: np.asarray([[{r["seed"]: r["success"] for r in records
                                         if r["method"] == arm and r["k"] == k_choice}[p["seed"]]
                                        for p in pairs]
                                       for k_choice in ((None,) if arm == "cem" else K_VALUES)], dtype=bool)
                      for arm in ({method, "adam"})}
        delta = np.asarray([int(ours[p["seed"]]) - int(vanilla[p["seed"]]) for p in pairs])
        for layer in DENSITY_LABELS:
            mask = np.ones(len(pairs), dtype=bool) if layer == "all" else np.asarray(strata) == layer
            resampled, fixed = [], []
            for sample in bootstrap:
                idx = sample[mask[sample]]
                if len(idx):
                    ranks = {arm: select_peak(mat[:, sample]) for arm, mat in selections.items()}
                    d = selections[method][ranks[method], idx].astype(float) - selections["adam"][ranks["adam"], idx]
                    resampled.append(d.mean())
                    fixed.append(delta[idx].mean())
            comparison[method][layer] = dict(pair_summary(delta[mask], resampled), fixed_peak_ci95=interval(fixed))
    return {"methods": out, "peak_vs_vanilla_peak": comparison}
