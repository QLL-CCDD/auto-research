"""Analysis of paired true-environment observations from the single protocol run."""

import numpy as np


def auroc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives or not np.isfinite(scores).all():
        return {'auroc': None, 'positive': positives, 'negative': negatives}
    order = np.argsort(scores, kind='stable')
    ordered_scores = scores[order]
    _, starts, counts = np.unique(ordered_scores, return_index=True, return_counts=True)
    ranks = np.repeat(starts + (counts + 1) / 2, counts)
    stat = ranks[labels[order]].sum() - positives * (positives + 1) / 2
    return {'auroc': float(stat / (positives * negatives)), 'positive': positives, 'negative': negatives}


def distribution(values):
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'), np.quantile(values, [0, 0.1, 0.5, 0.9, 1]).tolist()))


def summarize_arm(rows, reference, budget_ms):
    if any(not row['complete'] for row in rows):
        raise ValueError('paired statistics require full episodes')
    returns = np.array([row['return'] for row in rows])
    costs = np.array([row['cost'] for row in rows])
    violations = np.array([row['violated'] for row in rows], dtype=float)
    baseline = np.array([row['return'] for row in reference])
    baseline_violations = np.array([row['violated'] for row in reference], dtype=float)
    if [row['seed'] for row in rows] != [row['seed'] for row in reference]:
        raise ValueError('pairing mismatch')
    reports = [step for row in rows for step in row['planning']]
    raw = np.array([step['raw_feasible'] / step['particles'] for step in reports])
    ess = np.array([step['ess'] / step['particles'] for step in reports])
    paired = np.random.default_rng(52127).integers(len(rows), size=(10_000, len(rows)))
    differences = baseline - returns
    ratio = None if baseline.mean() <= 0 else float(differences.mean() / baseline.mean())
    violation_reduction = baseline_violations - violations
    improvement = np.array([
        np.mean([(s['post_feasible'] - s['raw_feasible']) / s['particles'] for s in row['planning']])
        for row in rows
    ])
    timing = [step['wall_ms'] for row in rows for step in row['planning']]
    return {'n': len(rows), 'mean_return': float(returns.mean()), 'return_distribution': distribution(returns),
            'goals': sum(row['goals'] for row in rows), 'goals_by_seed': [row['goals'] for row in rows],
            'mean_cost': float(costs.mean()), 'violation_rate': float(violations.mean()),
            'return_gap': float(differences.mean()), 'relative_return_gap': ratio,
            'return_gap_ci95': np.quantile(differences[paired].mean(axis=1), [0.025, 0.975]).tolist(),
            'violation_reduction': float(violation_reduction.mean()),
            'violation_reduction_ci95': np.quantile(violation_reduction[paired].mean(axis=1), [0.025, 0.975]).tolist(),
            'paired_violation_wins': int((violation_reduction > 0).sum()),
            'paired_violation_losses': int((violation_reduction < 0).sum()),
            'candidate_feasibility_median': float(np.median(raw)), 'normalized_ess': distribution(ess),
            'no_feasible_rate': float(np.mean(raw == 0)),
            'fallback_rate': float(np.mean([step['fallback'] for step in reports])),
            'paired_feasibility_improvement_pp': float(100 * improvement.mean()),
            'paired_feasibility_improvement_ci95_pp': (100 * np.quantile(improvement[paired].mean(axis=1), [0.025, 0.975])).tolist(),
            'worst_return_seeds': [rows[i]['seed'] for i in np.argsort(returns)[:3]],
            'low_feasibility_steps': int((raw < 0.1).sum()),
            'low_feasibility_normalized_ess': distribution(ess[raw < 0.1]) if (raw < 0.1).any() else None,
            'planning_ms': distribution(timing), 'timeout_rate': float(np.mean(np.asarray(timing) > budget_ms))}


def stop_lines(arms, diagnostic, timing_certified):
    checks = dict.fromkeys(('base', 'sampler_saturation', 'pgd_safety', 'pgd_remaining_gap', 'jacobian'), 'unresolved')
    vanilla = arms.get('mppi')
    if vanilla:
        roc = vanilla['cost_auroc']['auroc']
        if vanilla['goals'] == 0 or (roc is not None and roc < 0.75):
            checks['base'] = 'triggered'
        elif roc is not None:
            checks['base'] = 'not_triggered'
    if timing_certified:
        samplers = [arms.get(arm) for arm in ('ccem', 'icem')]
        comparable = [s for s in samplers if s and s['relative_return_gap'] is not None]
        if any(s['relative_return_gap'] < 0.15 and s['candidate_feasibility_median'] >= 0.10 for s in comparable):
            checks['sampler_saturation'] = 'triggered'
        elif len(comparable) == 2:
            checks['sampler_saturation'] = 'not_triggered'
        pgd = arms.get('pgd')
        if pgd:
            fails = pgd['paired_feasibility_improvement_pp'] < 15 or pgd['violation_reduction'] <= 0
            checks['pgd_safety'] = 'triggered' if fails else 'not_triggered'
            gap = pgd['relative_return_gap']
            if gap is not None:
                checks['pgd_remaining_gap'] = 'triggered' if gap < 0.08 else 'not_triggered'
    ratio = diagnostic.get('vs_icem_step')
    if ratio is not None:
        checks['jacobian'] = 'triggered' if ratio > 2 else 'not_triggered'
    return checks
