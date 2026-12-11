"""Single-source-of-truth statistical verifier for VLA-02 (ICML 2027 Official 8-Page Manuscript).
Loads ONLY verified L40S FP32 JSONs from:
  - ideas/idea02_adartc/results_p71_audit/   (Spatial 10Hz+20Hz, 4-row smoothness ablation, idjac, 5-call probes)
  - ideas/idea02_adartc/results_4suites_fair/ (P75 Pi0.5 + P76 SmolVLA remaining 3 suites 10Hz+20Hz)
Computes exact paired McNemar p-values, Holm-Bonferroni adjusted p-values, and 40/80-task Cluster-Bootstrap 95% CIs.
"""
import json, os, math, glob
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P71_DIR = os.path.join(BASE, 'results_p71_audit')
P75_DIR = os.path.join(BASE, 'results_4suites_fair')
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'verified_vla02_stats.json')

SUITES = ['libero_spatial', 'libero_goal', 'libero_object', 'libero_10']

def mcnemar_exact(a, b):
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return w, l, min(1.0, p)

def holm_bonferroni(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj

def cluster_boot_ci(a, b, cluster_ids, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    clusters = {}
    for x, y, c in zip(a, b, cluster_ids):
        clusters.setdefault(c, []).append(int(x) - int(y))
    keys = sorted(clusters.keys())
    diffs = np.array([np.mean(clusters[k]) for k in keys])
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = diffs[idx].mean(axis=1) * 100.0
    return round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)

def load_json(backbone, suite, freq, method):
    if backbone == 'pi05':
        if suite == 'libero_spatial':
            p = os.path.join(P71_DIR, f'p71_pi05_{freq}_{method}.json')
        else:
            p = os.path.join(P75_DIR, f'p75_pi05_{suite}_{freq}_{method}.json')
    else:
        if suite == 'libero_spatial':
            p = os.path.join(P71_DIR, f'p71_smol_{freq}_{method}.json')
        else:
            p = os.path.join(P75_DIR, f'p76_smol_{suite}_{freq}_{method}.json')
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding='utf-8'))

def summarize_backbone(backbone, freq, methods):
    suites_out = {}
    agg = {m: {'succ': [], 'cids': [], 'ms': [], 'd': [], 'H': [], 'bj': [], 'bjump': [], 'ej': [], 'vram': [], 'starv': 0} for m in methods}
    complete = True
    for s in SUITES:
        suites_out[s] = {}
        for m in methods:
            d = load_json(backbone, s, freq, m)
            if d is None:
                complete = False
                suites_out[s][m] = None
                continue
            eps = sorted(d['episodes'], key=lambda e: (e['task_id'], e['ep_idx']))
            assert len(eps) == 30, f'Expected 30 eps in {backbone} {s} {freq} {m}, got {len(eps)}'
            agg[m]['succ'].extend([bool(e['success']) for e in eps])
            agg[m]['cids'].extend([(backbone, s, e['task_id']) for e in eps])
            agg[m]['ms'].append(d['mean_infer_ms'])
            agg[m]['d'].append(d['mean_real_delay'])
            agg[m]['H'].append(d['mean_horizon'])
            agg[m]['bj'].append(d['boundary_jerk6_mean'])
            agg[m]['bjump'].append(d.get('boundary_jump6_mean', 0.0))
            agg[m]['ej'].append(d['eef_jerk_mm'])
            agg[m]['vram'].append(d.get('peak_vram_mb', 0.0))
            agg[m]['starv'] += int(d.get('total_starvation_steps', 0))
            suites_out[s][m] = {
                'sr_pct': round(d['success_rate'] * 100.0, 2),
                'succ': d['success_count'],
                'n': d['total_episodes'],
                'ms': round(d['mean_infer_ms'], 1),
                'd': round(d['mean_real_delay'], 2),
                'H': round(d['mean_horizon'], 2),
                'bnd_jerk': round(d['boundary_jerk6_mean'], 3),
                'bnd_jump': round(d.get('boundary_jump6_mean', 0.0), 3),
                'eef_jerk_mm': round(d['eef_jerk_mm'], 3),
                'starv': int(d.get('total_starvation_steps', 0)),
                'vram_mb': round(d.get('peak_vram_mb', 0.0), 1),
            }
    agg_out = {}
    for m in methods:
        n = len(agg[m]['succ'])
        if n == 0:
            agg_out[m] = None
            continue
        sc = sum(agg[m]['succ'])
        agg_out[m] = {
            'sr_pct': round(sc / n * 100.0, 2),
            'succ': sc,
            'n': n,
            'ms': round(float(np.mean(agg[m]['ms'])), 1),
            'd': round(float(np.mean(agg[m]['d'])), 2),
            'H': round(float(np.mean(agg[m]['H'])), 2),
            'fresh_steps': round(float(np.mean(agg[m]['H']) - np.mean(agg[m]['d'])), 2),
            'bnd_jerk': round(float(np.mean(agg[m]['bj'])), 3),
            'bnd_jump': round(float(np.mean(agg[m]['bjump'])), 3),
            'eef_jerk_mm': round(float(np.mean(agg[m]['ej'])), 3),
            'peak_vram_mb': round(float(np.max(agg[m]['vram'])), 1),
            'total_starv': agg[m]['starv'],
            '_raw_succ': agg[m]['succ'],
            '_raw_cids': agg[m]['cids'],
        }
    return {'complete': complete, 'suites': suites_out, 'aggregate': agg_out}

def pair_stats(a_dict, b_dict):
    a, b, cids = a_dict['_raw_succ'], b_dict['_raw_succ'], a_dict['_raw_cids']
    w, l, p = mcnemar_exact(a, b)
    lo, hi = cluster_boot_ci(a, b, cids)
    diff = round((sum(a) - sum(b)) / len(a) * 100.0, 2)
    return {'diff_pp': diff, 'W': w, 'L': l, 'mcnemar_p': p, 'ci95_pp': [lo, hi], 'n': len(a), 'n_clusters': len(set(cids))}

def main():
    out = {'probes': {}, 'spatial_ablation': {}, 'blocks': {}, 'comparisons': {}, 'pooled_240': {}}
    for bb in ['pi05', 'smolvla']:
        fp = os.path.join(P71_DIR, f'p71_5call_probe_{bb}.json')
        d = json.load(open(fp, encoding='utf-8'))
        out['probes'][bb] = {'M_mean': round(d['M_mean'], 4), 'M_std': round(d['M_std'], 4), 'gpu': d.get('gpu_name'), 'env_meta': d.get('env_meta')}

    # Spatial detailed ablation (static vs online PI-RTC, vanilla, svjp1_f0, idjac_f0, svjp1_f2, ada_blend)
    for p in sorted(glob.glob(os.path.join(P71_DIR, 'p71_*.json'))):
        bn = os.path.basename(p).replace('.json', '')
        if 'probe' in bn:
            continue
        d = json.load(open(p, encoding='utf-8'))
        out['spatial_ablation'][bn] = {
            'sr_pct': round(d['success_rate'] * 100.0, 2),
            'succ': d['success_count'], 'n': d['total_episodes'],
            'ms': round(d['mean_infer_ms'], 1), 'd': round(d['mean_real_delay'], 2),
            'H': round(d['mean_horizon'], 2), 'starv': int(d.get('total_starvation_steps', 0)),
            'bnd_jerk': round(d['boundary_jerk6_mean'], 3),
            'bnd_jump': round(d.get('boundary_jump6_mean', 0.0), 3),
            'eef_jerk_mm': round(d['eef_jerk_mm'], 3),
            'vram_mb': round(d.get('peak_vram_mb', 0.0), 1),
        }

    # 4/4 suite blocks
    out['blocks']['pi05_10hz'] = summarize_backbone('pi05', '10hz', ['vanilla', 'pirtc_online', 'svjp1_f0', 'svjp1_f2'])
    out['blocks']['pi05_20hz'] = summarize_backbone('pi05', '20hz', ['vanilla', 'pirtc_online', 'svjp1_f0'])
    out['blocks']['smol_10hz'] = summarize_backbone('smol', '10hz', ['vanilla', 'pirtc_online', 'ada_blend', 'svjp1_f0', 'svjp1_f2'])
    out['blocks']['smol_20hz'] = summarize_backbone('smol', '20hz', ['vanilla', 'pirtc_online', 'ada_blend'])

    # Pairwise stats per backbone & pooled n=240 (routed: pi05=svjp1_f0, smol=ada_blend)
    primary_pvals = []
    primary_keys = []
    for key, ours_m in [('pi05_10hz', 'svjp1_f0'), ('pi05_20hz', 'svjp1_f0'), ('smol_10hz', 'ada_blend'), ('smol_20hz', 'ada_blend')]:
        blk = out['blocks'][key]
        if blk['complete']:
            out['comparisons'][key] = {}
            for base_m in ['pirtc_online', 'vanilla']:
                st = pair_stats(blk['aggregate'][ours_m], blk['aggregate'][base_m])
                out['comparisons'][key][f'{ours_m}_vs_{base_m}'] = st
                primary_pvals.append(st['mcnemar_p'])
                primary_keys.append((key, f'{ours_m}_vs_{base_m}'))
            if key == 'pi05_10hz':
                out['comparisons'][key]['svjp1_f2_vs_pirtc_online'] = pair_stats(blk['aggregate']['svjp1_f2'], blk['aggregate']['pirtc_online'])
                out['comparisons'][key]['svjp1_f2_vs_vanilla'] = pair_stats(blk['aggregate']['svjp1_f2'], blk['aggregate']['vanilla'])

    if primary_pvals:
        holm = holm_bonferroni(primary_pvals)
        for (k1, k2), hp in zip(primary_keys, holm):
            out['comparisons'][k1][k2]['holm_p'] = hp

    # Pooled equal-weight n=240 (120 pi05 + 120 smolvla) when both complete
    for freq in ['10hz', '20hz']:
        bp = out['blocks'][f'pi05_{freq}']
        bs = out['blocks'][f'smol_{freq}']
        if bp['complete'] and bs['complete']:
            p_ours = bp['aggregate']['svjp1_f0']
            s_ours = bs['aggregate']['ada_blend']
            p_pi = bp['aggregate']['pirtc_online']
            s_pi = bs['aggregate']['pirtc_online']
            p_van = bp['aggregate']['vanilla']
            s_van = bs['aggregate']['vanilla']
            ours_all = {'_raw_succ': p_ours['_raw_succ'] + s_ours['_raw_succ'], '_raw_cids': p_ours['_raw_cids'] + s_ours['_raw_cids']}
            pi_all = {'_raw_succ': p_pi['_raw_succ'] + s_pi['_raw_succ'], '_raw_cids': p_pi['_raw_cids'] + s_pi['_raw_cids']}
            van_all = {'_raw_succ': p_van['_raw_succ'] + s_van['_raw_succ'], '_raw_cids': p_van['_raw_cids'] + s_van['_raw_cids']}
            out['pooled_240'][freq] = {
                'ours_sr': round(sum(ours_all['_raw_succ']) / 240 * 100.0, 2),
                'ours_succ': sum(ours_all['_raw_succ']),
                'pirtc_sr': round(sum(pi_all['_raw_succ']) / 240 * 100.0, 2),
                'pirtc_succ': sum(pi_all['_raw_succ']),
                'vanilla_sr': round(sum(van_all['_raw_succ']) / 240 * 100.0, 2),
                'vanilla_succ': sum(van_all['_raw_succ']),
                'ours_vs_pirtc': pair_stats(ours_all, pi_all),
                'ours_vs_vanilla': pair_stats(ours_all, van_all),
            }

    # Strip internal raw arrays before saving
    for blk in out['blocks'].values():
        for m, v in blk['aggregate'].items():
            if v is not None:
                v.pop('_raw_succ', None)
                v.pop('_raw_cids', None)

    json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), indent=2)
    print('Saved:', OUT_JSON)
    for k, blk in out['blocks'].items():
        print(f"  Block {k:10s}: complete={blk['complete']}")
        if blk['complete']:
            for m, v in blk['aggregate'].items():
                print(f"    {m:13s}: SR={v['sr_pct']:5.2f}% ({v['succ']}/{v['n']}) ms={v['ms']} d={v['d']} H={v['H']} fresh={v['fresh_steps']} BndJ={v['bnd_jerk']} EEFJ={v['eef_jerk_mm']}mm starv={v['total_starv']}")
            for ck, cv in out['comparisons'].get(k, {}).items():
                print(f"    STAT {ck}: {cv['diff_pp']:+.2f}pp ({cv['W']}W/{cv['L']}L) p={cv['mcnemar_p']:.3e} holm={cv.get('holm_p','NA')} CI={cv['ci95_pp']}")

if __name__ == '__main__':
    main()
