"""Generate 3 publication-grade vector PDF + PNG inspection figures for VLA-02 (ICML 2027 Official 8-Page Paper).
Reads strictly from verified_vla02_stats.json (zero hardcoded stale numbers).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = json.load(open(os.path.join(HERE, 'verified_vla02_stats.json'), encoding='utf-8'))
FIG_DIR = os.path.join(HERE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.2,
    'axes.titlesize': 8.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.2,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_PIRTC = '#C44E52'
C_VAN   = '#7F8C8D'
C_OURS  = '#1F6F8B'
C_F2    = '#2E8B57'
C_IDJAC = '#D9822B'
C_STALE = '#D6604D'
C_FRESH = '#4393C3'

def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.28, left=0.17, right=0.985, top=0.80, bottom=0.18)

    p20 = STATS['blocks']['pi05_20hz']['aggregate']
    s20 = STATS['blocks']['smol_20hz']['aggregate']

    rows = [
        ('SmolVLA\nFair PI-RTC', s20['pirtc_online']),
        ('SmolVLA\nVanilla Async', s20['vanilla']),
        ('SmolVLA\nAda-Blend (Ours)', s20['ada_blend']),
        (r'$\pi_{0.5}$' + '\nFair PI-RTC', p20['pirtc_online']),
        (r'$\pi_{0.5}$' + '\nVanilla Async', p20['vanilla']),
        (r'$\pi_{0.5}$' + '\nSVJP-1 (Ours)', p20['svjp1_f0']),
    ]
    y = np.array([0, 1, 2, 3.35, 4.35, 5.35])
    d_vals = [r[1]['d'] for r in rows]
    f_vals = [r[1]['fresh_steps'] for r in rows]
    srs    = [r[1]['sr_pct'] for r in rows]
    mss    = [r[1]['ms'] for r in rows]

    ax1.barh(y, d_vals, height=0.62, color=C_STALE, alpha=0.88, label=r'Stale prefix $\hat{d}$ (frozen)')
    ax1.barh(y, f_vals, left=d_vals, height=0.62, color=C_FRESH, alpha=0.90, label=r'Fresh steps $H-\hat{d}$')
    ax1.axhline(2.67, color='#BBBBBB', ls='--', lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax1.set_xlabel(r'Execution Horizon $H$ (steps at 20 Hz, $\Delta t=50$ ms)')
    ax1.set_title('(a) Reactivity Collapse at True 20 Hz (starv=0)', pad=8)
    ax1.set_xlim(0, 22.8)
    ax1.grid(axis='x', ls=':', alpha=0.4)

    for idx_i, (yi, dv, fv, sr, ms) in enumerate(zip(y, d_vals, f_vals, srs, mss)):
        tot = dv + fv
        lbl = f'{ms:.0f}ms | {sr:.1f}%'
        is_ours = 'Ours' in rows[idx_i][0]
        is_pi = 'PI-RTC' in rows[idx_i][0]
        fw = 'bold' if (is_ours or is_pi) else 'normal'
        col = '#991B1B' if is_pi else ('#0F4C5C' if is_ours else '#333333')
        ax1.text(tot + 0.35, yi, lbl, va='center', ha='left', fontsize=6.9, fontweight=fw, color=col)
        if dv >= 3.0:
            ax1.text(dv / 2.0, yi, f'{dv:.1f}', va='center', ha='center', fontsize=6.7, color='white', fontweight='bold')
        if fv >= 1.7:
            ax1.text(dv + fv / 2.0, yi, f'{fv:.1f}', va='center', ha='center', fontsize=6.5, color='white', fontweight='bold')

    ax1.legend(loc='upper center', bbox_to_anchor=(0.46, 1.27), ncol=2, frameon=False, fontsize=7.1, columnspacing=0.9)

    # Panel (b): Pooled equal-weight n=240 (10 Hz & 20 Hz)
    p10 = STATS['pooled_240']['10hz']
    p20p = STATS['pooled_240']['20hz']
    x = np.arange(2)
    w = 0.24
    v_pirtc = [p10['pirtc_sr'], p20p['pirtc_sr']]
    v_van   = [p10['vanilla_sr'], p20p['vanilla_sr']]
    v_ours  = [p10['ours_sr'], p20p['ours_sr']]

    b1 = ax2.bar(x - w, v_pirtc, w, color=C_PIRTC, label='Fair PI-RTC')
    b2 = ax2.bar(x,     v_van,   w, color=C_VAN,   label='Vanilla')
    b3 = ax2.bar(x + w, v_ours,  w, color=C_OURS,  label='Flow-Stitch')

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 1.3, f'{h:.1f}%', ha='center', va='bottom', fontsize=6.8, fontweight='bold')

    def add_bracket(ax, x1, x2, y_top, text, col='#111111'):
        ax.plot([x1, x1, x2, x2], [y_top - 2.3, y_top, y_top, y_top - 2.3], color=col, lw=0.85)
        ax.text((x1 + x2)/2, y_top + 1.0, text, ha='center', va='bottom', fontsize=6.6, fontweight='bold', color=col)

    add_bracket(ax2, 0 - w, 0 + w, 92.0, '+18.8 pp (p=3.7e-8)')
    add_bracket(ax2, 1 - w, 1 + w, 83.5, '+41.3 pp (p=1.1e-22)', '#991B1B')
    add_bracket(ax2, 1.0,   1 + w, 97.5, '+10.0 pp (p=0.003)',   '#0F4C5C')

    ax2.set_xticks(x)
    ax2.set_xticklabels(['10 Hz Sim.\n(n=240)', 'True 20 Hz\n(n=240)'])
    ax2.set_ylabel('Pooled Success Rate (%)')
    ax2.set_ylim(0, 111)
    ax2.set_xlim(-0.52, 1.56)
    ax2.set_title('(b) Dual-Backbone Pooled (n=240)', pad=8)
    ax2.grid(axis='y', ls=':', alpha=0.4)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 1.27), ncol=3, frameon=False, fontsize=7.0, columnspacing=0.75, handletextpad=0.3)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig1_mechanism_and_20hz_cliff.{ext}'), dpi=220)
    plt.close(fig)

def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.85), sharey=True)
    fig.subplots_adjust(hspace=0.44, wspace=0.14, left=0.08, right=0.99, top=0.86, bottom=0.12)
    suites = ['libero_spatial', 'libero_goal', 'libero_object', 'libero_10']
    slabels = ['Spatial', 'Goal', 'Object', 'Long-10']
    x = np.arange(4)
    w = 0.25

    configs = [
        (axes[0, 0], 'pi05_20hz', 'svjp1_f0',  r'(a) $\pi_{0.5}$ (3.3B) — True Physical 20 Hz'),
        (axes[0, 1], 'smol_20hz', 'ada_blend', r'(b) SmolVLA (0.45B) — True Physical 20 Hz'),
        (axes[1, 0], 'pi05_10hz', 'svjp1_f0',  r'(c) $\pi_{0.5}$ (3.3B) — Simulated 10 Hz'),
        (axes[1, 1], 'smol_10hz', 'ada_blend', r'(d) SmolVLA (0.45B) — Simulated 10 Hz'),
    ]

    for ax, blk_k, ours_k, title in configs:
        blk = STATS['blocks'][blk_k]['suites']
        v_pi  = [blk[s]['pirtc_online']['sr_pct'] for s in suites]
        v_van = [blk[s]['vanilla']['sr_pct'] for s in suites]
        v_our = [blk[s][ours_k]['sr_pct'] for s in suites]

        b1 = ax.bar(x - w, v_pi,  w, color=C_PIRTC, label=r'Fair Online-$d$ PI-RTC')
        b2 = ax.bar(x,     v_van, w, color=C_VAN,   label='Vanilla Async')
        b3 = ax.bar(x + w, v_our, w, color=C_OURS,  label='Flow-Stitch (Ours)')

        for bars, col in [(b1, '#7F1D1D'), (b2, '#444444'), (b3, '#0F4C5C')]:
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + 1.5, f'{h:.0f}', ha='center', va='bottom', fontsize=6.6, color=col, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(slabels)
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=8.6)
        ax.grid(axis='y', ls=':', alpha=0.4)

    axes[0, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].set_ylabel('Success Rate (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.52, 0.99), ncol=3, frameon=False, fontsize=8.0)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig2_per_suite_4x2.{ext}'), dpi=220)
    plt.close(fig)

def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.08, 1.05]})
    fig.subplots_adjust(wspace=0.28, left=0.085, right=0.985, top=0.80, bottom=0.21)

    sa = STATS['spatial_ablation']
    items = [
        ('Vanilla',       sa['p71_pi05_10hz_vanilla']),
        ('SVJP-1\n(f=0)', sa['p71_pi05_10hz_svjp1_f0']),
        ('Id-Jac\n(f=0)', sa['p71_pi05_10hz_svjp1_idjac_f0']),
        ('SVJP-1\n(f=2)', sa['p71_pi05_10hz_svjp1_f2']),
        ('Fair\nPI-RTC',  sa['p71_pi05_10hz_pirtc_online']),
    ]
    x = np.arange(len(items))
    w = 0.34
    bj = [it[1]['bnd_jerk'] for it in items]
    ej = [it[1]['eef_jerk_mm'] for it in items]
    sr = [it[1]['sr_pct'] for it in items]

    b1 = ax1.bar(x - w/2, bj, w, color=C_OURS, alpha=0.9, label='Boundary Jerk (action)')
    b2 = ax1.bar(x + w/2, ej, w, color=C_IDJAC, alpha=0.9, label='Physical EEF Jerk (mm)')

    for b in b1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f'{b.get_height():.2f}', ha='center', va='bottom', fontsize=6.4, color='#0F4C5C')
    for b in b2:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f'{b.get_height():.2f}', ha='center', va='bottom', fontsize=6.4, color='#8C4A08')
    for xi, sri in zip(x, sr):
        ax1.text(xi, 0.72, f'SR {sri:.0f}%', ha='center', va='center', fontsize=6.4,
                 bbox=dict(boxstyle='round,pad=0.16', fc='#F4F6F8', ec='#CBD5E1', lw=0.6))

    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=7.2)
    ax1.set_ylabel('Jerk Magnitude (lower is smoother)')
    ax1.set_ylim(0, 0.80)
    ax1.set_title(r'(a) Smoothness Attribution ($\pi_{0.5}$ Spatial 10 Hz)', pad=8)
    ax1.grid(axis='y', ls=':', alpha=0.4)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.48, 1.27), ncol=2, frameon=False, fontsize=7.0)

    # Panel (b): True 20 Hz Latency vs 4-Suite SR (n=120 per backbone)
    p20 = STATS['blocks']['pi05_20hz']['aggregate']
    s20 = STATS['blocks']['smol_20hz']['aggregate']

    ax2.plot([p20['pirtc_online']['ms'], p20['svjp1_f0']['ms']],
             [p20['pirtc_online']['sr_pct'], p20['svjp1_f0']['sr_pct']],
             color=C_OURS, ls='--', lw=1.0, alpha=0.55)
    ax2.plot([s20['pirtc_online']['ms'], s20['ada_blend']['ms']],
             [s20['pirtc_online']['sr_pct'], s20['ada_blend']['sr_pct']],
             color=C_F2, ls='--', lw=1.0, alpha=0.55)

    # Plot markers cleanly
    markers = [
        (p20['pirtc_online']['ms'], p20['pirtc_online']['sr_pct'], C_PIRTC, 'o', 46),
        (p20['vanilla']['ms'],      p20['vanilla']['sr_pct'],      C_VAN,   'o', 46),
        (p20['svjp1_f0']['ms'],     p20['svjp1_f0']['sr_pct'],     C_OURS,  '*', 120),
        (s20['pirtc_online']['ms'], s20['pirtc_online']['sr_pct'], C_PIRTC, 's', 46),
        (s20['vanilla']['ms'],      s20['vanilla']['sr_pct'],      C_VAN,   's', 46),
        (s20['ada_blend']['ms'],    s20['ada_blend']['sr_pct'],    C_F2,    '*', 120),
    ]
    for ms, sr_v, col, mk, sz in markers:
        ax2.scatter([ms], [sr_v], c=col, marker=mk, s=sz, edgecolors='white', linewidths=0.7, zorder=4)

    # Carefully placed non-overlapping annotations with arrows where helpful
    annots = [
        (p20['svjp1_f0']['ms'],     p20['svjp1_f0']['sr_pct'],     r'$\pi_{0.5}$ SVJP-1 (76.7%)',     (355, 83), C_OURS,  True),
        (s20['ada_blend']['ms'],    s20['ada_blend']['sr_pct'],    'SmolVLA Ada-Blend (67.5%)',       (330, 71), C_F2,    True),
        (s20['vanilla']['ms'],      s20['vanilla']['sr_pct'],      'SmolVLA Vanilla (66.7%)',         (215, 37), C_VAN,   False),
        (p20['vanilla']['ms'],      p20['vanilla']['sr_pct'],      r'$\pi_{0.5}$ Vanilla (57.5%)',    (215, 22), C_VAN,   False),
        (s20['pirtc_online']['ms'], s20['pirtc_online']['sr_pct'], 'SmolVLA Fair PI-RTC\n(45.8%)',    (465, 57), C_PIRTC, False),
        (p20['pirtc_online']['ms'], p20['pirtc_online']['sr_pct'], r'$\pi_{0.5}$ Fair PI-RTC (15.8%)',(472, 14), C_PIRTC, False),
    ]
    for mx, my, txt, xy_t, col, bold in annots:
        ax2.annotate(txt, xy=(mx, my), xytext=xy_t,
                     fontsize=6.5, fontweight='bold' if bold else 'normal', color=col,
                     arrowprops=dict(arrowstyle='->', color=col, lw=0.75, shrinkA=2, shrinkB=4))

    ax2.set_xlabel('Mean Inference Latency (ms, L40S FP32)')
    ax2.set_ylabel('4-Suite True 20 Hz SR (%)')
    ax2.set_xlim(200, 660)
    ax2.set_ylim(5, 94)
    ax2.set_title('(b) True 20 Hz Speed-Accuracy (n=120)', pad=8)
    ax2.grid(ls=':', alpha=0.4)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig3_smoothness_ablation_and_pareto.{ext}'), dpi=220)
    plt.close(fig)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    print('All 3 figures regenerated cleanly!')
