"""Figure 2 — benchmark on the main graph (Graph 4): cold-start, time-based and random-split protocols, and the variant ensemble.
Needs in namespace: T (tidy_all_runs), EN (ensemble_G4_fullmetrics), ENS_STRATA (temporal_G4_ensemble_strata)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
import figlib as F
F.nstyle(); F.PAL['ResMGCN'] = '#e8e2d8'
MODELS = ['Ensemble', 'SRMA', 'SRGA', 'GATv2', 'GCN', 'Graph-free', 'HOGCN', 'SkipGNN', 'ResMGCN']
src = {'ResMGCN': 'ResMGCN (published decoder)'}
DISP = {m: 'GLaDiGAtor-' + m for m in ['Ensemble', 'SRMA', 'SRGA', 'GATv2', 'GCN']}   # our models, labelled as part of the framework


def vals(m, pr):
    if m == 'Ensemble':
        return EN[(EN.model == 'Ensemble') & (EN.split_mode == pr)].sort_values('seed').test_auroc.values
    return T[(T.graph == 'G4') & (T.split_mode == pr) & (T.model == src.get(m, m))].sort_values('seed').test_auroc.values


fig = plt.figure(figsize=(183 * F.MM, 132 * F.MM))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 0.95], hspace=0.8, wspace=0.34, left=0.075, right=0.99, top=0.945, bottom=0.09)
gs2 = gs[1, :].subgridspec(1, 2, width_ratios=[3.3, 1.2], wspace=0.32)
TOP = {'random': 0.96, 'gene': 0.77, 'disease': 0.90, 'both': 0.74, 'temporal': 0.72}
for k, pr in enumerate(['gene', 'disease', 'both', 'temporal', 'random']):
    ax = fig.add_subplot(gs[0, k]); data = [vals(m, pr) for m in MODELS]
    pos = np.arange(len(MODELS)); mu = np.array([d.mean() for d in data]); sd = np.array([d.std(ddof=1) for d in data])
    ax.axvspan(5.5, 8.6, color='#f0f0f0', zorder=0, lw=0)
    ax.bar(pos, mu - 0.5, bottom=0.5, width=0.72, color=[F.PAL[m] for m in MODELS], lw=0, zorder=2)
    ax.errorbar(pos, mu, yerr=sd, fmt='none', ecolor='#222', elinewidth=0.45, capsize=0.9, capthick=0.45, zorder=3)
    ax.axhline(0.5, color='#444', lw=0.5)
    ax.set_ylim(0.5, TOP[pr])
    for p_, m_, s_ in zip(pos, mu, sd):
        ax.text(p_, max(m_ + s_, 0.5) + 0.006, f"{m_:.3f}".lstrip('0'), rotation=90, ha='center', va='bottom', fontsize=4.3)
    ax.set_xticks(pos); ax.set_xticklabels([DISP.get(m, m) for m in MODELS], rotation=60, ha='right', rotation_mode='anchor', fontsize=5); ax.tick_params(axis='x', length=0)
    ax.set_title(F.PNAME[pr], loc='left', pad=6); F.letter(ax, 'abcde'[k], x=-0.3, y=1.06)
    if k == 0: ax.set_ylabel('Test AUROC')
nm = {'T_h1': 'Graph-free', 'T_h7.7': 'GCN', 'T_h7.7.1_GATv2': 'GATv2', 'T_h7.7.4_SRMA': 'SRMA', 'T_h7.7.14_SRGA': 'SRGA',
      'T_HOGCN-node2vec': 'HOGCN', 'T_SkipGNN-node2vec': 'SkipGNN'}
ts = pd.read_csv("temporal_G4_summary.csv"); ts = ts[ts.name.isin(nm)].assign(model=lambda d: d.name.map(nm)).set_index('model')
strata = [('seen_both_auroc', 'Both seen'), ('unseen_gene_seen_disease_auroc', 'Unseen genes'),
          ('seen_gene_unseen_disease_auroc', 'Unseen diseases'), ('unseen_gene_unseen_disease_auroc', 'Both unseen')]
NPOS = [24.9, 4.9, 3.2, 0.6]
ax = fig.add_subplot(gs2[0, 0]); mods = ['Ensemble', 'SRMA', 'SRGA', 'GATv2', 'GCN', 'Graph-free', 'HOGCN', 'SkipGNN']; w = 0.105
for i, m in enumerate(mods):
    if m == 'Ensemble':
        mu = [ENS_STRATA.loc['mean', c] for c, _ in strata]; sd = [ENS_STRATA.loc['std', c] for c, _ in strata]
    else:
        mu = [float(ts.loc[m, c].split('±')[0]) for c, _ in strata]; sd = [float(ts.loc[m, c].split('±')[1]) for c, _ in strata]
    x = np.arange(4) + (i - 3.5) * w
    ax.bar(x, np.array(mu) - 0.5, bottom=0.5, width=w * 0.92, color=F.PAL[m], lw=0, label=DISP.get(m, m), zorder=2)
    ax.errorbar(x, mu, yerr=sd, fmt='none', ecolor='#222', elinewidth=0.4, capsize=0.7, capthick=0.4, zorder=3)
    for xi, m_, s_ in zip(x, mu, sd):
        ax.text(xi, max(m_ + s_, 0.5) + 0.004, f"{m_:.3f}".lstrip('0'), rotation=90, ha='center', va='bottom', fontsize=4.1)
ax.axhline(0.5, color='#444', lw=0.5); ax.set_ylim(0.5, 0.735)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{s}\n({n}k positives)" for (_, s), n in zip(strata, NPOS)])
ax.tick_params(axis='x', length=0)
for tl in ax.get_xticklabels(): tl.set_linespacing(1.4)
ax.set_ylabel('Test AUROC\n(first reported 2017–2019)')
ax.set_title('Time-based split, stratified by whether the gene and the disease were seen in training (associations ≤2014)', loc='left', pad=6)
ax.legend(ncol=4, loc='upper right', fontsize=4.8, handlelength=1, columnspacing=0.8, bbox_to_anchor=(1, 1.0), frameon=False)
F.letter(ax, 'f', x=-0.1, y=1.06)
ax = fig.add_subplot(gs2[0, 1]); rows = []
for pr in ['gene', 'disease', 'both', 'temporal', 'random']:
    e = EN[(EN.model == 'Ensemble') & (EN.split_mode == pr)].sort_values('seed').test_auroc.values
    sv = {v: EN[(EN.model == v + ' (rerun)') & (EN.split_mode == pr)].sort_values('seed').test_auroc.values for v in ['GCN', 'GATv2', 'SRMA', 'SRGA']}
    best = max(sv, key=lambda v: sv[v].mean()); d = e - sv[best]
    rows.append((pr, best, d.mean(), d.std(ddof=1), int((d > 0).sum()), ttest_rel(e, sv[best]).pvalue))
x = np.arange(5)
ax.bar(x, [r[2] for r in rows], width=0.62, color=[F.PAL[r[1]] for r in rows], lw=0, zorder=2)
ax.errorbar(x, [r[2] for r in rows], yerr=[r[3] for r in rows], fmt='none', ecolor='#222', elinewidth=0.45, capsize=1, capthick=0.45, zorder=3)
for xi, r in zip(x, rows):
    ax.text(xi, r[2] + r[3] + 0.0008, f"+{r[2]:.3f}\n{r[4]}/4", ha='center', va='bottom', fontsize=4.4)
from matplotlib.patches import Patch
ax.legend([Patch(color=F.PAL[v]) for v in ['SRMA', 'GCN', 'GATv2']], ['vs GLaDiGAtor-SRMA', 'vs GLaDiGAtor-GCN', 'vs GLaDiGAtor-GATv2'], title='best single variant', title_fontsize=4.8,
          fontsize=4.8, loc='upper left', handlelength=1, frameon=False)
ax.axhline(0, color='#444', lw=0.5); ax.set_ylim(0, 0.03)
ax.set_xticks(x); ax.set_xticklabels(['Unseen\ngenes', 'Unseen\ndiseases', 'Both\nunseen', 'Time-\nbased', 'Random\nsplit'], fontsize=4.8); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Δ AUROC, GLaDiGAtor-Ensemble −\nbest single variant'); ax.set_title('Ensemble gain', loc='left', pad=6)
F.letter(ax, 'g', x=-0.42, y=1.06)
for _ax in fig.axes:   # light dashed background gridlines at the y ticks
    _ax.set_axisbelow(True); _ax.grid(axis='y', ls=(0, (3, 2)), lw=0.4, color='#8c8c8c', alpha=0.45)
fig.savefig("figs/Fig2_G4_benchmark.png", dpi=600); fig.savefig("figs/Fig2_G4_benchmark.pdf"); plt.close(fig)
ENS_GAIN = rows
