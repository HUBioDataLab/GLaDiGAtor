import sys
import types

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, FuncFormatter
from scipy import stats

# Load figlib as a module
figlib_code = open("figlib_v1.py").read()
F = types.ModuleType("figlib")
exec(figlib_code, F.__dict__)
sys.modules["figlib"] = F

F.nstyle()

mpl.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                     'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})


def fixticks(ax, n=4):
    ax.yaxis.set_major_locator(MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]))
    t = ax.get_yticks()
    step = np.min(np.diff(t)) if len(t) > 1 else 0.1
    dec = max(2, int(np.ceil(-np.log10(step) - 1e-9)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{dec}f}"))


F.fixticks = fixticks

ALL = pd.read_csv("tidy_all_runs.csv")
E = pd.read_csv("ensemble_G4.csv")
DGS = pd.read_csv("G4_degree_strata_long.csv")
h1s = pd.read_csv("h1strata.csv")

GM = {'Graph_Own_0.9': 'G1', 'Graph_Own_0.5': 'G2', 'Graph_Own_0.1': 'G3',
      'Graph_Own_0.05': 'G4', 'Graph_Comparison_SkipGNN': 'G5', 'Graph_Comparison_OGB': 'G6'}
h1s['graph'] = h1s.graph.map(GM)
h1s = h1s[h1s.split_mode == 'disease']

BINS = ['0-0', '1-2', '3-10', '>=11']
BL = ['0', '1–2', '3–10', '≥11']
V5 = ['Graph-free', 'GCN', 'GATv2', 'SRMA', 'SRGA']
DISP = {m: 'GLaDiGAtor-' + m for m in ['GCN', 'GATv2', 'SRMA', 'SRGA']}   # our models, labelled as in the main text
TOPS = []

oc = ALL[ALL.split_mode == 'disease'][['graph', 'model', 'seed', 'auroc_dis_with_dd',
                                       'auroc_dis_without_dd', 'n_pairs_dis_without_dd',
                                       'seconds', 'best_epoch']]


def binvals(m, prot, kind, b):
    return DGS[(DGS.model == m) & (DGS.protocol == prot) &
               (DGS.stratum == f'{kind}_{b}')].sort_values('seed').auroc.values


def grouped(ax, prot, title, lt):
    wd = 0.16
    for mi, m in enumerate(V5):
        mu = []
        sd = []
        xs = []
        for bi, b in enumerate(BINS):
            v = binvals(m, prot, 'gene_gd', b)
            if len(v) == 0:
                continue
            mu.append(v.mean())
            sd.append(v.std(ddof=1))
            xs.append(bi + (mi - 2) * wd)
        ax.bar(xs, np.array(mu) - 0.5, bottom=0.5, width=wd * 0.92,
               color=F.PAL[m], lw=0, label=DISP.get(m, m), zorder=2)
        ax.errorbar(xs, mu, yerr=sd, fmt='none', ecolor='#222222',
                    elinewidth=0.45, capsize=0.8, capthick=0.45, zorder=3)
        for x_, m_, s_ in zip(xs, mu, sd):   # mean value at the top of each bar
            ax.text(x_, m_ + s_ + 0.006, f"{m_:.3f}".lstrip('0'), rotation=90, ha='center', va='bottom', fontsize=4.2)
        TOPS.append(max(np.array(mu) + np.array(sd)))
    ns = [int(DGS[(DGS.protocol == prot) & (DGS.stratum == f'gene_gd_{b}')].n.mean())
          if len(DGS[(DGS.protocol == prot) & (DGS.stratum == f'gene_gd_{b}')]) else 0
          for b in BINS]
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{l}\n(n={n / 1000:.1f}k)" if n >= 1000 else f"{l}\n(n={n})"
                        for l, n in zip(BL, ns)])
    ax.tick_params(axis='x', length=0)
    ax.axhline(0.5, color='#444444', lw=0.5)
    ax.set_xlabel("Gene's training associations")
    ax.set_ylabel('Test AUROC')
    ax.set_title(title, loc='left')
    ax.set_ylim(0.5, max(TOPS) + 0.065)   # headroom for the value labels
    TOPS.clear()
    fixticks(ax, 5)
    F.letter(ax, lt, x=-0.2, y=1.05)


GG = ['G2', 'G3', 'G4', 'G5', 'G6']
rows = []
for G in GG:
    hf = h1s[h1s.graph == G].set_index('seed')
    for m in F.OURS:
        d = oc[(oc.graph == G) & (oc.model == m)].set_index('seed')
        rows.append(dict(graph=G, model=m,
                         w=(d.auroc_dis_with_dd - hf.auroc_dis_with_dd).mean(),
                         wo=(d.auroc_dis_without_dd - hf.auroc_dis_without_dd).mean()))
OC = pd.DataFrame(rows)
s_ = OC.groupby('graph')[['w', 'wo']].agg(['mean', 'std']).loc[GG]
xg = np.arange(len(GG))

RM = ['Graph-free', 'GCN', 'GATv2', 'SRMA', 'SRGA']
rt = ALL[(ALL.graph == 'G4') & ALL.model.isin(RM) & (ALL.split_mode != 'temporal')]
med = rt.groupby('model').seconds.median().loc[RM] / 60
q1 = rt.groupby('model').seconds.quantile(0.25).loc[RM] / 60
q3 = rt.groupby('model').seconds.quantile(0.75).loc[RM] / 60

wd = 0.25
ymax = 0
for mi, m in enumerate(['SRMA', 'SRGA', 'GATv2']):
    for bi, b in enumerate(BINS):
        x_ = binvals(m, 'random', 'gene_gd', b)
        y_ = binvals('GCN', 'random', 'gene_gd', b)
        d = x_ - y_
        top_ = d.mean() + d.std(ddof=1)
        ymax = max(ymax, top_)

fig = plt.figure(figsize=(183 * F.MM, 130 * F.MM))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.75, wspace=1.25,
                      left=0.085, right=0.99, top=0.885, bottom=0.135)

ax = fig.add_subplot(gs[0, 0:3])
grouped(ax, 'disease', 'Unseen diseases: by gene support', 'a')
ax.texts[-1].set_x(-0.13)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 0.995),
           fontsize=5.5, handlelength=1, columnspacing=1.2)

ax = fig.add_subplot(gs[0, 3:6])
grouped(ax, 'random', 'Random split: by gene support', 'b')
ax.texts[-1].set_x(-0.13)

def vlabel(ax, x, top, txt, pad=0.002):   # value at the top of a bar (above zero for negative bars, as the axis starts at 0)
    ax.text(x, max(top, 0) + pad, txt, rotation=90, ha='center', va='bottom', fontsize=4.2)


ax = fig.add_subplot(gs[1, 0:2])
for mi, m in enumerate(['SRMA', 'SRGA', 'GATv2']):
    for bi, b in enumerate(BINS):
        x_ = binvals(m, 'random', 'gene_gd', b)
        y_ = binvals('GCN', 'random', 'gene_gd', b)
        d = x_ - y_
        xx = bi + (mi - 1) * wd
        ax.bar(xx, d.mean(), width=wd * 0.9, color=F.PAL[m], lw=0,
               label=DISP[m] if bi == 0 else None)
        ax.errorbar(xx, d.mean(), yerr=d.std(ddof=1), fmt='none',
                    ecolor='#222222', elinewidth=0.45, capsize=0.8, capthick=0.45)
        star = '*' if stats.ttest_rel(x_, y_).pvalue < 0.05 else ''
        vlabel(ax, xx, d.mean() + d.std(ddof=1), f"{d.mean():+.3f}".replace('0.', '.', 1).replace('-', '−') + star)
ax.set_ylim(0, ymax + 0.04)   # axis starts at 0
ax.axhline(0, color='#444444', lw=0.5)
ax.set_xticks(range(4))
ax.set_xticklabels(BL)
ax.tick_params(axis='x', length=0)
ax.set_xlabel("Gene's training associations")
ax.set_ylabel('Δ AUROC vs GLaDiGAtor-GCN\n(random split)')
ax.set_title('Gain over GLaDiGAtor-GCN is\nconfined to sparse genes', loc='left')
ax.legend(fontsize=5, loc='upper right', handlelength=1)
F.letter(ax, 'c', x=-0.3, y=1.05)

ax = fig.add_subplot(gs[1, 2:4])
for off, key, col, lab in [(-0.18, 'w', '#3d5a6c', 'Disease has ontology edge'), (0.18, 'wo', '#a9bcc8', 'No ontology edge')]:
    mu_, sd_ = s_[(key, 'mean')].values, s_[(key, 'std')].values
    ax.bar(xg + off, mu_, 0.36, color=col, lw=0, label=lab)
    ax.errorbar(xg + off, mu_, yerr=sd_, fmt='none', ecolor='#222', elinewidth=0.45, capsize=0.8)
    for x_, m_, e_ in zip(xg + off, mu_, sd_):
        vlabel(ax, x_, m_ + e_, f"{m_:+.3f}".replace('0.', '.', 1).replace('-', '−'), pad=0.008)
ax.set_ylim(0, float(np.nanmax(s_[('w', 'mean')] + s_[('w', 'std')])) + 0.05)   # axis starts at 0
ax.axhline(0, color='#444444', lw=0.5)
ax.set_xticks(xg)
ax.set_xticklabels([f"G{g[1]}" for g in GG])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Gain over graph-free\n(unseen diseases, Δ AUROC)')
ax.set_title('Ontology edges carry part\nof the unseen-disease gain', loc='left')
ax.legend(fontsize=5, loc='upper left', handlelength=1)
F.letter(ax, 'd', x=-0.42, y=1.05)

ax = fig.add_subplot(gs[1, 4:6])
ax.bar(range(5), med, color=[F.PAL[m] for m in RM], lw=0, width=0.65)
ax.errorbar(range(5), med, yerr=[med - q1, q3 - med],
            fmt='none', ecolor='#222', elinewidth=0.45, capsize=0.8)
for x_, m_, t_ in zip(range(5), med.values, q3.values):
    ax.text(x_, t_ + 0.06, f"{m_:.1f}", ha='center', va='bottom', fontsize=4.6)
ax.set_ylim(0, float(q3.max()) + 0.5)
ax.set_xticks(range(5))
ax.set_xticklabels([DISP.get(m, m) for m in RM], rotation=40, ha='right', rotation_mode='anchor')
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Training time per run (min)\nmedian (IQR)')
ax.set_title('Computational cost', loc='left')
F.letter(ax, 'e', x=-0.42, y=1.05)

for _ax in fig.axes:   # light dashed background gridlines at the y ticks
    _ax.set_axisbelow(True); _ax.grid(axis='y', ls=(0, (3, 2)), lw=0.4, color='#8c8c8c', alpha=0.45)
fig.savefig("figs/Fig4_variant_analyses.png", dpi=600); fig.savefig("figs/Fig4_variant_analyses.pdf")
plt.close(fig)