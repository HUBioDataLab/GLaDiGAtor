import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4

def nstyle():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6, 'xtick.labelsize': 5.5,
        'ytick.labelsize': 5.5, 'legend.fontsize': 5.5, 'axes.linewidth': 0.5,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 600, 'axes.titlepad': 3, 'axes.labelpad': 2, 'legend.frameon': False})

nstyle()

ts_all = pd.read_csv("temporal_G4_summary.csv").set_index('name')

conds = [('T_h7.7', 'GLaDiGAtor-GCN (main analysis)', '#3b6ea8'),
         ('T_h7.7_noOntoDD', 'GLaDiGAtor-GCN − ontology relation', '#8fb0d6'),
         ('T_h7.7_undatedTrain', 'GLaDiGAtor-GCN + undated associations', '#1f3f66'),
         ('T_h1', 'Graph-free (main analysis)', '#9e9e9e'),
         ('T_h1_undatedTrain', 'Graph-free + undated associations', '#5e5e5e')]
cols = [('test_auroc', 'Overall'),
        ('seen_both_auroc', 'Both seen'),
        ('unseen_gene_seen_disease_auroc', 'Unseen genes'),
        ('seen_gene_unseen_disease_auroc', 'Unseen diseases'),
        ('unseen_gene_unseen_disease_auroc', 'Both unseen')]

fig, ax = plt.subplots(figsize=(160 * MM, 72 * MM))
w = 0.16
for i, (n, lab, c) in enumerate(conds):
    mu = [float(ts_all.loc[n, cc].split('±')[0]) for cc, _ in cols]
    sd = [float(ts_all.loc[n, cc].split('±')[1]) for cc, _ in cols]
    x = np.arange(len(cols)) + (i - 2) * w
    ax.bar(x, np.array(mu) - 0.5, bottom=0.5, width=w * 0.92, color=c, lw=0, label=lab)
    ax.errorbar(x, mu, yerr=sd, fmt='none', ecolor='#222', elinewidth=0.4, capsize=0.7, capthick=0.4)
    for xi, m_, s_ in zip(x, mu, sd):   # mean value at the top of each bar
        ax.text(xi, m_ + s_ + 0.003, f"{m_:.3f}".lstrip('0'), rotation=90, ha='center', va='bottom', fontsize=4.2)
ax.axhline(0.5, color='#444', lw=0.5)
ax.set_ylim(0.5, 0.75)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([c[1] for c in cols])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Test AUROC (2017–2019)')
ax.legend(ncol=3, fontsize=5, loc='upper right', handlelength=1, columnspacing=1.0)
ax.set_title('Time-based split: sensitivity to the ontology relation and to undated associations (main graph)', loc='left')
fig.tight_layout()
ax.set_axisbelow(True); ax.grid(axis='y', ls=(0, (3, 2)), lw=0.4, color='#8c8c8c', alpha=0.45)   # light dashed background gridlines
fig.savefig("figs/FigS3_time_sensitivity.png", dpi=600)
fig.savefig("figs/FigS3_time_sensitivity.pdf")
plt.close(fig)