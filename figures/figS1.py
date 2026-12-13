import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

MM = 1 / 25.4
PAL = {'Ensemble': '#1b1b1b', 'SRMA': '#c8553d', 'SRGA': '#e0a458', 'GATv2': '#5aa1a3', 'GCN': '#3b6ea8',
       'Graph-free': '#9e9e9e', 'HOGCN': '#c9b79c', 'SkipGNN': '#a3917a',
       'SkipGNN (published decoder)': '#ddd3c4', 'ResMGCN (published decoder)': '#e8e2d8'}
OURS = ['SRMA', 'SRGA', 'GATv2', 'GCN']
ORDER = ['Ensemble', 'SRMA', 'SRGA', 'GATv2', 'GCN', 'Graph-free', 'HOGCN', 'SkipGNN']
PROT = ['random', 'gene', 'disease', 'both', 'temporal']
PNAME = {'random': 'Random split', 'gene': 'Unseen genes', 'disease': 'Unseen diseases',
         'both': 'Both unseen', 'temporal': 'Time-based split'}


def nstyle():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
        'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6, 'xtick.labelsize': 5.5,
        'ytick.labelsize': 5.5, 'legend.fontsize': 5.5, 'axes.linewidth': 0.5,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 600, 'axes.titlepad': 3, 'axes.labelpad': 2, 'legend.frameon': False})


def letter(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


nstyle()

CG = pd.read_csv("crossgraph_variants.csv")
P4 = ['gene', 'disease', 'both', 'random']
GR = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']
GL = ['G1 (0.9k)', 'G2 (10k)', 'G3 (335k)', 'G4, main (376k)', 'G5 (78k, curated)', 'G6 (71k, OGB)']


def fig2():
    fig, axes = plt.subplots(2, 4, figsize=(183 * MM, 92 * MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.885, top=0.93, bottom=0.1, wspace=0.05, hspace=0.12)
    specs = [('d_graphfree', 'p_gf', TwoSlopeNorm(vcenter=0, vmin=-0.05, vmax=0.25), 'Gain over graph-free model'),
             ('d_baseline', 'p_bl', TwoSlopeNorm(vcenter=0, vmin=-0.05, vmax=0.35), 'Gain over best published baseline')]
    cmap = plt.get_cmap('PuOr_r')
    for r, (col, pc, norm, lab) in enumerate(specs):
        for c, v in enumerate(OURS):
            ax = axes[r, c]
            d = CG[(CG.variant == v) & (CG.protocol.isin(P4))]
            M = d.pivot(index='graph', columns='protocol', values=col).loc[GR, P4]
            Pp = d.pivot(index='graph', columns='protocol', values=pc).loc[GR, P4]
            im = ax.imshow(M.values, cmap=cmap, norm=norm, aspect='auto')
            for i in range(6):
                for j in range(4):
                    x = M.values[i, j]
                    s = f"{x:+.3f}".replace('0.', '.', 1) + ('*' if Pp.values[i, j] < 0.05 else '')
                    ax.text(j, i, s, ha='center', va='center', fontsize=5,
                            color='white' if norm(x) > 0.85 or norm(x) < 0.1 else '#1b1b1b')
            ax.tick_params(length=0)
            [s_.set_visible(False) for s_ in ax.spines.values()]
            if r == 0:
                ax.set_title(v, color=PAL[v], fontweight='bold')
            ax.set_xticks(range(4))
            ax.set_xticklabels(['Unseen\ngenes', 'Unseen\ndiseases', 'Both\nunseen', 'Random\nsplit'])
            ax.set_yticks(range(6))
            ax.set_yticklabels(GL)
        p0 = axes[r, -1].get_position()
        cax = fig.add_axes([0.9, p0.y0 + 0.02, 0.012, p0.height - 0.04])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('Δ AUROC', fontsize=5.5)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=5, width=0.4, length=1.5)
        axes[r, 0].text(-0.75, 0.5, lab, transform=axes[r, 0].transAxes, rotation=90,
                        va='center', ha='center', fontsize=6.5, fontweight='bold')
    for ax, l in zip(axes.flat, 'abcdefgh'):
        letter(ax, l, x=-0.06, y=1.03)
    return fig


fig = fig2()
fig.savefig("figs/FigS1_crossgraph_gains.png", dpi=600)
fig.savefig("figs/FigS1_crossgraph_gains.pdf")
plt.close(fig)
print('ok')