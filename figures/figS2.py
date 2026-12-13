import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# Load figlib definitions inline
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


def bars_from_chance(ax, labels, data, base=0.5):
    pos = np.arange(len(labels))
    mu = np.array([np.mean(d) for d in data]); sd = np.array([np.std(d, ddof=1) for d in data])
    ax.bar(pos, mu - base, bottom=base, width=0.7, color=[PAL[m] for m in labels], lw=0, zorder=2)
    ax.errorbar(pos, mu, yerr=sd, fmt='none', ecolor='#222222', elinewidth=0.5, capsize=1.1, capthick=0.5, zorder=3)
    ax.axhline(base, color='#444444', lw=0.5, zorder=1)
    for p_, m_, s_ in zip(pos, mu, sd):   # mean value at the top of each bar
        ax.text(p_, max(m_ + s_, base) + 0.008, f"{m_:.3f}".lstrip('0'), rotation=90, ha='center', va='bottom', fontsize=4.2)
    ax.set_xticks(pos)
    return pos, mu, sd


nstyle()

ALLr = pd.read_csv('tidy_all_runs.csv')

MS = ['SRMA', 'SRGA', 'GATv2', 'GCN', 'Graph-free', 'HOGCN', 'SkipGNN']
DISP = [('GLaDiGAtor-' + m) if m in OURS else m for m in MS]   # our models labelled as in the main text
fig, axes = plt.subplots(4, 6, figsize=(183*MM, 172*MM), sharey='row')
for r, mo in enumerate(['gene', 'disease', 'both', 'random']):
    top = 0.5
    for c_, G in enumerate(['G1', 'G2', 'G3', 'G4', 'G5', 'G6']):
        ax = axes[r, c_]
        data = [ALLr[(ALLr.graph == G) & (ALLr.split_mode == mo) & (ALLr.model == m)].test_auroc.values for m in MS]
        _, mu, sd = bars_from_chance(ax, MS, data)
        top = max(top, np.nanmax(mu + sd))
        ax.axvspan(4.5, 6.5, color='#f3f3f3', zorder=0, lw=0)   # published baselines only
        ax.set_xticklabels(DISP if r == 3 else [], rotation=60, ha='right', rotation_mode='anchor', fontsize=5)
        ax.tick_params(axis='x', length=0)
        if r == 0:
            ax.set_title(f"Graph {G[1]}" + (" (main)" if G == 'G4' else ""), loc='center')
        if c_ == 0:
            ax.set_ylabel(f"{PNAME[mo]}\nTest AUROC")
    axes[r, 0].set_ylim(0.5, top + 0.075)   # y axis starts at chance (0.5); headroom for the value labels
fig.tight_layout(h_pad=0.6, w_pad=0.3)
for _ax in fig.axes:   # light dashed background gridlines at the y ticks
    _ax.set_axisbelow(True); _ax.grid(axis='y', ls=(0, (3, 2)), lw=0.4, color='#8c8c8c', alpha=0.45)
fig.savefig("figs/FigS2_all_graphs_auroc.png", dpi=600); fig.savefig("figs/FigS2_all_graphs_auroc.pdf")