"""Shared style, palette and data loaders for the GLaDiGAtor manuscript figures."""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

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


def load():
    ALL = pd.read_csv('tidy_all_runs.csv')
    E = pd.read_csv('ensemble_G4.csv')
    return ALL, E


def g4_values(ALL, E, model, prot):
    """Graph 4 AUROC per seed; variants and ensemble from the score-export reruns."""
    if model in OURS + ['Ensemble']:
        return E[(E.model == model) & (E.protocol == prot)].sort_values('seed').auroc.values
    return ALL[(ALL.graph == 'G4') & (ALL.split_mode == prot) & (ALL.model == model)].sort_values('seed').test_auroc.values


def bars_from_chance(ax, labels, data, base=0.5):
    pos = np.arange(len(labels))
    mu = np.array([np.mean(d) for d in data]); sd = np.array([np.std(d, ddof=1) for d in data])
    ax.bar(pos, mu - base, bottom=base, width=0.7, color=[PAL[m] for m in labels], lw=0, zorder=2)
    ax.errorbar(pos, mu, yerr=sd, fmt='none', ecolor='#222222', elinewidth=0.5, capsize=1.1, capthick=0.5, zorder=3)
    ax.axhline(base, color='#444444', lw=0.5, zorder=1)
    ax.set_xticks(pos)
    return pos


def zoom_box(ax, labels, data):
    pos = np.arange(len(labels))
    bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, showfliers=False, whis=(0, 100),
                    medianprops=dict(color='white', lw=0.8), whiskerprops=dict(lw=0.5),
                    capprops=dict(lw=0.5), boxprops=dict(lw=0.5))
    for i, m in enumerate(labels):
        bp['boxes'][i].set_facecolor(PAL[m]); bp['boxes'][i].set_edgecolor(PAL[m])
        for el in ('whiskers', 'caps'):
            for k in (2 * i, 2 * i + 1):
                bp[el][k].set_color(PAL[m])
    lo = min(d.min() for d in data); hi = max(d.max() for d in data); r = max(hi - lo, 1e-3)
    ax.set_ylim(lo - 0.12 * r, hi + 0.12 * r)
    ax.set_xticks(pos)
    return pos


def fixticks(ax, n=4):
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    ax.yaxis.set_major_locator(MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]))
    t = ax.get_yticks(); step = np.min(np.diff(t)) if len(t) > 1 else 0.1
    dec = max(2, int(np.ceil(-np.log10(step) - 1e-9)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{dec}f}"))

mpl.rcParams.update({'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold'})
