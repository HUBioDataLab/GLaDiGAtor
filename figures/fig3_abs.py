"""Figure 3 / Fig. S4 — ablations as absolute AUROC on the main graph (Graph 4, DisGeNET score >= 0.05) and Graph 5 (curated).
usage: python fig3_abs.py GCN Fig3_ablations_abs.png   |   python fig3_abs.py GATv2 FigS4_ablations_GATv2.png
input: ablations_abs_long.csv (G, backbone, config, split_mode, seed, test_auroc), tidy_all_runs.csv (graph-free reference)
"""
import sys
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
import figlib as F

BB, OUT = sys.argv[1], sys.argv[2]
F.nstyle()
D = pd.read_csv("ablations_abs_long.csv")
T = pd.read_csv("tidy_all_runs.csv", low_memory=False)
GF = T[T.model == "Graph-free"].groupby(["graph", "split_mode"]).test_auroc.mean()

ROWS = [("full", "Full model", "#1b1b1b"),
        ("noProtT5", "− ProtT5 gene features", "#6a51a3"), ("noBioBERT", "− BioBERT disease features", "#6a51a3"),
        ("noLM", "− both feature sets", "#6a51a3"),
        ("noPPI", "− PPI relation", "#2a8c82"), ("noOntoDD", "− ontology D–D relation", "#2a8c82"),
        ("ontoPermuted", "ontology D–D relation permuted", "#2a8c82"), ("noPPI_noDD", "− PPI and ontology D–D", "#2a8c82"),
        ("noColdSim", "− cold-start simulation", "#d1603d"), ("noSemDecoder", "− semantic score term", "#d1603d")]
PROTS = [("gene", "Unseen genes"), ("disease", "Unseen diseases"), ("both", "Both unseen"), ("random", "Random split")]
GRAPHS = [("G4", "Main graph (DisGeNET score ≥ 0.05; 375,609 associations)"), ("G5", "Graph 5 (curated; 78,097 associations)")]
XMAX = {"random": 0.93, "gene": 0.74, "disease": 0.87, "both": 0.695}   # both < 0.70 so its last tick does not collide with the next panel

fig = plt.figure(figsize=(183 * F.MM, 150 * F.MM))
gs = fig.add_gridspec(2, 4, hspace=0.34, wspace=0.07, left=0.205, right=0.985, top=0.905, bottom=0.085)
letters = iter("abcdefgh")
for gi, (G, gtitle) in enumerate(GRAPHS):
    for pj, (prot, pname) in enumerate(PROTS):
        ax = fig.add_subplot(gs[gi, pj])
        d = D[(D.G == G) & (D.backbone == BB) & (D.split_mode == prot)]
        full = d[d.config == "full"].set_index("seed").test_auroc
        y = np.arange(len(ROWS))[::-1]
        for yi, (cfg, lab, col) in zip(y, ROWS):
            v = d[d.config == cfg].set_index("seed").test_auroc
            if v.empty:
                ax.text(0.505, yi, "not run", va="center", fontsize=4.6, color="0.55"); continue
            m, s = v.mean(), v.std(ddof=1)
            face = col if cfg == "full" else mpl.colors.to_rgba(col, 0.42)
            ax.barh(yi, m - 0.5, left=0.5, height=0.68, color=face, edgecolor=col, linewidth=0.5)
            ax.errorbar(m, yi, xerr=s, fmt="none", ecolor="0.15", elinewidth=0.45, capsize=1.0, capthick=0.45)
            star = ""
            if cfg != "full":
                common = v.index.intersection(full.index)
                if len(common) >= 3:
                    p = ttest_rel(v.loc[common], full.loc[common]).pvalue
                    star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            span = XMAX[prot] - 0.5
            if m - 0.5 > 0.3 * span:   # label inside the bar, left-aligned
                ax.text(0.5 + 0.02 * span, yi, f"{m:.3f}{star}", va="center", ha="left", fontsize=4.6,
                        color="white" if cfg == "full" else "0.1")
            else:
                ax.text(m + s + 0.02 * span, yi, f"{m:.3f}{star}", va="center", ha="left", fontsize=4.6, color="0.1")
        if len(full):
            ax.axvline(full.mean(), color="0.1", lw=0.5, ls=(0, (3, 2)), zorder=0)
        g = GF.get((G, prot))
        if g is not None:
            ax.axvline(g, color="#9a9a9a", lw=0.6, ls=(0, (1, 1.2)), zorder=0)
        ax.set_xlim(0.5, XMAX[prot]); ax.set_ylim(-0.6, len(ROWS) - 0.4)
        ax.set_yticks(y); ax.set_yticklabels([r[1] for r in ROWS] if pj == 0 else [])
        ax.tick_params(axis="y", length=0)
        if pj == 0:
            for tl, r in zip(ax.get_yticklabels(), ROWS):
                tl.set_color(r[2]); tl.set_fontweight("bold" if r[0] == "full" else "normal")
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1 if XMAX[prot] - 0.5 > 0.3 else 0.05))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".rstrip('0').rstrip('.') if v != 0.5 else '0.5'))
        ax.set_xlabel("Test AUROC" if gi == 1 else "", fontsize=6)
        ax.set_title(pname, fontsize=6.5, pad=3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        F.letter(ax, next(letters), x=-0.06 if pj else -0.98, y=1.02)
    fig.text(0.205, 0.955 if gi == 0 else 0.475, gtitle + f" — {BB} backbone", fontsize=7, fontweight="bold", ha="left")
h = [mpl.lines.Line2D([], [], color="0.1", lw=0.6, ls=(0, (3, 2)), label="full model"),
     mpl.lines.Line2D([], [], color="#9a9a9a", lw=0.8, ls=(0, (1, 1.2)), label="graph-free model"),
     mpl.patches.Patch(fc=mpl.colors.to_rgba("#6a51a3", 0.42), ec="#6a51a3", lw=0.5, label="input features"),
     mpl.patches.Patch(fc=mpl.colors.to_rgba("#2a8c82", 0.42), ec="#2a8c82", lw=0.5, label="graph relations"),
     mpl.patches.Patch(fc=mpl.colors.to_rgba("#d1603d", 0.42), ec="#d1603d", lw=0.5, label="training and decoder")]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=5.6, bbox_to_anchor=(0.6, 0.0), handlelength=1.6)
fig.savefig(OUT, dpi=450); fig.savefig(OUT.replace(".png", ".pdf"))
