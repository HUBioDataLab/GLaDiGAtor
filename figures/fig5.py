"""Figure 5 — prospective prediction, literature enrichment and the top-30 literature table.
Reads pros/literature_validation_v2.csv (Table S9) and pros/funnel.json."""
import numpy as np, pandas as pd, re
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import fisher_exact
import figlib as F
F.nstyle()
import json
LV = pd.read_csv("pros/literature_validation_v2.csv")   # Supplementary Table S9
fj = json.load(open("pros/funnel.json"))              # written by prospective/pros_pipeline.py
SHORT = {'ROM1': 'Co-mentioned in an HIV-retinopathy study; no link stated',
         'CLRN1': 'Usher syndrome 3 gene linked to macular cone loss, not pigmentation',
         'SGCG': 'Limb-girdle dystrophy cohort; tibial dystrophy not linked',
         'RGR': 'Review links RGR to retinal dystrophies in general',
         'PDE6C': 'Achromatopsia/CSNB mechanisms; this disorder not studied',
         'PDE6H': 'Review lists PDE6H under achromatopsia only',
         'KCNV2': 'Review lists KCNV2 under cone dystrophies, not monochromatism',
         'SPATA16': 'Methylation study with only two obstructive-azoospermia samples',
         'DNAAF2': 'Variants in a primary ciliary dyskinesia (Kartagener) cohort',
         'NR0B1': 'NR0B1 (DAX1) duplication causes XY gonadal dysgenesis',
         'DNAI2': 'Loss-of-function variants cause PCD with outer-dynein-arm defects'}
VC = {'Co-mention, no link': '#bdbdbd', 'Supported': '#2a8c82', 'Supported (animal model)': '#2a8c82', 'Weak': '#e0a458', 'Co-mention only': '#bdbdbd', 'No co-mention': 'white'}
VL = {'Co-mention, no link': 'co-mention', 'Supported': 'supported', 'Supported (animal model)': 'supported†', 'Weak': 'weak', 'Co-mention only': 'co-mention', 'No co-mention': 'none'}


def tidy_name(s, n=52):
    s = s if not s.isupper() else s.capitalize()
    return s if len(s) <= n else s[:n - 1].rstrip(' ,') + '…'


a = LV[LV.group == 'prediction'].sort_values('rank'); b = LV[LV.group == 'background']
fig = plt.figure(figsize=(183 * F.MM, 168 * F.MM))
gs = fig.add_gridspec(2, 3, height_ratios=[0.62, 1.0], width_ratios=[1.15, 1.1, 0.9], hspace=0.22, wspace=0.45,
                      left=0.19, right=0.99, top=0.96, bottom=0.02)
# a funnel
labs = ['All unobserved pairs', 'Ensemble top 300,000', 'Absent from DisGeNET', 'No ontology near-duplicate',
        'Disease concepts only', 'No locus-numbered subtype', 'One per gene and disease', 'Literature-checked']
steps = list(zip(labs, fj.values())); v_ = [np.log10(n) for _, n in steps]; y = np.arange(len(steps))[::-1]
ax = fig.add_subplot(gs[0, 0])
ax.barh(y, v_, height=0.62, color=[mpl.colors.to_rgba('#c8553d', 0.35 + 0.65 * i / 7) for i in range(8)], lw=0)
for yy, (lab, n), v in zip(y, steps, v_): ax.text(v + 0.15, yy, f"{n:,}", va='center', fontsize=5.2)
ax.set_yticks(y); ax.set_yticklabels([s[0] for s in steps]); ax.set_xlim(0, 11.2)
ax.set_xticks([0, 2, 4, 6, 8]); ax.set_xticklabels(['1', '$10^{2}$', '$10^{4}$', '$10^{6}$', '$10^{8}$'])
ax.set_xlabel('Candidate pairs (log scale)'); ax.tick_params(axis='y', length=0)
ax.set_title('Selecting genuinely new candidates', loc='left'); F.letter(ax, 'a', x=-0.75)
# b enrichment
S20 = {'DNAAF2','DNAI2','ZMYND15','FSIP2','CNGB3','IMPG2','ABCA4','NPHP4','COL17A1','LRRCC1'}; B20 = {'FOXL2','EIF4A3'}
cats = [('PubMed\n(ti/ab)', lambda d: d.pubmed_hits > 0), ('PMC\nfull text', lambda d: d.pmc_fulltext_hits > 0),
        ('OpenAlex\n(+conf.)*', lambda d: d.openalex_hits > 0),
        ('Verified', lambda d: d.status.str.startswith('Supported')),
        ('Verified\n2020–26', lambda d: d.status.str.startswith('Supported') & d.gene.isin(S20 if d.group.iloc[0] == 'prediction' else B20))]
ax = fig.add_subplot(gs[0, 1]); x = np.arange(len(cats)); w = 0.38
for k, (d, col, lab) in enumerate([(a, '#c8553d', 'Top 300 predictions'), (b, '#9e9e9e', 'Matched random pairs')]):
    fr = [f(d).mean() for _, f in cats]
    ax.bar(x + (k - 0.5) * w, np.array(fr) * 100, width=w, color=col, lw=0, label=lab)
    for xi, f_ in zip(x, fr):
        ax.text(xi + (k - 0.5) * w, f_ * 100 + 0.5, f"{f_ * 100:.0f}" if f_ >= 0.01 else f"{f_ * 100:.1f}", ha='center', fontsize=4.8)
STATS = []
for xi, (name, f) in zip(x, cats):
    ta, tb = f(a).sum(), f(b).sum(); o, p = fisher_exact([[ta, 300 - ta], [tb, 300 - tb]]); STATS.append((name, ta, tb, o, p))
    ps = f"{p:.0e}".split('e'); pt = f"$p$ = {ps[0]}×10$^{{{int(ps[1])}}}$" if p < 1e-3 else f"$p$ = {p:.2f}" if p >= 0.01 else f"$p$ = {p:.3f}"
    ax.text(xi, f(a).mean() * 100 + 6.5, f"OR {o:.1f}\n{pt}", ha='center', fontsize=4.6, color='#333')
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cats], fontsize=4.8)
ax.text(1.0, -0.2, '* incl. conference abstracts', transform=ax.transAxes, ha='right', fontsize=4.5, color='#555'); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Pairs with evidence (%)'); ax.set_ylim(0, 72); ax.legend(loc='upper right', fontsize=5, handlelength=1)
ax.set_title('Literature support vs background', loc='left'); F.letter(ax, 'b', x=-0.25)
# c rank
ax = fig.add_subplot(gs[0, 2]); bins = [(1, 50), (51, 100), (101, 200), (201, 300)]; xb = np.arange(4)
fa = [(a[(a['rank'] >= lo) & (a['rank'] <= hi)].pubmed_hits > 0).mean() for lo, hi in bins]
fv = [(a[(a['rank'] >= lo) & (a['rank'] <= hi)].status.str.startswith('Supported')).mean() for lo, hi in bins]
ax.bar(xb - 0.19, np.array(fa) * 100, 0.38, color='#c8553d', lw=0, label='PubMed co-mention')
ax.bar(xb + 0.19, np.array(fv) * 100, 0.38, color='#2a8c82', lw=0, label='Verified support')
ax.axhline((b.pubmed_hits > 0).mean() * 100, color='#5b2c83', lw=0.9, ls='--', label='Random pairs, PubMed', zorder=3)   # dark purple: distinct from the grey gridlines
ax.set_xticks(xb); ax.set_xticklabels(['1–50', '51–\n100', '101–\n200', '201–\n300']); ax.set_xlabel('Ensemble rank')
ax.set_ylabel('Pairs (%)'); ax.tick_params(axis='x', length=0); ax.set_ylim(0, 48)
ax.legend(loc='upper right', fontsize=4.8, handlelength=1.3); ax.set_title('Evidence by rank', loc='left'); F.letter(ax, 'c', x=-0.3)
# d table
ax = fig.add_subplot(gs[1, :]); ax.axis('off'); ax.set_xlim(0, 183); ax.set_ylim(0, 100)
F.letter(ax, 'd', x=-0.21 + 0.0, y=0.99)
ax.text(-34, 100.5, 'The 30 highest-ranked literature-checked predictions and their literature status', fontsize=6.5, ha='left', va='bottom')
cols = [(-34, 'Rank', 'left'), (-26, 'Gene', 'left'), (-12, 'Disease (UMLS concept)', 'left'), (60, 'Evidence', 'left'),
        (77, 'Best source (year)', 'left'), (106, 'How the relation is reported', 'left')]
rh = 96 / 31
for xx, t, ha in cols: ax.text(xx, 98.2, t, fontsize=5.4, fontweight='bold', ha=ha, va='center')
ax.plot([-34, 182], [96.8, 96.8], color='#333', lw=0.5, clip_on=False)
TOP30 = a.head(30)
for i, r in enumerate(TOP30.itertuples()):
    yy = 96.8 - (i + 0.5) * rh
    if i % 2 == 0: ax.add_patch(Rectangle((-34, yy - rh / 2), 216, rh, fc='#f6f6f6', lw=0, clip_on=False, zorder=0))
    ax.text(-34, yy, f"{r.rank}", fontsize=5.1, va='center')
    ax.text(-26, yy, r.gene, fontsize=5.1, va='center', style='italic')
    ax.text(-12, yy, tidy_name(r.disease), fontsize=5.1, va='center')
    ax.add_patch(FancyBboxPatch((60, yy - 1.05), 13.5, 2.1, boxstyle='round,pad=0,rounding_size=0.8', fc=VC[r.status],
                                ec='#bbbbbb' if r.status == 'No co-mention' else 'none', lw=0.4, clip_on=False))
    ax.text(66.75, yy, VL[r.status], fontsize=4.8, va='center', ha='center', color='white' if r.status.startswith('Supported') else '#333')
    src = str(r.best_source).replace('https://doi.org/', 'doi:') if isinstance(r.best_source, str) and r.best_source else ''
    ax.text(77, yy, f"{src[:22]} ({int(r.source_year) if pd.notna(r.source_year) else 'n.d.'})" if src else '–', fontsize=4.6, va='center')
    hw = '–' if r.status == 'No co-mention' else str(r.how_reported)
    ax.text(106, yy, hw if len(hw) <= 78 else hw[:77] + '…', fontsize=4.8, va='center', color='#333')
ax.plot([-34, 182], [96.8 - 30 * rh, 96.8 - 30 * rh], color='#333', lw=0.5, clip_on=False)
for _ax, _axis in zip(fig.axes[:3], ['x', 'y', 'y']):   # light dashed background gridlines: vertical in a, horizontal in b, c
    _ax.set_axisbelow(True); _ax.grid(axis=_axis, ls=(0, (3, 2)), lw=0.4, color='#8c8c8c', alpha=0.45)
fig.savefig("figs/Fig5_prospective.png", dpi=600); fig.savefig("figs/Fig5_prospective.pdf"); plt.close(fig)
