"""Figure 1 — GLaDiGAtor framework (redesigned). Drawn in millimetre coordinates."""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, RegularPolygon, Rectangle, FancyArrowPatch, Polygon
import figlib as F

F.nstyle()
W, H = 183, 170
GENE, DIS = '#3b6ea8', '#7b4f9e'
CPPI, CDD, CGD = '#8fb0d6', '#b99ad6', '#d98f74'
SRMA, GAT, GCN, SRGA = F.PAL['SRMA'], F.PAL['GATv2'], F.PAL['GCN'], F.PAL['SRGA']
INK = '#222222'; GREY = '#8a8a8a'

fig = plt.figure(figsize=(W * F.MM, H * F.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(8, H + 8); ax.axis('off')


def box(x, y, w, h, fc='#f2f2f2', ec='none', lw=0.6, r=1.6, z=1, ls='-'):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p); return p


def txt(x, y, s, fs=5.5, ha='center', va='center', c=INK, w='normal', z=5, **k):
    return ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=c, fontweight=w, zorder=z, **k)


def arrow(x0, y0, x1, y1, c=INK, lw=0.6, ms=5, ls='-', z=4, cs='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=c, lw=lw,
                                 ls=ls, zorder=z, connectionstyle=cs, shrinkA=0, shrinkB=0))


def gnode(x, y, r=1.5, c=GENE, z=6, alpha=1, ec='white'):
    ax.add_patch(Circle((x, y), r, fc=c, ec=ec, lw=0.4, zorder=z, alpha=alpha))


def dnode(x, y, r=1.7, c=DIS, z=6, alpha=1, ec='white'):
    ax.add_patch(RegularPolygon((x, y), 4, radius=r, orientation=np.pi / 4, fc=c, ec=ec, lw=0.4, zorder=z, alpha=alpha))


def edge(p, q, c, lw=0.8, ls='-', z=3, alpha=1):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle='round', alpha=alpha)


def vec(x, y, n, c, w=1.1, h=2.2, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        ax.add_patch(Rectangle((x + i * w, y), w, h, fc=mpl.colors.to_rgba(c, 0.25 + 0.7 * rng.random()), ec='white', lw=0.25, zorder=5))


def letter(x, y, s, title):
    txt(x, y, s, fs=8, ha='left', w='bold'); txt(x + 4.2, y, title, fs=6.5, ha='left')



# ───────────────────────── a. inputs and heterogeneous graph ─────────────────────────
letter(1, 174.5, 'a', 'Inputs and heterogeneous graph')
srcs = [(165.0, GENE, 'Protein sequence', 'MKTAYIAKQR…', 'ProtT5-XL', '1,024-d'),
        (155.0, DIS, 'Disease name + definition', '“A ciliopathy with…”', 'BioBERT', '768-d')]
for y, c, t1, t2, m, d in srcs:
    box(2, y - 3.8, 23, 7.6, fc='#f4f4f4')
    txt(13.5, y + 1.6, t1, fs=5.0); txt(13.5, y - 1.6, t2, fs=4.7, c=GREY, style='italic')
    arrow(25.4, y, 28.4, y, lw=0.5, ms=4)
    box(28.7, y - 2.6, 13, 5.2, fc=mpl.colors.to_rgba(c, 0.14), ec=c, lw=0.5)
    txt(35.2, y, m, fs=5.0, c=c, w='bold')
    arrow(42.0, y, 44.6, y, lw=0.5, ms=4)
    vec(44.9, y - 1.1, 6, c, seed=int(y))
    txt(48.2, y - 3.0, d, fs=4.5, c=GREY)
rel = [(142.0, CPPI, 'BioGRID', 'protein–protein (GG)'),
       (135.8, CDD, 'MONDO · HPO · MeSH', 'ontology disease–disease (DD)'),
       (129.6, CGD, 'DisGeNET v7.0', 'training gene–disease (GD)')]
for y, c, s, d in rel:
    box(2, y - 2.4, 19.5, 4.8, fc=mpl.colors.to_rgba(c, 0.16), ec=c, lw=0.5)
    txt(11.75, y, s, fs=4.7, w='bold')
    ax.plot([22.5, 27], [y, y], color=c, lw=1.4, solid_capstyle='round', zorder=4)
    txt(28.2, y, d, fs=4.8, ha='left')
txt(2, 124.6, 'DD edges: simGIC similarity between ontology terms,\ncomputed without association data (no leakage).', fs=4.5, ha='left', va='top', c=GREY)
gx = 60
G = {'g1': (gx + 2, 163), 'g2': (gx + 9, 155), 'g3': (gx + 1, 146), 'g4': (gx + 11, 140), 'g5': (gx + 3, 132), 'g6': (gx + 12, 126)}
D = {'d1': (gx + 27, 165), 'd2': (gx + 33, 155), 'd3': (gx + 26, 145), 'd4': (gx + 34, 137), 'd5': (gx + 27, 127)}
for a, b in [('g1', 'g2'), ('g2', 'g3'), ('g3', 'g4'), ('g2', 'g4'), ('g4', 'g5'), ('g5', 'g6'), ('g4', 'g6')]:
    edge(G[a], G[b], CPPI, lw=0.9)
for a, b in [('d1', 'd2'), ('d2', 'd3'), ('d3', 'd4'), ('d4', 'd5'), ('d2', 'd4')]:
    edge(D[a], D[b], CDD, lw=0.9)
for a, b in [('g1', 'd1'), ('g2', 'd2'), ('g2', 'd1'), ('g4', 'd3'), ('g6', 'd5'), ('g4', 'd4')]:
    edge(G[a], D[b], CGD, lw=0.9)
edge(G['g5'], D['d3'], SRMA, lw=0.9, ls=(0, (2, 1.4)))
txt(G['g5'][0] - 1.5, G['g5'][1] - 4.2, 'query pair ?', fs=4.8, c=SRMA, w='bold')
for p in G.values(): gnode(*p)
for p in D.values(): dnode(*p)
txt(gx + 6, 171.5, 'genes  $x_g$ = ProtT5', fs=4.9, c=GENE, w='bold'); txt(gx + 30, 171.5, 'diseases  $x_d$ = BioBERT', fs=4.9, c=DIS, w='bold')
txt(gx + 18, 121.6, 'test pairs are never in the message-passing graph', fs=4.5, c=GREY)

# ───────────────────────── b. encoder–decoder ─────────────────────────
bx = 104
letter(bx, 174.5, 'b', 'Two-pathway encoder–decoder')
box(bx, 158.5, 17, 11, fc='#ececec'); txt(bx + 8.5, 164, 'typed projection\nstandardise →\nlinear → LN', fs=4.6)
box(bx + 21, 162, 20, 7.5, fc='#e4e4e4'); txt(bx + 31, 165.75, 'semantic pathway\nMLP → $s$ (no graph)', fs=4.7)
box(bx + 45, 162, 16, 7.5, fc='#e4e4e4'); txt(bx + 53, 165.75, '$D_{sem}(s_g,s_d)$', fs=5.0)
arrow(bx + 17, 165.5, bx + 21, 165.75, lw=0.5, ms=4); arrow(bx + 41, 165.75, bx + 45, 165.75, lw=0.5, ms=4)
box(bx + 21, 126, 20, 33, fc='#f7eee9', ec=SRMA, lw=0.6)
txt(bx + 31, 156.3, 'relational pathway', fs=5.0, w='bold')
for i, yy in enumerate([149.6, 142.4, 135.2]):
    box(bx + 22.5, yy - 2.8, 17, 5.6, fc='white', ec=SRMA, lw=0.5); txt(bx + 31, yy, f'relational layer {i + 1}', fs=4.6)
txt(bx + 31, 128.6, 'jumping knowledge → $z$', fs=4.6)
arrow(bx + 15, 158.5, bx + 21, 152, lw=0.5, ms=4)
box(bx + 45, 145, 16, 11, fc='#f7eee9', ec=SRMA, lw=0.5)
txt(bx + 53, 150.5, '$D_{res}([z;s]_g,[z;s]_d)$\noutput layer\ninitialised at 0', fs=4.4)
arrow(bx + 41, 142, bx + 45, 148, lw=0.5, ms=4)
arrow(bx + 40, 162, bx + 46, 156.2, lw=0.45, ms=3.5, ls=(0, (2, 1.2)), c=GREY)
txt(bx + 46.5, 159.2, '$s$', fs=4.6, c=GREY)
ax.add_patch(Circle((bx + 68, 155.5), 2.3, fc='white', ec=INK, lw=0.6, zorder=5)); txt(bx + 68, 155.6, '+', fs=7)
arrow(bx + 61, 165.75, bx + 67.3, 157.8, lw=0.5, ms=4, cs='arc3,rad=-0.3')
arrow(bx + 61, 150.5, bx + 66.6, 154.0, lw=0.5, ms=4)
box(bx + 58, 128.5, 19, 10.5, fc='#1b1b1b')
txt(bx + 67.5, 133.75, 'score $f(g,d)$\nresidual refinement\nof the graph-free score', fs=4.5, c='white')
arrow(bx + 68, 153.2, bx + 68, 139.1, lw=0.5, ms=4)
box(bx, 126, 17, 29, fc='white', ec=GREY, lw=0.4, ls=(0, (2, 1)))
txt(bx + 8.5, 153.0, 'one relational layer', fs=4.5, c=GREY, style='italic')
for j, (c, lab) in enumerate([(CPPI, '$m_{GG}$'), (CDD, '$m_{DD}$'), (CGD, '$m_{GD}$')]):
    yy = 148.6 - 4.5 * j
    box(bx + 1.2, yy - 1.6, 7, 3.2, fc=mpl.colors.to_rgba(c, 0.3), ec=c, lw=0.4); txt(bx + 4.7, yy, lab, fs=4.7)
    arrow(bx + 8.3, yy, bx + 10.3, 144.1, lw=0.4, ms=3)
box(bx + 10.4, 141.4, 6, 5.4, fc='#fbe3dc', ec=SRMA, lw=0.4); txt(bx + 13.4, 144.1, 'gate\n$\\alpha_{v,r}$', fs=4.2)
txt(bx + 8.5, 135.6, '$h\'_v=\\mathrm{LN}(W_s h_v+h_v$\n$+\\sum_r \\alpha_{v,r} m_r(v))$', fs=4.3)
txt(bx + 8.5, 129.6, '$m_r$ exchangeable\n(panel c)', fs=4.3, c=SRMA)
ax.plot([bx + 17, bx + 22.5], [140, 142.4], color=GREY, lw=0.4, ls=(0, (2, 1)), zorder=2)
box(bx, 112.5, 34, 10.5, fc='#f3e6dc')
txt(bx + 17, 117.75, 'cold-start simulation (training):\neach epoch hide the GD edges of a\nrandom 30% of genes and of diseases', fs=4.5)
mx = bx + 38
for (a, b) in [((0, 6.5), (8, 7.5)), ((0, 2.5), (8, 3.5)), ((0, 6.5), (8, 3.5))]:
    edge((mx + a[0], 112.5 + a[1]), (mx + b[0], 112.5 + b[1]), CGD, lw=0.8)
edge((mx, 115), (mx + 8, 120), '#d9d9d9', lw=0.8, ls=(0, (1.5, 1.2)))
gnode(mx, 119, r=1.2); gnode(mx, 115, r=1.2, c='#bcbcbc'); dnode(mx + 8, 120, r=1.3); dnode(mx + 8, 116, r=1.3)
edge((mx, 115), (mx - 2.5, 113.2), CPPI, lw=0.8)
txt(mx + 4, 110.6, 'masked gene keeps its PPI', fs=4.1, c=GREY)
box(bx + 52, 112.5, 25, 10.5, fc='white', ec=INK, lw=0.5)
txt(bx + 64.5, 117.75, 'ensemble: mean probability\nof GCN, GATv2, SRMA, SRGA', fs=4.5)
arrow(bx + 67.5, 128.5, bx + 67.5, 123.1, lw=0.5, ms=4)

# ───────────────────────── c. message functions ─────────────────────────
letter(1, 105, 'c', 'Exchangeable message functions for relation $r$ at node $v$')
cw = 44.5
titles = [('GCN', GCN, 'degree-normalised sum'), ('GATv2', GAT, 'dynamic attention'),
          ('SRMA (new)', SRMA, 'support-routed multi-aggregator'), ('SRGA (new)', SRGA, 'support-gated SRMA + attention')]
nb = [(-12, 7), (-13, -1), (-11, -8)]
for k, (t, c, sub) in enumerate(titles):
    x0 = 2 + k * (cw + 1.0); y0 = 58
    box(x0, y0, cw, 43, fc=mpl.colors.to_rgba(c, 0.07), ec=c, lw=0.6)
    txt(x0 + 2, 98.2, t, fs=6, ha='left', c=c, w='bold'); txt(x0 + 2, 94.6, sub, fs=4.8, ha='left', c=GREY)
    vx, vy = x0 + 18, 80
    if k in (0, 1):
        ws = [1.0, 1.0, 1.0] if k == 0 else [2.2, 0.6, 1.3]
        for (dx, dy), wv in zip(nb, ws):
            edge((vx + dx, vy + dy), (vx, vy), c, lw=0.6 * wv + 0.3)
            gnode(vx + dx, vy + dy, r=1.4, c='#9aaecb')
        gnode(vx, vy, r=2.0, c=GENE)
        txt(vx + 3.0, vy + 2.3, '$v$', fs=5.5)
        if k == 0:
            txt(vx + 6, vy + 6, '$\\hat a_{vu}=(d_v d_u)^{-1/2}$', fs=5.0, ha='left')
            txt(vx + 6, vy - 1, 'edge weights set by\nnode degrees,\nnot learned', fs=4.6, ha='left', c=GREY)
            txt(x0 + cw / 2, 63.5, '$m_r(v)=\\sum_u \\hat a_{vu} W_r h_u$', fs=5.2)
        else:
            for (dx, dy), lab in zip(nb, ['0.6', '0.1', '0.3']):
                txt(vx + dx * 0.5 + 0.2, vy + dy * 0.5 + 1.8, lab, fs=4.2, c=c)
            txt(vx + 6, vy + 5, 'weights relative to\nother neighbours;\nsum to 1 for 1 or 100', fs=4.6, ha='left', c=GREY)
            txt(x0 + cw / 2, 63.5, '$\\beta_{vu}=\\mathrm{softmax}_u(a_r^\\top \\sigma(W_r h_u+W\'_r h_v))$', fs=4.8)
    elif k == 2:
        # neighbours -> four statistics -> A -> message ; support d
        for (dx, dy) in nb:
            edge((x0 + 9 + dx * 0.4, 80 + dy), (x0 + 11.5, 80), c, lw=0.6)
            gnode(x0 + 9 + dx * 0.4 - 0.5, 80 + dy, r=1.3, c='#9aaecb')
        stats = ['mean', 'max', 'std', '$\\sigma_{v,r}\\cdot$mean']
        for i, s in enumerate(stats):
            yy = 88 - 5.0 * i
            box(x0 + 14, yy - 1.8, 12.5, 3.6, fc='white', ec=c, lw=0.45)
            txt(x0 + 20.25, yy, s, fs=4.6)
            arrow(x0 + 11.8, 80, x0 + 13.9, yy, lw=0.35, ms=2.8)
            arrow(x0 + 26.6, yy, x0 + 29.3, 80.5, lw=0.35, ms=2.8)
        box(x0 + 29.4, 77.3, 6.5, 6.4, fc='#fbe3dc', ec=c, lw=0.45); txt(x0 + 32.65, 80.5, '$A[\\cdot]$\n$+e_r$', fs=4.5)
        arrow(x0 + 36, 80.5, x0 + 38.5, 80.5, lw=0.4, ms=3); txt(x0 + 40.6, 80.5, '$m_r$', fs=5.2)
        txt(x0 + 2.5, 92.0, '$d_{v,r}$ = 3 neighbours', fs=4.5, ha='left', c=GREY)
        txt(x0 + cw / 2, 66.0, 'support $\\sigma_{v,r}=\\log(1+d_{v,r})/\\mathbb{E}[\\log(1+d)]$\nalso enters the relation gate $\\alpha_{v,r}$;  $m_r=0$ if $d_{v,r}=0$', fs=4.4)
        txt(x0 + cw / 2, 60.5, 'informative with 1–2 neighbours', fs=4.6, c=c, w='bold')
    else:
        box(x0 + 3, 81, 14, 6.5, fc='#fbe3dc', ec=SRMA, lw=0.45); txt(x0 + 10, 84.25, '$m_r^{SRMA}$', fs=5)
        box(x0 + 3, 71.5, 14, 6.5, fc=mpl.colors.to_rgba(GAT, 0.2), ec=GAT, lw=0.45); txt(x0 + 10, 74.75, '$m_r^{GATv2}$', fs=5)
        ax.add_patch(Circle((x0 + 26, 79.6), 3.0, fc='white', ec=c, lw=0.6, zorder=4)); txt(x0 + 26, 79.6, '$\\gamma$', fs=6)
        arrow(x0 + 17.2, 84.25, x0 + 23.3, 80.8, lw=0.4, ms=3); arrow(x0 + 17.2, 74.75, x0 + 23.3, 78.4, lw=0.4, ms=3)
        arrow(x0 + 29.1, 79.6, x0 + 33.5, 79.6, lw=0.4, ms=3); txt(x0 + 36.2, 79.6, '$m_r$', fs=5.2)
        txt(x0 + cw / 2, 66.0, '$m_r=\\gamma\\, m_r^{SRMA}+(1-\\gamma)\\, m_r^{GATv2}$\n$\\gamma_{v,r}=\\mathrm{sigmoid}(w_r\\log(1+d_{v,r})+b_r)$', fs=4.6)
        txt(x0 + cw / 2, 60.5, 'gate on node support', fs=4.6, c=c, w='bold')

# ───────────────────────── d. evaluation protocols ─────────────────────────
letter(1, 52, 'd', 'Leakage-controlled evaluation protocols')
rng = np.random.default_rng(3)
nG, nD = 9, 11
mask = rng.random((nG, nD)) < 0.42
pw = 25.0; ph = 20.5
prot = ['Random split', 'Unseen genes', 'Unseen diseases', 'Both unseen']
for k, name in enumerate(prot):
    x0 = 4 + k * 31.5; y0 = 22.5
    cw_, ch_ = pw / nD, ph / nG
    tg = set([1, 5, 7]); td = set([2, 6, 9])
    for i in range(nG):
        for j in range(nD):
            if not mask[i, j]:
                continue
            if name == 'Random split': role = 'test' if rng.random() < 0.2 else 'train'
            elif name == 'Unseen genes': role = 'test' if i in tg else 'train'
            elif name == 'Unseen diseases': role = 'test' if j in td else 'train'
            else:
                role = 'test' if (i in tg and j in td) else ('drop' if (i in tg) != (j in td) else 'train')
            fc = {'train': CGD, 'test': '#1b1b1b', 'drop': '#e6e6e6'}[role]
            ax.add_patch(Rectangle((x0 + j * cw_, y0 + (nG - 1 - i) * ch_), cw_ * 0.86, ch_ * 0.86, fc=fc, lw=0, zorder=3))
    ax.add_patch(Rectangle((x0 - 0.4, y0 - 0.4), pw + 0.6, ph + 0.6, fc='none', ec=GREY, lw=0.4, zorder=2))
    txt(x0 + pw / 2, y0 + ph + 3.2, name, fs=5.4, w='bold')
    txt(x0 - 1.6, y0 + ph / 2, 'genes', fs=4.4, rotation=90, c=GENE)
    txt(x0 + pw / 2, y0 - 2.4, 'diseases', fs=4.4, c=DIS)
    if name == 'Unseen genes':
        txt(x0 + pw / 2, y0 - 5.3, 'UniRef50-cluster-disjoint genes', fs=4.3, c=GREY)
# time-based
x0 = 4 + 4 * 31.5 + 1
txt(x0 + 23, 22.5 + ph + 3.2, 'Time-based split (Graph 4)', fs=5.4, w='bold')
yrs = [(1995, 2014, CGD, 'train ≤2014'), (2015, 2016, '#c9c9c9', 'val'), (2017, 2019, '#1b1b1b', 'test 2017–19')]
sx = lambda yv: x0 + (yv - 1995) / (2020 - 1995) * 46
for a, b, c, lab in yrs:
    ax.add_patch(Rectangle((sx(a), 32), sx(b + 1) - sx(a), 5, fc=c, lw=0, zorder=3))
txt((sx(1995) + sx(2015)) / 2, 34.5, 'train ≤2014', fs=4.6, c='white')
txt((sx(2015) + sx(2017)) / 2, 39.2, 'val', fs=4.4)
txt((sx(2017) + sx(2020)) / 2, 39.2, 'test', fs=4.4)
for yv in [1995, 2005, 2015, 2020]:
    ax.plot([sx(yv)] * 2, [31.2, 32], color=GREY, lw=0.4); txt(sx(yv), 29.6, str(yv), fs=4.4, c=GREY)
txt(x0 + 23, 24.8, 'year of first report of each association;\nPPI restricted to ≤2014', fs=4.4, c=GREY)
# legend for matrices
for i, (c, lab) in enumerate([(CGD, 'training association'), ('#1b1b1b', 'test association'), ('#e6e6e6', 'discarded (crosses partitions)')]):
    ax.add_patch(Rectangle((4 + i * 38, 10.4), 2.4, 2.4, fc=c, lw=0, zorder=3)); txt(7.4 + i * 38, 11.6, lab, fs=4.8, ha='left')
txt(124, 11.6, 'Negatives: permuted endpoints of positives (degree-matched)', fs=4.6, ha='left', c=GREY)

fig.savefig('figs/Fig1_schematic.png', dpi=600); fig.savefig('figs/Fig1_schematic.pdf')
print('saved')
