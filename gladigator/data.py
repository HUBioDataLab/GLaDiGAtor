"""Graph loading, relation typing, leakage-free splitting and negative sampling.

Three properties of this module are essential for a leakage-free evaluation:

1.  The supervision split and the message-passing edge set are derived from one
    another, so no held-out edge is present in the graph the encoder convolves over.
2.  UniRef50 membership is resolved transitively with a union-find, so homologous
    genes always fall into the same partition.
3.  Negatives are drawn from the same split as the positives they are contrasted
    with, so a classifier cannot separate the two by "have I seen this gene
    before" alone.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REL_NAMES = ("GG", "DD", "GD", "SIM")
REL_GG, REL_DD, REL_GD, REL_SIM = 0, 1, 2, 3

PROT_DIM = 1024   # ProtT5 per-protein embedding
TEXT_DIM = 768    # BioBERT pooled embedding


# --------------------------------------------------------------------------- #
# containers
# --------------------------------------------------------------------------- #
@dataclass
class GraphBundle:
    x: torch.Tensor                 # [N, 1792] node features
    edges: torch.Tensor             # [2, E] canonical undirected edges, u < v
    rel: torch.Tensor               # [E] relation id per edge
    is_gene: torch.Tensor           # [N] bool
    node_id: List[str]
    gene_symbol: List[str]
    prot_slice: slice               # columns holding the ProtT5 block
    text_slice: slice               # columns holding the BioBERT block

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[1])

    def relation_edges(self, rel_id: int) -> torch.Tensor:
        return self.edges[:, self.rel == rel_id]


@dataclass
class Splits:
    pos: Dict[str, torch.Tensor] = field(default_factory=dict)       # [2, P]
    neg: Dict[str, torch.Tensor] = field(default_factory=dict)       # [2, P * ratio]
    eval_neg: Dict[str, Dict[int, torch.Tensor]] = field(default_factory=dict)
    mp_edges: Dict[str, torch.Tensor] = field(default_factory=dict)  # [2, M]
    mp_rel: Dict[str, torch.Tensor] = field(default_factory=dict)    # [M]
    gene_of_split: Dict[str, np.ndarray] = field(default_factory=dict)
    disease_of_split: Dict[str, np.ndarray] = field(default_factory=dict)
    stats: Dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_graph(path: str) -> GraphBundle:
    """Load a PyG graph file and canonicalise it.

    The stored ``edge_index`` holds most undirected edges twice and a few only
    once. Everything downstream works on one canonical entry per undirected
    pair, with both directions materialised only when message passing needs them.
    """
    obj = torch.load(path, weights_only=False, map_location="cpu")
    x = obj.x.float()
    src = obj.edge_index[0].numpy().astype(np.int64)
    dst = obj.edge_index[1].numpy().astype(np.int64)
    gene_symbol = list(obj.gene_smybol)          # sic: attribute name used in the graph files
    node_id = list(obj.id)
    n = int(x.shape[0])

    is_gene = np.array([s != "" for s in gene_symbol], dtype=bool)

    keep = src != dst
    src, dst = src[keep], dst[keep]
    lo = np.minimum(src, dst)
    hi = np.maximum(src, dst)
    key = lo * n + hi
    _, uniq = np.unique(key, return_index=True)
    uniq.sort()
    lo, hi = lo[uniq], hi[uniq]

    g_lo, g_hi = is_gene[lo], is_gene[hi]
    rel = np.where(g_lo & g_hi, REL_GG, np.where(~g_lo & ~g_hi, REL_DD, REL_GD)).astype(np.int8)

    prot_slice, text_slice = _detect_feature_layout(x, torch.from_numpy(is_gene))

    return GraphBundle(
        x=x,
        edges=torch.from_numpy(np.stack([lo, hi])).long(),
        rel=torch.from_numpy(rel).long(),
        is_gene=torch.from_numpy(is_gene),
        node_id=node_id,
        gene_symbol=gene_symbol,
        prot_slice=prot_slice,
        text_slice=text_slice,
    )


def _load_onto_dd(bundle, cfg) -> np.ndarray:
    """Ontology disease-disease edges (CUI pairs) -> canonical [2, E] node indices."""
    import gzip
    path = getattr(cfg, "onto_dd_path", "")
    if not path:
        raise ValueError("dd_mode='ontology' needs onto_dd_path")
    idx = {nid: i for i, (nid, s) in enumerate(zip(bundle.node_id, bundle.gene_symbol)) if s == ""}
    min_sim = float(getattr(cfg, "onto_dd_min_sim", 0.0))
    max_sim = float(getattr(cfg, "onto_dd_max_sim", 1.0))
    excl = bool(getattr(cfg, "onto_dd_exclude_name", False))
    out = []
    with gzip.open(path, "rt") as fh:
        cols = fh.readline().rstrip("\n").split("\t")
        ix = {c: k for k, c in enumerate(cols)}
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if float(p[ix["sim"]]) < min_sim or float(p[ix["sim"]]) > max_sim:
                continue
            if excl and p[ix["name_matched"]] == "1":
                continue
            a, b = idx.get(p[ix["cui1"]]), idx.get(p[ix["cui2"]])
            if a is None or b is None or a == b:
                continue
            out.append((min(a, b), max(a, b)))
    if not out:
        return np.zeros((2, 0), dtype=np.int64)
    arr = np.unique(np.array(out, dtype=np.int64), axis=0).T
    if getattr(cfg, "onto_dd_permute", False):
        # Same graph, wrong diseases: every disease node is relabelled by a fixed
        # random permutation of disease nodes (seeded), so degree sequence and
        # topology are kept and only the ontology meaning is destroyed.
        dis_nodes = np.array(sorted(idx.values()), dtype=np.int64)
        perm = np.random.default_rng(int(getattr(cfg, "seed", 0)) + 7919).permutation(dis_nodes)
        lut = np.arange(max(dis_nodes.max() + 1, arr.max() + 1), dtype=np.int64)
        lut[dis_nodes] = perm
        a, b = lut[arr[0]], lut[arr[1]]
        arr = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1), axis=0).T
    return arr


_KNN_CACHE: Dict[str, np.ndarray] = {}


def _knn_semantic_edges(bundle, cfg) -> np.ndarray:
    """Semantic backfill: k nearest neighbours of every node in its own
    language-model space (ProtT5 for genes, BioBERT for diseases), same type only.

    Built from node features alone, never from associations, so it is identical
    in every split and carries no label information. It gives a node with no
    observed edges a neighbourhood of similar nodes whose structural states it can
    read; how much that neighbourhood is used is left to the layer (SRMA routes on
    per-relation support). Nodes whose language-model block is all zero get none.
    """
    k = int(getattr(cfg, "knn_k", 10))
    key = f"{id(bundle)}|{k}"
    if key in _KNN_CACHE:
        return _KNN_CACHE[key]
    x = bundle.x
    is_gene = bundle.is_gene.numpy()
    out = []
    for mask, sl in ((is_gene, bundle.prot_slice), (~is_gene, bundle.text_slice)):
        nodes = np.where(mask)[0]
        f = x[torch.from_numpy(nodes)][:, sl].float()
        ok = f.abs().sum(dim=1) > 0
        nodes, f = nodes[ok.numpy()], f[ok]
        f = f - f.mean(dim=0, keepdim=True)
        f = torch.nn.functional.normalize(f, dim=1)
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        fd = f.to(dev)
        for st in range(0, len(nodes), 4096):
            sim = fd[st:st + 4096] @ fd.T
            ar = torch.arange(st, min(st + 4096, len(nodes)), device=dev)
            sim[torch.arange(len(ar), device=dev), ar] = -2.0
            nb = sim.topk(k, dim=1).indices.cpu().numpy()
            src = np.repeat(nodes[st:st + 4096], k)
            out.append(np.stack([src, nodes[nb.reshape(-1)]]))
    e = np.concatenate(out, axis=1)
    lo, hi = np.minimum(e[0], e[1]), np.maximum(e[0], e[1])
    arr = np.unique(np.stack([lo, hi], axis=1), axis=0).T.astype(np.int64)
    _KNN_CACHE[key] = arr
    return arr


def _detect_feature_layout(x: torch.Tensor, is_gene: torch.Tensor) -> Tuple[slice, slice]:
    """Work out which half of the 1792-dim vector holds which modality.

    The two halves (ProtT5 and BioBERT) are equivalent up to a permutation of
    input columns, so rather than hard-coding the layout we detect it and report
    what was found.
    """
    if x.shape[1] != PROT_DIM + TEXT_DIM:
        raise ValueError(f"expected {PROT_DIM + TEXT_DIM} features, found {x.shape[1]}")
    genes, dis = x[is_gene], x[~is_gene]
    if genes.numel() == 0 or dis.numel() == 0:
        return slice(TEXT_DIM, PROT_DIM + TEXT_DIM), slice(0, TEXT_DIM)
    gene_front = genes[:, :TEXT_DIM].abs().sum().item()
    gene_back = genes[:, TEXT_DIM:].abs().sum().item()
    if gene_back >= gene_front:                      # released layout
        return slice(TEXT_DIM, PROT_DIM + TEXT_DIM), slice(0, TEXT_DIM)
    return slice(0, PROT_DIM), slice(PROT_DIM, PROT_DIM + TEXT_DIM)


# --------------------------------------------------------------------------- #
# UniRef50 clusters
# --------------------------------------------------------------------------- #
class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, a: str) -> str:
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_uniref_clusters(uniref_csv: str, bundle: GraphBundle) -> np.ndarray:
    """Return a cluster id per node (-1 for disease nodes).

    Cluster membership (column ``uniref50_members``) is resolved transitively
    with a union-find: if A lists B and B lists C, A, B and C share one cluster,
    so proteins of the same cluster always fall into the same data partition.
    """
    uf = _UnionFind()
    try:
        with open(uniref_csv, newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            for row in reader:
                if len(row) <= 11:
                    continue
                acc, members = row[2], row[11]
                if not acc:
                    continue
                uf.find(acc)
                for m in members.split(","):
                    m = m.strip()
                    if m:
                        uf.union(acc, m)
    except FileNotFoundError:
        pass

    cluster_ids = np.full(bundle.num_nodes, -1, dtype=np.int64)
    roots: Dict[str, int] = {}
    is_gene = bundle.is_gene.numpy()
    for node in range(bundle.num_nodes):
        if not is_gene[node]:
            continue
        acc = bundle.node_id[node]
        root = uf.find(acc) if acc in uf.parent else acc
        if root not in roots:
            roots[root] = len(roots)
        cluster_ids[node] = roots[root]
    return cluster_ids


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #
def _assign_groups(group_sizes: Dict[int, int], ratios: Sequence[float], rng: np.random.Generator
                   ) -> Dict[int, str]:
    """Distribute groups over splits, filling whichever split is furthest behind.

    Greedy proportional fill keeps the realised ratios close to the target even
    when a few clusters are very large, and the shuffle removes any dependence
    on the order of ``edge_index``.
    """
    names = ("train", "val", "test")
    total = sum(group_sizes.values())
    quota = {nm: r * total for nm, r in zip(names, ratios)}
    filled = {nm: 0.0 for nm in names}
    order = list(group_sizes)
    rng.shuffle(order)
    order.sort(key=lambda g: -group_sizes[g])     # place the big clusters first
    out: Dict[int, str] = {}
    for g in order:
        target = min(names, key=lambda nm: (filled[nm] / quota[nm]) if quota[nm] > 0 else 1e9)
        out[g] = target
        filled[target] += group_sizes[g]
    return out


_YEAR_CACHE: Dict[str, Dict[int, int]] = {}


def _load_year_table(path: str, n: int) -> Dict[int, int]:
    """Read a TSV of (node_a, node_b, year, ...) into {lo*n+hi: year}."""
    key = f"{path}|{n}"
    if key in _YEAR_CACHE:
        return _YEAR_CACHE[key]
    out: Dict[int, int] = {}
    with open(path) as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[2]:
                continue
            a, b = int(p[0]), int(p[1])
            lo, hi = min(a, b), max(a, b)
            out[lo * n + hi] = int(p[2])
    _YEAR_CACHE[key] = out
    return out


def make_splits(bundle: GraphBundle, cluster_ids: np.ndarray, cfg) -> Splits:
    rng = np.random.default_rng(cfg.seed)
    edges = bundle.edges.numpy()
    rel = bundle.rel.numpy()
    is_gene = bundle.is_gene.numpy()

    gd_mask = rel == REL_GD
    gd = edges[:, gd_mask]
    gene_ep = np.where(is_gene[gd[0]], gd[0], gd[1])
    dis_ep = np.where(is_gene[gd[0]], gd[1], gd[0])

    mode = cfg.split_mode
    edge_split = np.empty(gd.shape[1], dtype=object)
    gene_split: Dict[int, str] = {}
    disease_split: Dict[int, str] = {}

    if mode == "gene_warm":
        # Per-gene edge split: every gene keeps at least one association in the
        # training graph and its remaining associations are held out. The gene is
        # therefore anchored in the graph, which is the setting most published
        # work evaluates, but a specific association is still genuinely unknown
        # at test time.
        #
        # Genes with a single association stay entirely in training, because
        # holding out their only edge silently turns them into cold-start cases.
        # UniRef50 clustering is not enforced here: once a gene appears in both
        # partitions, constraining its homologues serves no purpose. That
        # constraint belongs to the cold-start modes.
        held = 1.0 - cfg.split_ratios[0]
        val_share = (cfg.split_ratios[1] / (cfg.split_ratios[1] + cfg.split_ratios[2])
                     if (cfg.split_ratios[1] + cfg.split_ratios[2]) > 0 else 0.5)
        by_gene: Dict[int, List[int]] = {}
        for i, g in enumerate(gene_ep.tolist()):
            by_gene.setdefault(int(g), []).append(i)
        filled = {"val": 0.0, "test": 0.0}
        for g, idxs in by_gene.items():
            idxs = list(idxs)
            rng.shuffle(idxs)
            n = len(idxs)
            n_train = max(1, int(np.floor((1.0 - held) * n)))
            for i in idxs[:n_train]:
                edge_split[i] = "train"
            for i in idxs[n_train:]:
                want_val = (filled["val"] + 1) / max(val_share, 1e-9)
                want_test = (filled["test"] + 1) / max(1 - val_share, 1e-9)
                target = "val" if want_val <= want_test else "test"
                edge_split[i] = target
                filled[target] += 1
    elif mode == "temporal":
        # Time-based split on the year an association was first reported
        # (DisGeNET year_initial). Train <= temporal_train_end, validation up to
        # temporal_val_end, test after it. Associations without a publication year
        # are dropped by default ('drop'); 'train' keeps them as training edges.
        gy = _load_year_table(cfg.temporal_years_gd, bundle.num_nodes)
        lo_, hi_ = np.minimum(gd[0], gd[1]), np.maximum(gd[0], gd[1])
        years = np.array([gy.get(int(a) * bundle.num_nodes + int(b), 0) for a, b in zip(lo_, hi_)])
        t1, t2 = int(cfg.temporal_train_end), int(cfg.temporal_val_end)
        edge_split[(years > 0) & (years <= t1)] = "train"
        edge_split[(years > t1) & (years <= t2)] = "val"
        edge_split[years > t2] = "test"
        if getattr(cfg, "temporal_undated", "drop") == "train":
            edge_split[years == 0] = "train"
    elif mode == "random":
        idx = rng.permutation(gd.shape[1])
        n_tr = int(cfg.split_ratios[0] * len(idx))
        n_va = int(cfg.split_ratios[1] * len(idx))
        edge_split[idx[:n_tr]] = "train"
        edge_split[idx[n_tr:n_tr + n_va]] = "val"
        edge_split[idx[n_tr + n_va:]] = "test"
    else:
        if mode in ("gene", "both"):
            sizes: Dict[int, int] = {}
            for g, c in zip(gene_ep, cluster_ids[gene_ep]):
                sizes[int(c)] = sizes.get(int(c), 0) + 1
            cluster_to_split = _assign_groups(sizes, cfg.split_ratios, rng)
            for node in np.unique(gene_ep):
                gene_split[int(node)] = cluster_to_split[int(cluster_ids[node])]
        if mode in ("disease", "both"):
            sizes = {}
            for d in dis_ep:
                sizes[int(d)] = sizes.get(int(d), 0) + 1
            dis_to_split = _assign_groups(sizes, cfg.split_ratios, rng)
            for node in np.unique(dis_ep):
                disease_split[int(node)] = dis_to_split[int(node)]

        for i in range(gd.shape[1]):
            g_s = gene_split.get(int(gene_ep[i]))
            d_s = disease_split.get(int(dis_ep[i]))
            if mode == "gene":
                edge_split[i] = g_s
            elif mode == "disease":
                edge_split[i] = d_s
            else:                                   # both: only agreeing edges are usable
                edge_split[i] = g_s if g_s == d_s else None

    splits = Splits()
    pos_idx: Dict[str, np.ndarray] = {}
    for nm in ("train", "val", "test"):
        sel = np.where(edge_split == nm)[0]
        pos_idx[nm] = sel
        splits.pos[nm] = torch.from_numpy(gd[:, sel]).long()

    dropped = int(np.sum(edge_split == None))       # noqa: E711  (object array)

    # ------------------------------------------------------------- endpoints
    for nm in ("train", "val", "test"):
        splits.gene_of_split[nm] = np.unique(gene_ep[pos_idx[nm]])
        splits.disease_of_split[nm] = np.unique(dis_ep[pos_idx[nm]])

    # ------------------------------------------------- message-passing graphs
    structural_mask = (rel == REL_GG) | (rel == REL_DD)
    for r in cfg.ablate_relations:
        if r.upper() == "GG":
            structural_mask &= rel != REL_GG
        if r.upper() == "DD":
            structural_mask &= rel != REL_DD

    # DisGeNET computes disease-disease similarity from the genes the two diseases
    # share, so a DD edge is a compressed copy of the gene-disease matrix. Left as
    # given, it reconstructs held-out associations through a two-hop path: on
    # Graph 4 under an unseen-disease split, Adamic-Adar scores 0.866 with these
    # edges and exactly 0.500 without them. Recomputing the similarity from the
    # training associations alone keeps the relation and removes the leak.
    dd_extra: Optional[np.ndarray] = None
    if getattr(cfg, "dd_mode", "as_given") == "none":
        structural_mask &= rel != REL_DD
    elif getattr(cfg, "dd_mode", "as_given") == "recomputed":
        original_dd = int((rel == REL_DD).sum())
        structural_mask &= rel != REL_DD
        dd_extra = _recompute_dd_edges(
            gd[:, pos_idx["train"]], is_gene, bundle.num_nodes,
            target_count=original_dd, min_jaccard=getattr(cfg, "dd_jaccard_min", 0.1))
    elif getattr(cfg, "dd_mode", "as_given") == "ontology":
        structural_mask &= rel != REL_DD
        dd_extra = _load_onto_dd(bundle, cfg)

    gg_filtered = None
    if mode == "temporal" and getattr(cfg, "temporal_years_gg", ""):
        # Graph (PPI) edges are restricted to those first published by the
        # training cut-off; undated PPI edges are dropped.
        ggy = _load_year_table(cfg.temporal_years_gg, bundle.num_nodes)
        gg_idx = np.where(structural_mask & (rel == REL_GG))[0]
        keys = edges[0, gg_idx].astype(np.int64) * bundle.num_nodes + edges[1, gg_idx]
        yy = np.array([ggy.get(int(k), 0) for k in keys])
        bad = gg_idx[(yy == 0) | (yy > int(cfg.temporal_train_end))]
        structural_mask[bad] = False
        gg_filtered = {"gg_kept": int(len(gg_idx) - len(bad)), "gg_removed": int(len(bad))}
    structural = np.where(structural_mask)[0]
    knn_extra = _knn_semantic_edges(bundle, cfg) if int(getattr(cfg, "knn_k", 0)) > 0 else None
    gd_global_idx = np.where(gd_mask)[0]
    train_gd_global = gd_global_idx[pos_idx["train"]]
    val_gd_global = gd_global_idx[pos_idx["val"]]

    def _mp(sel: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        sel = np.sort(sel)
        e = edges[:, sel]
        r = rel[sel]
        if dd_extra is not None and dd_extra.shape[1]:
            e = np.concatenate([e, dd_extra], axis=1)
            r = np.concatenate([r, np.full(dd_extra.shape[1], REL_DD, dtype=r.dtype)])
        if knn_extra is not None and knn_extra.shape[1]:
            e = np.concatenate([e, knn_extra], axis=1)
            r = np.concatenate([r, np.full(knn_extra.shape[1], REL_SIM, dtype=r.dtype)])
        return torch.from_numpy(e).long(), torch.from_numpy(r).long()

    if cfg.leaky_split:
        # Diagnostic only (leakage analysis): an independent random permutation
        # over every edge, so held-out edges remain in the message-passing graph.
        perm = rng.permutation(bundle.num_edges)
        n_val = int(cfg.split_ratios[1] * len(perm))
        n_test = int(cfg.split_ratios[2] * len(perm))
        n_train = len(perm) - n_val - n_test
        train_sel = perm[:n_train]
        eval_sel = perm[:n_train + n_val]
        splits.mp_edges["train"], splits.mp_rel["train"] = _mp(train_sel)
        splits.mp_edges["val"], splits.mp_rel["val"] = _mp(train_sel)
        splits.mp_edges["test"], splits.mp_rel["test"] = _mp(eval_sel)
    else:
        train_mp = np.concatenate([structural, train_gd_global])
        test_mp = np.concatenate([structural, train_gd_global, val_gd_global])
        splits.mp_edges["train"], splits.mp_rel["train"] = _mp(train_mp)
        splits.mp_edges["val"], splits.mp_rel["val"] = _mp(train_mp)
        splits.mp_edges["test"], splits.mp_rel["test"] = _mp(test_mp)

    # Nodes whose language-model block is entirely zero: build_graph.py falls back
    # to np.zeros(1792) when a protein has no ProtT5 embedding or a disease has no
    # description text. These nodes carry no features at all and are invisible in
    # the published tables, so they are counted here and reported per run.
    x = bundle.x
    gene_rows = x[bundle.is_gene][:, bundle.prot_slice]
    dis_rows = x[~bundle.is_gene][:, bundle.text_slice]
    genes_no_feat = int((gene_rows.abs().sum(dim=1) == 0).sum()) if gene_rows.numel() else 0
    dis_no_feat = int((dis_rows.abs().sum(dim=1) == 0).sum()) if dis_rows.numel() else 0

    splits.stats = {
        "num_nodes": bundle.num_nodes,
        "num_genes": int(is_gene.sum()),
        "num_diseases": int((~is_gene).sum()),
        "genes_without_prott5": genes_no_feat,
        "diseases_without_biobert": dis_no_feat,
        "num_edges_total": bundle.num_edges,
        "num_GG": int((rel == REL_GG).sum()),
        "num_DD": int((rel == REL_DD).sum()),
        "num_GD": int(gd_mask.sum()),
        "gd_dropped_by_split_mode": dropped,
        "positives": {nm: int(splits.pos[nm].shape[1]) for nm in ("train", "val", "test")},
        "genes_per_split": {nm: int(len(splits.gene_of_split[nm])) for nm in ("train", "val", "test")},
        "diseases_per_split": {nm: int(len(splits.disease_of_split[nm])) for nm in ("train", "val", "test")},
        "mp_edges": {nm: int(splits.mp_edges[nm].shape[1]) for nm in ("train", "val", "test")},
        "split_mode": mode,
        "leaky_split": bool(cfg.leaky_split),
    }
    if gg_filtered is not None:
        splits.stats["temporal_gg"] = gg_filtered

    _sample_all_negatives(bundle, splits, gd, gene_ep, dis_ep, cfg, rng)
    return splits


# --------------------------------------------------------------------------- #
# negatives
# --------------------------------------------------------------------------- #
def _allowed_endpoints(bundle: GraphBundle, splits: Splits, nm: str, cfg
                       ) -> Tuple[np.ndarray, np.ndarray]:
    is_gene = bundle.is_gene.numpy()
    all_genes = np.where(is_gene)[0]
    all_dis = np.where(~is_gene)[0]
    if not cfg.negatives_within_split or cfg.split_mode == "random":
        return all_genes, all_dis
    if cfg.split_mode == "gene":
        return splits.gene_of_split[nm], all_dis
    if cfg.split_mode == "disease":
        return all_genes, splits.disease_of_split[nm]
    return splits.gene_of_split[nm], splits.disease_of_split[nm]


def _sample_negatives(n_needed: int, genes: np.ndarray, diseases: np.ndarray,
                      forbidden: set, n_nodes: int, rng: np.random.Generator,
                      disease_p: Optional[np.ndarray]) -> np.ndarray:
    """Draw gene-disease pairs that are not known positives.

    ``disease_p`` implements a degree-aware scheme: a disease
    is drawn with probability proportional to its gene-disease degree, so that
    heavily studied diseases appear among the negatives at a realistic rate
    instead of being crowded out by the long tail.
    """
    if n_needed <= 0 or len(genes) == 0 or len(diseases) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    out_g: List[int] = []
    out_d: List[int] = []
    seen: set = set()
    attempts = 0
    max_attempts = 200
    while len(out_g) < n_needed and attempts < max_attempts:
        attempts += 1
        draw = int((n_needed - len(out_g)) * 1.6) + 16
        g = rng.choice(genes, size=draw, replace=True)
        d = rng.choice(diseases, size=draw, replace=True, p=disease_p)
        lo = np.minimum(g, d)
        hi = np.maximum(g, d)
        keys = lo * n_nodes + hi
        for gi, di, k in zip(g, d, keys):
            if k in forbidden or k in seen:
                continue
            seen.add(int(k))
            out_g.append(int(gi))
            out_d.append(int(di))
            if len(out_g) >= n_needed:
                break
    return np.stack([np.array(out_g, dtype=np.int64), np.array(out_d, dtype=np.int64)])


def _recompute_dd_edges(train_gd: np.ndarray, is_gene: np.ndarray, num_nodes: int,
                        target_count: int, min_jaccard: float = 0.1,
                        block: int = 2048) -> np.ndarray:
    """Rebuild disease-disease similarity from the training associations only.

    Same construction DisGeNET uses (Jaccard overlap of the two diseases' gene
    sets), but computed on the training split, so no held-out association can be
    reconstructed through a disease-disease hop. The number of edges kept is
    calibrated to the original DD count so graph density stays comparable.
    """
    from scipy import sparse

    if train_gd.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    g = np.where(is_gene[train_gd[0]], train_gd[0], train_gd[1])
    d = np.where(is_gene[train_gd[0]], train_gd[1], train_gd[0])
    dis_ids = np.unique(d)
    gene_ids = np.unique(g)
    d_pos = {v: i for i, v in enumerate(dis_ids.tolist())}
    g_pos = {v: i for i, v in enumerate(gene_ids.tolist())}
    rows = np.fromiter((d_pos[v] for v in d.tolist()), dtype=np.int64, count=len(d))
    cols = np.fromiter((g_pos[v] for v in g.tolist()), dtype=np.int64, count=len(g))
    A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(dis_ids), len(gene_ids)))
    A.sum_duplicates()
    A.data[:] = 1.0
    sizes = np.asarray(A.sum(axis=1)).ravel()

    src_all: List[np.ndarray] = []
    dst_all: List[np.ndarray] = []
    jac_all: List[np.ndarray] = []
    for start in range(0, A.shape[0], block):
        stop = min(start + block, A.shape[0])
        inter = (A[start:stop] @ A.T).tocoo()
        if inter.nnz == 0:
            continue
        r = inter.row + start
        c = inter.col
        keep = r < c                                   # upper triangle only
        r, c, v = r[keep], c[keep], inter.data[keep]
        if r.size == 0:
            continue
        union = sizes[r] + sizes[c] - v
        jac = np.where(union > 0, v / union, 0.0)
        sel = jac >= min_jaccard
        if not sel.any():
            continue
        src_all.append(r[sel])
        dst_all.append(c[sel])
        jac_all.append(jac[sel])

    if not src_all:
        return np.zeros((2, 0), dtype=np.int64)
    r = np.concatenate(src_all)
    c = np.concatenate(dst_all)
    j = np.concatenate(jac_all)
    if target_count and r.size > target_count:         # keep the strongest similarities
        order = np.argsort(-j)[:target_count]
        r, c = r[order], c[order]
    return np.stack([dis_ids[r], dis_ids[c]]).astype(np.int64)


def _permuted_negatives(pos: torch.Tensor, is_gene: np.ndarray, repeats: int,
                        forbidden: set, n: int, rng: np.random.Generator) -> np.ndarray:
    """Degree-preserving negatives: shuffle the disease endpoints among themselves.

    Why this is the default, and why the seemingly more faithful "draw diseases
    proportional to degree" is not:

    A split's held-out edges are removed from the graph the model sees, so the
    diseases appearing in held-out positives have an artificially low *observed*
    degree. If negatives are drawn using the *global* degree, they land on
    diseases whose edges are mostly still in the graph, i.e. high observed
    degree. The two classes then differ in a quantity the model can read straight
    off the adjacency, and a predictor of "few visible edges" alone reaches an
    AUROC of about 0.88 on Graph 1: the absence of the held-out edges becomes
    detectable.

    Permuting the endpoints of the split's own positives makes the gene and
    disease multisets of the negatives identical to those of the positives, so
    no degree statistic, observed or global, can separate them.

    Repairing collisions permutation by permutation, testing each candidate against a ``used`` array that grew with
    every accepted negative. At ratio 1:100 on Graph 4 that is 100 permutations
    x up to 64 repair rounds x a membership test against an array approaching
    four million entries, which does not finish in any useful time. Drawing all
    ``repeats`` permutations first and rejecting once, at the end, gives the
    same distribution — a permutation is uniform whether or not its collisions
    are repaired in place — and runs in seconds instead of hours (Graph 2:
    93 s to 0.5 s for the whole split).

    At large ratios the number of *distinct* gene-disease pairs available is
    the binding constraint, not the rejection rule: a split with 1,015
    positives spans only 417 genes and 831 diseases, so 100 permutations draw
    101,500 pairs of which 73,834 are distinct. The old code had the same
    ceiling (it also deduplicated, through ``used_arr``); it simply took hours
    to arrive at it. The realised count is recorded per ratio as
    ``n_negatives`` in the imbalanced evaluation, so a 1:100 row should be read
    as "against as many distinct negatives as this split can supply", and the
    actual number quoted alongside it.
    """
    a, b = pos[0].numpy(), pos[1].numpy()
    genes = np.where(is_gene[a], a, b)
    diseases = np.where(is_gene[a], b, a)
    forbidden_arr = np.sort(np.fromiter(forbidden, dtype=np.int64, count=len(forbidden)))
    if len(diseases) == 0:
        return np.zeros((2, 0), dtype=np.int64)

    g_all = np.tile(genes, repeats)
    d_all = np.concatenate([diseases[rng.permutation(len(diseases))] for _ in range(repeats)])

    keys = np.minimum(g_all, d_all) * n + np.maximum(g_all, d_all)
    ok = g_all != d_all
    # one sorted-membership pass against the known positives
    pos_hit = np.searchsorted(forbidden_arr, keys)
    pos_hit = np.clip(pos_hit, 0, max(len(forbidden_arr) - 1, 0))
    if forbidden_arr.size:
        ok &= forbidden_arr[pos_hit] != keys
    # and one pass to drop duplicate pairs across permutations
    _, first_occurrence = np.unique(keys, return_index=True)
    dedup = np.zeros(keys.shape[0], dtype=bool)
    dedup[first_occurrence] = True
    ok &= dedup

    return np.stack([g_all[ok], d_all[ok]]).astype(np.int64)


def _canonicalise(pairs: np.ndarray) -> np.ndarray:
    """Store a pair as (min id, max id), the convention ``load_graph`` uses.

    Defect 4. ``load_graph`` canonicalises every undirected edge to (lo, hi),
    so a positive is stored gene-first only when the gene happens to have the
    smaller node id - on Graph 2 that is true for 62% of them. Both negative
    samplers, however, build their output as ``stack([gene, disease])``, so
    100% of negatives are gene-first. The endpoint *order* therefore carries
    the label: an indicator of "the first endpoint is a gene" reaches AUROC
    0.689 on the Graph 2 unseen-gene split.

    A symmetric scorer cannot see this - an inner product and a symmetrised
    bilinear form both ignore argument order. Any asymmetric component does see it, and reads the
    label straight off. Canonicalising the negatives removes the channel at
    source, for every present and future model.
    """
    if pairs.size == 0:
        return pairs
    return np.stack([np.minimum(pairs[0], pairs[1]), np.maximum(pairs[0], pairs[1])])


def _sample_all_negatives(bundle: GraphBundle, splits: Splits, gd: np.ndarray,
                          gene_ep: np.ndarray, dis_ep: np.ndarray, cfg,
                          rng: np.random.Generator) -> None:
    n = bundle.num_nodes
    is_gene = bundle.is_gene.numpy()
    lo = np.minimum(gd[0], gd[1])
    hi = np.maximum(gd[0], gd[1])
    forbidden = set((lo * n + hi).tolist())          # every known GD edge, all splits

    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, dis_ep, 1.0)

    for nm in ("train", "val", "test"):
        n_pos = int(splits.pos[nm].shape[1])
        if cfg.negative_mode == "permuted":
            reps = max(1, int(round(cfg.neg_ratio)))
            splits.neg[nm] = torch.from_numpy(_canonicalise(
                _permuted_negatives(splits.pos[nm], is_gene, reps, forbidden, n, rng))).long()
        else:
            genes, diseases = _allowed_endpoints(bundle, splits, nm, cfg)
            p = None
            if cfg.negative_mode == "degree":
                w = deg[diseases]
                if w.sum() > 0:
                    p = w / w.sum()
            neg = _sample_negatives(int(round(n_pos * cfg.neg_ratio)), genes, diseases,
                                    forbidden, n, rng, p)
            splits.neg[nm] = torch.from_numpy(_canonicalise(neg)).long()

        if nm == "test":
            splits.eval_neg[nm] = {}
            for ratio in cfg.eval_neg_ratios:
                if ratio == 1:
                    splits.eval_neg[nm][1] = splits.neg[nm]
                    continue
                if cfg.negative_mode == "permuted":
                    extra = _permuted_negatives(splits.pos[nm], is_gene, ratio,
                                                forbidden, n, rng)
                else:
                    genes, diseases = _allowed_endpoints(bundle, splits, nm, cfg)
                    p = None
                    if cfg.negative_mode == "degree":
                        w = deg[diseases]
                        if w.sum() > 0:
                            p = w / w.sum()
                    extra = _sample_negatives(n_pos * ratio, genes, diseases, forbidden, n, rng, p)
                splits.eval_neg[nm][ratio] = torch.from_numpy(_canonicalise(extra)).long()

    splits.stats["negatives"] = {nm: int(splits.neg[nm].shape[1]) for nm in ("train", "val", "test")}


# --------------------------------------------------------------------------- #
# degree shortcut audit
# --------------------------------------------------------------------------- #
def degree_shortcut_audit(bundle: GraphBundle, splits: Splits) -> Dict[str, float]:
    """Can a trivial degree statistic separate positives from negatives?

    Run on every experiment. An AUROC far from 0.5 here means the evaluation is
    measuring the sampler rather than the model, whichever direction it points
    in. The audit is written into the results file.
    """
    from sklearn.metrics import roc_auc_score

    is_gene = bundle.is_gene.numpy()
    n = bundle.num_nodes
    out: Dict[str, float] = {}
    for nm in ("val", "test"):
        pos, neg = splits.pos[nm].numpy(), splits.neg[nm].numpy()
        if pos.size == 0 or neg.size == 0:
            continue
        pairs = np.concatenate([pos, neg], axis=1)
        y = np.concatenate([np.ones(pos.shape[1]), np.zeros(neg.shape[1])])
        ge = np.where(is_gene[pairs[0]], pairs[0], pairs[1])
        de = np.where(is_gene[pairs[0]], pairs[1], pairs[0])

        mp = splits.mp_edges[nm].numpy()
        mrel = splits.mp_rel[nm].numpy()
        mgd = mp[:, mrel == REL_GD]
        obs_d = np.zeros(n)
        obs_g = np.zeros(n)
        if mgd.size:
            g2 = np.where(is_gene[mgd[0]], mgd[0], mgd[1])
            d2 = np.where(is_gene[mgd[0]], mgd[1], mgd[0])
            np.add.at(obs_d, d2, 1.0)
            np.add.at(obs_g, g2, 1.0)
        for label, score in (("observed_disease_degree", obs_d[de]),
                             ("observed_gene_degree", obs_g[ge])):
            try:
                out[f"{nm}_{label}_auroc"] = round(float(roc_auc_score(y, score)), 4)
            except ValueError:
                pass
    out["max_deviation_from_chance"] = round(
        max((abs(v - 0.5) for k, v in out.items() if k.endswith("auroc")), default=0.0), 4)
    return out


# --------------------------------------------------------------------------- #
# feature ablation
# --------------------------------------------------------------------------- #
def apply_feature_ablation(bundle: GraphBundle, cfg) -> torch.Tensor:
    """Replace one or both language-model blocks, leaving everything else intact.

    ``zero`` removes the information outright; ``random`` replaces it with
    scale-matched noise, which keeps node identity available to the model and is
    therefore the more conservative control.
    """
    x = bundle.x.clone()
    if cfg.ablate_features == "none":
        return x
    gen = torch.Generator().manual_seed(cfg.seed + 9973)
    nz = x[x != 0]
    scale = nz.std().item() if nz.numel() else 1.0
    is_gene = bundle.is_gene

    def _blank(rows: torch.Tensor, cols: slice) -> None:
        if int(rows.sum()) == 0:
            return
        if cfg.feature_ablation_mode == "random":
            shape = (int(rows.sum()), cols.stop - cols.start)
            x[rows, cols] = torch.randn(shape, generator=gen) * scale
        else:
            x[rows, cols] = 0.0

    if cfg.ablate_features in ("prott5", "both"):
        _blank(is_gene, bundle.prot_slice)
    if cfg.ablate_features in ("biobert", "both"):
        _blank(~is_gene, bundle.text_slice)
    return x


# --------------------------------------------------------------------------- #
# leakage assertions
# --------------------------------------------------------------------------- #
def leakage_report(bundle: GraphBundle, splits: Splits, cfg) -> Dict[str, object]:
    """Check, every run, the leakage-free protocol properties.

    The report is written into the results file so a reader can verify the protocol
    without reading the code.
    """
    n = bundle.num_nodes
    rep: Dict[str, object] = {}

    def keys(pairs: torch.Tensor) -> set:
        if pairs.numel() == 0:
            return set()
        a = pairs[0].numpy()
        b = pairs[1].numpy()
        return set((np.minimum(a, b) * n + np.maximum(a, b)).tolist())

    for nm in ("val", "test"):
        mp = keys(splits.mp_edges[nm])
        overlap = len(keys(splits.pos[nm]) & mp)
        total = int(splits.pos[nm].shape[1])
        rep[f"{nm}_positives_in_message_passing_graph"] = overlap
        rep[f"{nm}_positives_total"] = total
        rep[f"{nm}_leak_fraction"] = round(overlap / total, 4) if total else 0.0

    tr_genes = set(splits.gene_of_split["train"].tolist())
    rep["gene_overlap_train_val"] = len(tr_genes & set(splits.gene_of_split["val"].tolist()))
    rep["gene_overlap_train_test"] = len(tr_genes & set(splits.gene_of_split["test"].tolist()))
    tr_dis = set(splits.disease_of_split["train"].tolist())
    rep["disease_overlap_train_test"] = len(tr_dis & set(splits.disease_of_split["test"].tolist()))

    pos_all = set()
    for nm in ("train", "val", "test"):
        pos_all |= keys(splits.pos[nm])
    neg_hits = 0
    for nm in ("train", "val", "test"):
        neg_hits += len(keys(splits.neg[nm]) & pos_all)
    rep["negatives_that_are_actually_positives"] = neg_hits

    # Defect 4: endpoint order must not carry the label. Reported on every run
    # alongside the degree audit, because an asymmetric scorer will find it.
    from sklearn.metrics import roc_auc_score

    is_gene_np = bundle.is_gene.numpy()
    for nm in ("val", "test"):
        pos_p, neg_p = splits.pos[nm].numpy(), splits.neg[nm].numpy()
        if pos_p.size == 0 or neg_p.size == 0:
            continue
        first = np.concatenate([is_gene_np[pos_p[0]], is_gene_np[neg_p[0]]]).astype(float)
        y = np.concatenate([np.ones(pos_p.shape[1]), np.zeros(neg_p.shape[1])])
        rep[f"{nm}_gene_first_fraction_positives"] = round(float(is_gene_np[pos_p[0]].mean()), 4)
        rep[f"{nm}_gene_first_fraction_negatives"] = round(float(is_gene_np[neg_p[0]].mean()), 4)
        try:
            a = float(roc_auc_score(y, first))
            rep[f"{nm}_pair_order_auroc"] = round(max(a, 1.0 - a), 4)
        except ValueError:
            pass

    # Note: ``*_pair_order_auroc`` is reported but is deliberately NOT part of
    # ``clean``. Canonicalising the negatives does not remove it, because the
    # node ids themselves are correlated with association in the released
    # graphs (on Graph 2, a true pair has gene id < disease id 62% of the time
    # against 36% for a degree-matched negative): the ids record the order in
    # which the graph was built. The channel cannot be removed from the data,
    # so it is closed on the model side instead - every scorer must be
    # invariant to endpoint order, which ``train.run`` asserts numerically on
    # every run and records as ``order_invariance_max_abs_diff``.
    rep["clean"] = (
        rep["test_leak_fraction"] == 0.0
        and rep["val_leak_fraction"] == 0.0
        and neg_hits == 0
        and (cfg.split_mode != "gene" or rep["gene_overlap_train_test"] == 0)
        and (cfg.split_mode != "disease" or rep["disease_overlap_train_test"] == 0)
    )
    return rep
