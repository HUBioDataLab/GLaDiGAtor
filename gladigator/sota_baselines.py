"""Literature baselines re-implemented inside the corrected protocol.

SkipGNN (Huang et al., Sci. Rep. 2020), HOGCN (K.C. et al., IEEE/ACM TCBB 19:676-687,
2022) and ResMGCN (Yin, arXiv:2311.07632) are re-implemented layer-for-layer
from their public code (github.com/kexinhuang12345/SkipGNN, kckishan/HOGCN-LP,
Yonggie/ResMGCN), with their published default widths, dropout and learning
rates (the authors' recommended settings: SkipGNN README example, ResMGCN
best_param.sh for GDI, HOGCN parser defaults), so that they see exactly the splits, negatives, message/supervision edge
partition, early stopping and test pairs that GLaDiGAtor sees.

Two input settings (cfg.baseline_input):
  onehot : as published - the gene-disease training graph only, identity node
           features (a learnable embedding per node). Unseen nodes therefore
           have untrained embeddings: this is the method as designed.
  lm     : the same architecture given GLaDiGAtor's information - ProtT5 /
           BioBERT node features (per-modality standardised, zero-padded to one
           1792-d vector as in the graph files) and the homogenised graph of
           GG + ontology DD + training GD edges for the first-order operator.
           SkipGNN's skip graph is always the 2-hop graph of the GD edges (the
           2-hop closure of the PPI network is ~10^8-10^9 entries on Graphs 3-4).

Deviations from the published code, all needed for a fair protocol:
  * decoders are symmetrised, s(a,b) = (f(a,b) + f(b,a)) / 2. The published
    decoders concatenate [a, b] and are order-sensitive, and endpoint order is
    correlated with the label in these graph files (see data.py).
  * full-batch training with our optimiser, epoch budget and early stopping on
    validation AUROC instead of the original mini-batch loops.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REL_GD = 2


def _sp(ei, w, n):
    return torch.sparse_coo_tensor(ei, w, (n, n)).coalesce()


def _sym_norm(ei, n, self_loops):
    if self_loops:
        loop = torch.arange(n, device=ei.device)
        ei = torch.cat([ei, torch.stack([loop, loop])], 1)
    deg = torch.zeros(n, device=ei.device).index_add_(0, ei[0], torch.ones(ei.shape[1], device=ei.device))
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0
    return _sp(ei, dinv[ei[0]] * dinv[ei[1]], n)


def _skip_graph(ei, n):
    """SkipGNN skip graph: sign(A @ A) of the binary adjacency, sym-normalised."""
    A = _sp(ei, torch.ones(ei.shape[1], device=ei.device), n)
    A2 = torch.sparse.mm(A, A).coalesce()
    idx = A2.indices()
    return _sym_norm(idx, n, self_loops=False)


def _glorot_uniform(w):
    stdv = 1.0 / math.sqrt(w.size(1))
    w.data.uniform_(-stdv, stdv)


class GC(nn.Module):
    """GraphConvolution of the SkipGNN code: A (X W) + b."""

    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(i, o))
        self.bias = nn.Parameter(torch.empty(o))
        _glorot_uniform(self.weight)
        self.bias.data.uniform_(-1 / math.sqrt(o), 1 / math.sqrt(o))

    def forward(self, x, adj):
        return torch.sparse.mm(adj, x @ self.weight) + self.bias


class BaselineModel(nn.Module):
    def __init__(self, n_nodes: int, x_dim: int, is_gene: torch.Tensor, prot_slice, text_slice, cfg):
        super().__init__()
        self.kind = cfg.baseline
        self.input_kind = getattr(cfg, "baseline_input", "onehot")
        self.n = n_nodes
        self.register_buffer("is_gene", is_gene.clone())
        self.prot_slice, self.text_slice = prot_slice, text_slice
        if self.input_kind == "onehot":
            nfeat = None
        elif self.input_kind == "node2vec":
            nfeat = 128
            self.register_buffer("n2v", torch.zeros(n_nodes, 128))
        else:
            nfeat = x_dim
            self.register_buffer("mu", torch.zeros(x_dim))
            self.register_buffer("sd", torch.ones(x_dim))
        k = self.kind
        if k == "skipgnn":                       # README example: hidden1 64, hidden2 16, decode 512, lr 5e-4, dropout 0.5
            h1, h2, hd, self.dropout = 64, 16, 512, 0.5
            fi = nfeat if nfeat else h1
            self.o_gc1, self.o_gc2 = GC(fi, h1), GC(h1, h2)
            self.o_gc1_s, self.s_gc1 = GC(h1, h1), GC(fi, h1)
            self.s_gc1_o, self.s_gc2_o = GC(fi, h1), GC(h1, h2)
            self.dec = self._concat_decoder(2 * h2, hd, cfg)
        elif k == "resmgcn":                     # best_param.sh (GDI): hidden1 64, hidden2 16, decode 512, lr 5e-4, dropout 0.5
            h1, h2, hd, self.dropout = 64, 16, 512, 0.5
            fi = nfeat if nfeat else h1
            self.w1, self.b1 = nn.Parameter(torch.empty(fi, h1)), nn.Parameter(torch.empty(h1))
            self.w2, self.b2 = nn.Parameter(torch.empty(h1, h2)), nn.Parameter(torch.empty(h2))
            for w, b in ((self.w1, self.b1), (self.w2, self.b2)):
                _glorot_uniform(w)
                b.data.uniform_(-1 / math.sqrt(w.size(1)), 1 / math.sqrt(w.size(1)))
            self.dec = self._concat_decoder(2 * h2, hd, cfg)
        elif k == "hogcn":                       # order 3, 32 per power, two MixHop layers, bilinear 64 -> 32 -> 1
            self.order, d, self.dropout = 3, 32, 0.1
            fi = nfeat if nfeat else d
            self.upper = nn.ModuleList([nn.Linear(fi, d) for _ in range(self.order + 1)])
            self.bottom = nn.ModuleList([nn.Linear(d * (self.order + 1), d) for _ in range(self.order + 1)])
            self.bil = nn.Bilinear(d * (self.order + 1), d * (self.order + 1), 64)
            self.dec = nn.Sequential(nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 1))
        else:
            raise ValueError(k)
        if nfeat is None:
            # identity features times the first weight matrix == an embedding table
            self.emb = nn.Parameter(torch.empty(n_nodes, fi))
            nn.init.normal_(self.emb, std=1.0 / math.sqrt(fi))
        self._cache = {}

    @staticmethod
    def _concat_decoder(i, hd, cfg):
        # The published SkipGNN / ResMGCN decoders are two stacked Linear layers
        # with no activation, i.e. s(a,b) = w1.a + w2.b + c: a sum of per-node
        # scores with no gene-disease interaction term. Such a scorer can only
        # rank nodes by popularity, which degree-matched negatives neutralise.
        # "relu" inserts one ReLU (the minimal change that allows interactions);
        # "published" keeps the original.
        if getattr(cfg, "baseline_decoder", "relu") == "published":
            return nn.Sequential(nn.Linear(i, hd), nn.Linear(hd, 1))
        return nn.Sequential(nn.Linear(i, hd), nn.ReLU(), nn.Linear(hd, 1))

    def fit_standardiser(self, x):
        if self.input_kind in ("onehot", "node2vec"):
            return
        mu, sd = torch.zeros_like(self.mu), torch.ones_like(self.sd)
        mask = torch.zeros_like(x)
        for rows, sl in ((self.is_gene, self.prot_slice), (~self.is_gene, self.text_slice)):
            v = x[rows][:, sl]
            mu[sl], sd[sl] = v.mean(0), v.std(0).clamp_min(1e-6)
            mask[rows, sl.start:sl.stop] = 1.0
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        self.register_buffer("mask", mask, persistent=False)

    def _features(self, x):
        if self.input_kind == "onehot":
            return None
        if self.input_kind == "node2vec":
            return self.n2v
        return (x - self.mu) / self.sd * self.mask

    def _graphs(self, adjs: Sequence):
        gd = adjs[REL_GD][0] if adjs[REL_GD] is not None else torch.zeros(2, 0, dtype=torch.long, device=self.is_gene.device)
        gd = gd[:, gd[0] != gd[1]]
        if self.input_kind in ("onehot", "node2vec"):
            first = gd
        else:
            parts = [a[0] for a in adjs if a is not None]
            first = torch.cat(parts, 1) if parts else gd
            first = first[:, first[0] != first[1]]
        return first, gd

    def encode(self, x, adjs):
        first, gd = self._graphs(adjs)
        n = self.n
        feat = self._features(x)
        k = self.kind
        if k == "skipgnn":
            o_adj = _sym_norm(first, n, self_loops=True)
            s_adj = _skip_graph(gd, n) if gd.numel() else _sym_norm(gd, n, self_loops=True)
            if feat is None:
                # x @ W1 with x = I is the embedding itself; reuse it for the three first-layer maps
                ox = torch.sparse.mm(o_adj, self.emb) + self.o_gc1.bias
                sxo = torch.sparse.mm(s_adj, self.emb) + self.s_gc1_o.bias
                sx = torch.sparse.mm(s_adj, self.emb) + self.s_gc1.bias
            else:
                ox, sxo, sx = self.o_gc1(feat, o_adj), self.s_gc1_o(feat, s_adj), self.s_gc1(feat, s_adj)
            o_x = F.relu(ox + sxo)
            s_x = F.relu(sx + self.o_gc1_s(o_x, o_adj))
            o_x = F.dropout(o_x, self.dropout, self.training)
            s_x = F.dropout(s_x, self.dropout, self.training)
            return self.o_gc2(o_x, o_adj) + self.s_gc2_o(s_x, s_adj)
        if k == "resmgcn":
            adj = _sym_norm(first, n, self_loops=False)
            if feat is None:
                ixw1 = self.emb
                ax = torch.sparse.mm(adj, self.emb)          # AX W with X = I -> A W; message is A X (here A emb)
                axw1 = ax
            else:
                ixw1 = feat @ self.w1
                ax = torch.sparse.mm(adj, feat)
                axw1 = ax @ self.w1
            x1 = F.relu(ixw1 + axw1 + self.b1)
            m1 = axw1
            ax2 = (torch.sparse.mm(adj, x1) + m1) / 2
            x2 = F.relu(x1 @ self.w2 + ax2 @ self.w2 + self.b2)
            return F.dropout(x2, self.dropout, self.training)
        # hogcn / MixHop: powers A^0..A^order of the self-looped sym-normalised adjacency
        adj = _sym_norm(first, n, self_loops=True)

        def mix(inp, lins):
            outs = []
            for p, lin in enumerate(lins):
                h = F.dropout(lin(inp), self.dropout, self.training)
                for _ in range(p):
                    h = torch.sparse.mm(adj, h)
                outs.append(h)
            return torch.cat(outs, 1)
        # one-hot input: identity features are represented by the embedding table
        h = mix(self.emb if feat is None else feat, self.upper)
        h = F.dropout(h, self.dropout, self.training)
        h = mix(h, self.bottom)
        return F.dropout(h, self.dropout, self.training)

    def _f(self, a, b):
        if self.kind == "hogcn":
            # Same function and parameters as nn.Bilinear (y_k = a^T W_k b + c_k), written as
            # one matmul plus a reduction: torch's native bilinear backward took
            # 8 s per training step at 3e5 pairs on Graph 4.
            W = self.bil.weight                                    # [k, i, j]
            k_, i_, j_ = W.shape
            t = (b @ W.permute(2, 0, 1).reshape(j_, k_ * i_)).view(-1, k_, i_)
            h = F.elu((t * a.unsqueeze(1)).sum(-1) + self.bil.bias)
            h = F.dropout(h, self.dropout, self.training)
            return self.dec(h).squeeze(-1)
        return self.dec(torch.cat([a, b], -1)).squeeze(-1)

    def _sym(self, a, b):
        return 0.5 * (self._f(a, b) + self._f(b, a))

    def decode(self, z, pairs):
        a, b = z[pairs[0]], z[pairs[1]]
        if self.kind != "hogcn" or a.shape[0] <= 16384:
            return self._sym(a, b)
        # nn.Bilinear's backward materialises a [batch, d1, d2] tensor (~18 GB for
        # the 3e5 full-batch training pairs of Graphs 3-4); scoring in checkpointed
        # chunks gives identical values and gradients within a fixed memory budget.
        from torch.utils.checkpoint import checkpoint
        outs = []
        for i in range(0, a.shape[0], 16384):
            ai, bi = a[i:i + 16384], b[i:i + 16384]
            outs.append(checkpoint(self._sym, ai, bi, use_reentrant=False) if self.training else self._sym(ai, bi))
        return torch.cat(outs)

    def relation_weights(self):
        return {}
