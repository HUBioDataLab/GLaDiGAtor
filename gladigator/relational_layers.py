"""Alternative message functions for the structural encoder.

Every layer here keeps the wrapper of ``GatedRelationalLayer`` so that only the
message function changes between variants:

    h'_v = LN( W_self h_v + sum_r alpha_{v,r} m_r(v) + b  [+ h_v] ),  dropout

with a per-node softmax gate alpha over relations (GG, DD, GD), renormalised
over the relations that are present, no self-loops in the adjacencies, and a
residual connection. The message functions are

  gat  : GATv2 attention per relation (Brody et al. 2022), H heads.
  gin  : relational GIN (Xu et al. 2019): unnormalised sum of W_r h_u, a learnable
         (1+eps) self weight, and a 2-layer MLP after aggregation.
  sa3  : Semantic-Anchored Attention with Abstention (new). Attention logits are
         computed from the language-model anchors s (the typed input projection,
         which exists for every node, cold or not), messages from the hidden
         states h. A per-node, per-relation "abstain" logit joins the softmax, so
         a node can assign mass to nobody instead of being forced to average
         irrelevant neighbours; the mass actually used is logged.
  srma : Support-Routed Multi-Aggregator (new). Per relation, mean / max / std of
         the neighbour messages plus a log-degree-scaled mean (PNA-style), fused
         by a linear map; the relation gate is conditioned on the node's
         observed support (log1p degree per relation) as well as its state, so
         the routing can differ for a node with and without disease edges.

Adjacency convention: ``(edge_index [2,E], weight [E])`` with row = target,
col = source; both directions are present for undirected relations.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros((n,) + tuple(src.shape[1:]))
    out.index_add_(0, index, src)
    return out


def _scatter_max(src: torch.Tensor, index: torch.Tensor, n: int, fill: float) -> torch.Tensor:
    out = src.new_full((n,) + tuple(src.shape[1:]), fill)
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    return out.scatter_reduce(0, idx, src, reduce="amax", include_self=True)


def _degree(index: torch.Tensor, n: int, dtype) -> torch.Tensor:
    d = torch.zeros(n, dtype=dtype, device=index.device)
    d.index_add_(0, index, torch.ones(index.numel(), dtype=dtype, device=index.device))
    return d


class RelationalMessageLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 3, msg: str = "gat",
                 heads: int = 4, dropout: float = 0.0, attn_dropout: float = 0.1,
                 anchor_dim: Optional[int] = None, residual: bool = True) -> None:
        super().__init__()
        assert out_dim % heads == 0
        R, d = num_relations, out_dim
        self.R, self.d, self.msg, self.H = R, d, msg, heads
        self.dh = d // heads
        self.dropout, self.attn_dropout = dropout, attn_dropout
        self.residual = residual and in_dim == out_dim
        self.lin = nn.Linear(in_dim, d * R, bias=False)           # values / W_r h
        self.self_lin = nn.Linear(in_dim, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        gate_in = in_dim + (R if msg in ("srma", "srga") else 0)
        self.gate = nn.Linear(gate_in, R)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if msg == "gat":
            self.lin_dst = nn.Linear(in_dim, d * R, bias=False)
            self.att = nn.Parameter(torch.empty(R, heads, self.dh))
            nn.init.xavier_uniform_(self.att)
        elif msg == "gin":
            self.eps = nn.Parameter(torch.zeros(1))
            self.mlp = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, d))
        elif msg == "sa3":
            a = anchor_dim or in_dim
            self.dk = 32
            self.q = nn.Linear(a, R * heads * self.dk, bias=False)
            self.k = nn.Linear(a, R * heads * self.dk, bias=False)
            self.abstain = nn.Linear(a, R * heads)
            nn.init.zeros_(self.abstain.weight)
            nn.init.zeros_(self.abstain.bias)
        elif msg == "mixhop":
            self.P = 3                                             # powers 1..3 per relation (MixHop / HOGCN)
            self.lin_p = nn.Linear(in_dim, d * R * (self.P - 1), bias=False)
        elif msg == "srma":
            self.agg = nn.Linear(4 * d, d, bias=False)            # shared across relations
            self.rel_emb = nn.Parameter(torch.zeros(R, d))
        elif msg == "srga":
            # support-gated hybrid: SRMA aggregator and GATv2 attention per relation,
            # mixed per node by a gate on that node's log-degree in the relation
            self.agg = nn.Linear(4 * d, d, bias=False)
            self.rel_emb = nn.Parameter(torch.zeros(R, d))
            self.lin_dst = nn.Linear(in_dim, d * R, bias=False)
            self.att = nn.Parameter(torch.empty(R, heads, self.dh))
            nn.init.xavier_uniform_(self.att)
            self.sg_w = nn.Parameter(torch.zeros(R))               # slope on log1p(degree)
            self.sg_b = nn.Parameter(torch.zeros(R))               # 0.5 / 0.5 at init
            self._sg_log = None
        else:
            raise ValueError(f"unknown message type {msg!r}")
        self._last_alpha: Optional[torch.Tensor] = None
        self._last_attn_mass: Optional[list] = None
        nn.init.xavier_uniform_(self.self_lin.weight)
        for i in range(R):
            nn.init.xavier_uniform_(self.lin.weight[i * d:(i + 1) * d])

    # ---------------------------------------------------------------- messages
    def _gat(self, h, hr, r, ei, n):
        row, col = ei
        H, dh = self.H, self.dh
        xs = hr.view(n, H, dh)
        xd = self.lin_dst(h)[:, r * self.d:(r + 1) * self.d].view(n, H, dh)
        e = (F.leaky_relu(xs[col] + xd[row], 0.2) * self.att[r]).sum(-1)       # [E,H]
        m = _scatter_max(e, row, n, -1e9)
        a = torch.exp(e - m[row])
        a = a / _scatter_sum(a, row, n)[row].clamp_min(1e-16)
        a = F.dropout(a, p=self.attn_dropout, training=self.training)
        return _scatter_sum(xs[col] * a.unsqueeze(-1), row, n).reshape(n, self.d)

    def _sa3(self, hr, r, ei, n, s):
        row, col = ei
        H, dk, dh = self.H, self.dk, self.dh
        q = self.q(s)[:, r * H * dk:(r + 1) * H * dk].view(n, H, dk)
        k = self.k(s)[:, r * H * dk:(r + 1) * H * dk].view(n, H, dk)
        z = self.abstain(s)[:, r * H:(r + 1) * H]                               # [N,H]
        e = (q[row] * k[col]).sum(-1) / math.sqrt(dk)                           # [E,H]
        m = torch.maximum(_scatter_max(e, row, n, -1e9), z)
        a = torch.exp(e - m[row])
        denom = _scatter_sum(a, row, n) + torch.exp(z - m)
        a = a / denom[row]
        used = (1.0 - torch.exp(z - m) / denom)                                 # mass on neighbours
        a = F.dropout(a, p=self.attn_dropout, training=self.training)
        out = _scatter_sum(hr.view(n, H, dh)[col] * a.unsqueeze(-1), row, n).reshape(n, self.d)
        return out, used

    def _srma(self, hr, r, ei, n, logdeg_mean):
        row, col = ei
        deg = _degree(row, n, hr.dtype)
        has = (deg > 0).to(hr.dtype).unsqueeze(-1)
        x = hr[col]
        s1 = _scatter_sum(x, row, n)
        mean = s1 / deg.clamp_min(1).unsqueeze(-1)
        sq = _scatter_sum(x * x, row, n) / deg.clamp_min(1).unsqueeze(-1)
        std = torch.sqrt((sq - mean * mean).clamp_min(0) + 1e-5) * has
        mx = _scatter_max(x, row, n, -1e9) * has
        mx = torch.where(has.bool().expand_as(mx), mx, torch.zeros_like(mx))
        scale = (torch.log1p(deg) / max(logdeg_mean, 1e-6)).unsqueeze(-1)
        out = self.agg(torch.cat([mean, mx, std, mean * scale], dim=-1))
        return (out + self.rel_emb[r]) * has

    # ----------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor, adjs: Sequence, anchor: Optional[torch.Tensor] = None) -> torch.Tensor:
        n = h.shape[0]
        proj = self.lin(h)
        present = [r for r, a in enumerate(adjs) if a is not None and a[0].numel()]
        if self.msg in ("srma", "srga"):
            sup = torch.stack([torch.log1p(_degree(a[0][0], n, h.dtype)) if (a is not None and a[0].numel())
                               else h.new_zeros(n) for a in adjs], dim=-1)
            alpha = torch.softmax(self.gate(torch.cat([h, sup], dim=-1)), dim=-1)
        else:
            alpha = torch.softmax(self.gate(h), dim=-1)
        self_term = self.self_lin(h)
        agg = torch.zeros_like(self_term)
        masses = []
        if present:
            denom = alpha[:, present].sum(-1, keepdim=True).clamp_min(1e-9)
            for r in present:
                hr = proj[:, r * self.d:(r + 1) * self.d]
                ei = adjs[r][0]
                if self.msg == "gat":
                    m = self._gat(h, hr, r, ei, n)
                elif self.msg == "gin":
                    m = _scatter_sum(hr[ei[1]], ei[0], n)
                elif self.msg == "mixhop":
                    w = adjs[r][1]
                    def prop(v):
                        return _scatter_sum(v[ei[1]] * w.unsqueeze(-1), ei[0], n)
                    m = prop(hr)
                    extra = self.lin_p(h)
                    for p in range(2, self.P + 1):
                        j = (p - 2) * self.R + r
                        v = extra[:, j * self.d:(j + 1) * self.d]
                        for _ in range(p):
                            v = prop(v)
                        m = m + v
                elif self.msg == "sa3":
                    m, used = self._sa3(hr, r, ei, n, anchor if anchor is not None else h)
                    deg = _degree(ei[0], n, h.dtype) > 0
                    if not self.training:
                        masses.append(round(float(used[deg].mean()), 4) if bool(deg.any()) else None)
                elif self.msg == "srga":
                    dg = _degree(ei[0], n, h.dtype)
                    ld = torch.log1p(dg)
                    m_s = self._srma(hr, r, ei, n, float(ld[ld > 0].mean()) if bool((ld > 0).any()) else 1.0)
                    m_a = self._gat(h, hr, r, ei, n)
                    g = torch.sigmoid(self.sg_w[r] * ld + self.sg_b[r]).unsqueeze(-1)   # weight on SRMA
                    m = g * m_s + (1.0 - g) * m_a
                    if not self.training:
                        lg = {}
                        for nm_, lo_, hi_ in (("1-2", 1, 2), ("3-10", 3, 10), (">=11", 11, 1e12)):
                            sel = (dg >= lo_) & (dg <= hi_)
                            if bool(sel.any()):
                                lg[nm_] = round(float(g[sel].mean()), 4)
                        sg_logs = getattr(self, "_sg_tmp", {})
                        sg_logs[str(r)] = lg
                        self._sg_tmp = sg_logs
                else:
                    ld = torch.log1p(_degree(ei[0], n, h.dtype))
                    m = self._srma(hr, r, ei, n, float(ld[ld > 0].mean()) if bool((ld > 0).any()) else 1.0)
                agg = agg + (alpha[:, r:r + 1] / denom) * m
        if self.msg == "gin":
            out = self.mlp((1.0 + self.eps) * self_term + agg) + self.bias
        else:
            out = self_term + agg + self.bias
        if self.residual:
            out = out + h
        out = self.norm(out)
        self._last_alpha = alpha.detach()
        self._last_attn_mass = masses or None
        if self.msg == "srga" and not self.training and getattr(self, "_sg_tmp", None):
            self._sg_log = {"srma_weight_by_degree": self._sg_tmp,
                            "slope": [round(float(v), 4) for v in self.sg_w.detach()],
                            "bias": [round(float(v), 4) for v in self.sg_b.detach()]}
            self._sg_tmp = {}
        return F.dropout(out, p=self.dropout, training=self.training)
