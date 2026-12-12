"""Support-Routed Mixture of message-passing Operators (SR-MoO).

Generalises SRMA from "route over relations" to "route over (relation x operator)":

  for every relation r (GG, DD, GD) and every operator k in a small bank of
  structurally different aggregators, an expert message m_{r,k}(v) is computed
  from the SAME relation-specific projection h_u W_r:

    mean   symmetric-normalised mean (GCN)                     - smooth, hub-robust
    gat    GATv2 attention over N_r(v), H heads                 - selective neighbours
    pna    [max, std, log-degree-scaled mean] -> linear (PNA)   - distribution shape
    hop2   two-hop normalised propagation A_r^2 h W_r (MixHop)  - longer range
    sa3    semantic-anchored attention with abstention

  a per-node router turns the node's state, its observed support (log1p degree in
  each relation) and its type (gene / disease) into a softmax over all (r, k)
  pairs, after MASKING every relation in which the node has no edge. A node that
  is cold in one relation (a held-out gene has no GD edge) therefore spends its
  whole message budget on the relations it does have, instead of on an empty
  aggregate - this is the property that SRMA lacked and the reason for routing
  on support at all.

    h'_v = LN( W_self h_v + sum_{r,k} pi_{v,r,k} m_{r,k}(v) + b + h_v )

The router is zero-initialised (uniform mixture at the start) and its mean
weights are logged per node type and for cold vs warm nodes, which gives a direct
read-out of which operator each kind of node relies on.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .relational_layers import _degree, _scatter_max, _scatter_sum

REL_GD = 2


class SupportRoutedMoOLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 3,
                 experts=("mean", "gat", "pna"), heads: int = 4, dropout: float = 0.0,
                 attn_dropout: float = 0.1, router: str = "shared", mask_empty: bool = True,
                 anchor_dim: Optional[int] = None) -> None:
        super().__init__()
        R, d = num_relations, out_dim
        self.R, self.d, self.H, self.dh = R, d, heads, d // heads
        self.experts = tuple(experts)
        self.K = len(self.experts)
        self.dropout, self.attn_dropout = dropout, attn_dropout
        self.mask_empty = mask_empty
        self.lin = nn.Linear(in_dim, d * R, bias=False)
        self.self_lin = nn.Linear(in_dim, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        rin = in_dim + R + 1
        self.router_kind = router
        if router == "typed":
            self.router = nn.ModuleList([nn.Linear(rin, R * self.K) for _ in range(2)])
            for m in self.router:
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        else:
            self.router = nn.Linear(rin, R * self.K)
            nn.init.zeros_(self.router.weight); nn.init.zeros_(self.router.bias)
        if "gat" in self.experts:
            self.lin_dst = nn.Linear(in_dim, d * R, bias=False)
            self.att = nn.Parameter(torch.empty(R, heads, self.dh)); nn.init.xavier_uniform_(self.att)
        if "pna" in self.experts:
            self.pna = nn.Linear(3 * d, d, bias=False)
        if "sa3" in self.experts:
            a = anchor_dim or in_dim
            self.dk = 32
            self.q = nn.Linear(a, R * heads * self.dk, bias=False)
            self.k = nn.Linear(a, R * heads * self.dk, bias=False)
            self.abstain = nn.Linear(a, R * heads); nn.init.zeros_(self.abstain.weight); nn.init.zeros_(self.abstain.bias)
        nn.init.xavier_uniform_(self.self_lin.weight)
        for i in range(R):
            nn.init.xavier_uniform_(self.lin.weight[i * d:(i + 1) * d])
        self._route_log = None

    # ------------------------------------------------------------- experts
    def _mean(self, hr, ei, w, n):
        return _scatter_sum(hr[ei[1]] * w.unsqueeze(-1), ei[0], n)

    def _gat(self, h, hr, r, ei, n):
        row, col = ei
        H, dh = self.H, self.dh
        xs = hr.view(n, H, dh)
        xd = self.lin_dst(h)[:, r * self.d:(r + 1) * self.d].view(n, H, dh)
        e = (F.leaky_relu(xs[col] + xd[row], 0.2) * self.att[r]).sum(-1)
        m = _scatter_max(e, row, n, -1e9)
        a = torch.exp(e - m[row])
        a = a / _scatter_sum(a, row, n)[row].clamp_min(1e-16)
        a = F.dropout(a, p=self.attn_dropout, training=self.training)
        return _scatter_sum(xs[col] * a.unsqueeze(-1), row, n).reshape(n, self.d)

    def _pna(self, hr, ei, n, deg):
        row, col = ei
        has = (deg > 0).to(hr.dtype).unsqueeze(-1)
        x = hr[col]
        mean = _scatter_sum(x, row, n) / deg.clamp_min(1).unsqueeze(-1)
        sq = _scatter_sum(x * x, row, n) / deg.clamp_min(1).unsqueeze(-1)
        std = torch.sqrt((sq - mean * mean).clamp_min(0) + 1e-5) * has
        mx = _scatter_max(x, row, n, -1e9)
        mx = torch.where(has.bool().expand_as(mx), mx, torch.zeros_like(mx))
        ld = torch.log1p(deg)
        scale = (ld / ld[deg > 0].mean().clamp_min(1e-6)).unsqueeze(-1) if bool((deg > 0).any()) else ld.unsqueeze(-1)
        return self.pna(torch.cat([mx, std, mean * scale], -1)) * has

    def _sa3(self, hr, r, ei, n, s):
        row, col = ei
        H, dk, dh = self.H, self.dk, self.dh
        q = self.q(s)[:, r * H * dk:(r + 1) * H * dk].view(n, H, dk)
        k = self.k(s)[:, r * H * dk:(r + 1) * H * dk].view(n, H, dk)
        z = self.abstain(s)[:, r * H:(r + 1) * H]
        e = (q[row] * k[col]).sum(-1) / math.sqrt(dk)
        m = torch.maximum(_scatter_max(e, row, n, -1e9), z)
        a = torch.exp(e - m[row])
        a = a / (_scatter_sum(a, row, n) + torch.exp(z - m))[row]
        a = F.dropout(a, p=self.attn_dropout, training=self.training)
        return _scatter_sum(hr.view(n, H, dh)[col] * a.unsqueeze(-1), row, n).reshape(n, self.d)

    # ------------------------------------------------------------- forward
    def forward(self, h: torch.Tensor, adjs: Sequence, anchor: Optional[torch.Tensor] = None,
                node_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        n = h.shape[0]
        R, K = self.R, self.K
        proj = self.lin(h)
        degs = [(_degree(a[0][0], n, h.dtype) if (a is not None and a[0].numel()) else h.new_zeros(n)) for a in adjs]
        sup = torch.stack([torch.log1p(dg) for dg in degs], -1)
        typ = node_type.to(h.dtype).unsqueeze(-1) if node_type is not None else h.new_zeros(n, 1)
        rin = torch.cat([h, sup, typ], -1)
        if self.router_kind == "typed" and node_type is not None:
            lg = torch.where(node_type.unsqueeze(-1), self.router[1](rin), self.router[0](rin))
        else:
            lg = self.router(rin) if not isinstance(self.router, nn.ModuleList) else self.router[0](rin)
        lg = lg.view(n, R, K)
        avail = torch.stack([dg > 0 for dg in degs], -1)                 # [N, R]
        if self.mask_empty:
            lg = lg.masked_fill(~avail.unsqueeze(-1), -1e9)
        pi = torch.softmax(lg.view(n, R * K), -1).view(n, R, K)
        if self.mask_empty:
            pi = pi * avail.any(-1, keepdim=True).unsqueeze(-1).to(pi.dtype)   # isolated nodes: no message
        agg = torch.zeros(n, self.d, device=h.device, dtype=h.dtype)
        for r, a in enumerate(adjs):
            if a is None or not a[0].numel():
                continue
            ei, w = a
            hr = proj[:, r * self.d:(r + 1) * self.d]
            for k, name in enumerate(self.experts):
                if name == "mean":
                    m = self._mean(hr, ei, w, n)
                elif name == "gat":
                    m = self._gat(h, hr, r, ei, n)
                elif name == "pna":
                    m = self._pna(hr, ei, n, degs[r])
                elif name == "hop2":
                    m = self._mean(self._mean(hr, ei, w, n), ei, w, n)
                elif name == "sa3":
                    m = self._sa3(hr, r, ei, n, anchor if anchor is not None else h)
                else:
                    raise ValueError(name)
                agg = agg + pi[:, r, k:k + 1] * m
        out = self.norm(self.self_lin(h) + agg + self.bias + h)
        if not self.training:
            with torch.no_grad():
                log = {}
                gd_cold = degs[REL_GD] == 0
                groups = {"all": torch.ones(n, dtype=torch.bool, device=h.device)}
                if node_type is not None:
                    groups.update({"gene_warm": node_type & ~gd_cold, "gene_coldGD": node_type & gd_cold,
                                   "disease_warm": ~node_type & ~gd_cold, "disease_coldGD": ~node_type & gd_cold})
                for gname, msk in groups.items():
                    if bool(msk.any()):
                        log[gname] = pi[msk].mean(0).cpu().numpy().round(4).tolist()
                self._route_log = log
        return F.dropout(out, p=self.dropout, training=self.training)
