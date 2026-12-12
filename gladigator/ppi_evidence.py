"""Protein-interaction ("guilt by association") evidence for a gene-disease pair.

Why a dedicated term
--------------------
A gene held out in the unseen-gene split keeps its protein-protein interactions
but has no disease edges. The classical evidence for such a gene is that its
interaction partners are already associated with the disease. The relational
encoder can in principle compute this (gene -> partner -> disease is two hops),
but only mixed into one summary vector per node that is fixed before the disease
being scored is known. This module computes it per pair, explicitly:

  exact     frac(g, d) = (1/|P(g)|) * sum_{p in P(g)} 1[(p, d) is a known association]
  semantic  prof(g)    = mean_{p in P(g)} mean_{d' in D(p)} z_sem(d')
            feature    = prof(g) * z_sem(d)   (element-wise), and cos(prof(g), z_sem(d))

P(g) are g's protein-protein partners and D(p) the diseases associated with p,
both read from the message-passing graph of the current phase. The exact term is
zero for an unseen disease (no gene has an edge to it); the semantic term is not,
because it compares disease representations rather than requiring the disease
itself to have edges. Both are therefore defined in every protocol.

Leakage
-------
Everything is read from the message-passing adjacency passed to ``encode``:
during training that excludes the supervision half and has the cold-start
masks applied; at test time it contains only training (and validation)
associations. A held-out association can never contribute to its own score.
Features are assigned by node type, never by argument position, so the score is
invariant to endpoint order (asserted on every run in ``train.run``).

Cost on Graph 4 (14,185 genes x 21,220 diseases): one dense gene x gene matrix
and one dense gene x disease matrix in half precision, about 0.4 + 0.6 GB.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REL_GG, REL_GD = 0, 2


class PPIEvidence(nn.Module):
    def __init__(self, sem_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Linear(sem_dim + 3, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)        # starts as a no-op
        nn.init.zeros_(self.head[-1].bias)
        self._state: Optional[Tuple] = None

    @staticmethod
    def _dense(adj, src_pos, dst_pos, n_src, n_dst, device, dtype):
        """Binary dense matrix [n_src, n_dst] from one relation's edge list."""
        m = torch.zeros(n_src, n_dst, device=device, dtype=dtype)
        if adj is None:
            return m
        row, col = adj[0][0], adj[0][1]
        r, c = src_pos[row], dst_pos[col]
        ok = (r >= 0) & (c >= 0)
        m[r[ok], c[ok]] = 1.0
        return m

    def prepare(self, adjs, z_sem: torch.Tensor, is_gene: torch.Tensor) -> None:
        """Build per-epoch evidence from the message graph. Call once per encode."""
        device = z_sem.device
        genes = torch.nonzero(is_gene, as_tuple=False).squeeze(1)
        dis = torch.nonzero(~is_gene, as_tuple=False).squeeze(1)
        n = is_gene.shape[0]
        gpos = torch.full((n,), -1, dtype=torch.long, device=device)
        dpos = torch.full((n,), -1, dtype=torch.long, device=device)
        gpos[genes] = torch.arange(genes.numel(), device=device)
        dpos[dis] = torch.arange(dis.numel(), device=device)
        half = torch.float16 if device.type == "cuda" else torch.float32

        A = self._dense(adjs[REL_GG], gpos, gpos, genes.numel(), genes.numel(), device, half)
        Y = self._dense(adjs[REL_GD], gpos, dpos, genes.numel(), dis.numel(), device, half)
        n_part = A.float().sum(1, keepdim=True)
        y_deg = Y.float().sum(1, keepdim=True)

        with torch.no_grad():
            # [G, D] fraction of partners associated with d; kept in half precision
            frac = (A / n_part.clamp_min(1.0).to(half)) @ Y
        # mean semantic embedding of each gene's diseases, then averaged over partners;
        # gradients flow into z_sem through both products
        Y_mean = Y / y_deg.clamp_min(1.0).to(half)
        gene_dis_prof = Y_mean @ z_sem[dis].to(half)          # [G, d]
        has_dis = (y_deg > 0).to(half)
        part_with_dis = (A @ has_dis).float()                 # partners that have >=1 disease
        prof = (A @ gene_dis_prof).float() / part_with_dis.clamp_min(1.0)   # [G, d]
        self._state = (gpos, dpos, frac, prof, (part_with_dis > 0).float().squeeze(1),
                       (n_part > 0).float().squeeze(1))

    def forward(self, z_sem: torch.Tensor, pairs: torch.Tensor, is_gene: torch.Tensor) -> torch.Tensor:
        gpos, dpos, frac, prof, has_ev, has_part = self._state
        a, b = pairs[0], pairs[1]
        a_gene = is_gene[a]
        g = torch.where(a_gene, a, b)                         # assignment by node type
        d = torch.where(a_gene, b, a)
        gi, di = gpos[g], dpos[d]
        f_exact = frac[gi, di].float().unsqueeze(1)
        p = prof[gi]
        zd = z_sem[d]
        f_sem = p * zd
        f_cos = F.cosine_similarity(p, zd, dim=1).unsqueeze(1) * has_ev[gi].unsqueeze(1)
        feats = torch.cat([f_sem, f_exact, f_cos, has_part[gi].unsqueeze(1)], dim=1)
        return self.head(feats).squeeze(1)
