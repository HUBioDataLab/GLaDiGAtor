"""Encoder and decoder.

Building blocks shared by the encoders (per-relation adjacencies, propagation, decoders):

  Eq. (2)  per-relation normalisation with self-loops, convex mixing:

           A_r_hat = D_r^-1/2 (A_r + I) D_r^-1/2 ,  r in {GG, DD, GD}
           H^(l+1) = sigma( sum_r alpha_r * A_r_hat H^(l) W_r^(l) + b^(l) )
           alpha = softmax(theta),  alpha_r >= 0,  sum_r alpha_r = 1

  Eq. (4)-(6)  bilinear scoring:

           s(u, v) = h_u^T M h_v + b ,  M symmetrised as (M + M^T)/2

No torch_geometric operator is used, so the model has no dependency beyond
PyTorch itself (the .pt graph files are still unpickled with torch_geometric).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Adjacency = Optional[Tuple[torch.Tensor, torch.Tensor]]   # (edge_index [2,E], weight [E])


# --------------------------------------------------------------------------- #
# normalisation and propagation
# --------------------------------------------------------------------------- #
def normalise_relation(edges: torch.Tensor, num_nodes: int, add_self_loops: bool = True,
                       device: Optional[torch.device] = None) -> Adjacency:
    """Symmetrically normalise one relation's adjacency, with self-loops.

    ``edges`` holds each undirected edge once; both directions are materialised
    here so the operator is symmetric.
    """
    device = device or edges.device
    if edges.numel() == 0 and not add_self_loops:
        return None
    if edges.numel():
        row = torch.cat([edges[0], edges[1]]).to(device)
        col = torch.cat([edges[1], edges[0]]).to(device)
    else:
        row = torch.empty(0, dtype=torch.long, device=device)
        col = torch.empty(0, dtype=torch.long, device=device)
    if add_self_loops:
        loop = torch.arange(num_nodes, dtype=torch.long, device=device)
        row = torch.cat([row, loop])
        col = torch.cat([col, loop])
    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.index_add_(0, row, torch.ones(row.numel(), device=device, dtype=torch.float32))
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0.0
    weight = dinv[row] * dinv[col]
    return torch.stack([row, col]), weight


def build_adjacencies(edges: torch.Tensor, rel: torch.Tensor, num_nodes: int,
                      num_relations: int = 3, add_self_loops: bool = True,
                      merge: bool = False, device: Optional[torch.device] = None
                      ) -> List[Adjacency]:
    """One normalised adjacency per relation, or a single merged one.

    ``merge=True`` puts all relation types into one adjacency normalised once
    (homogeneous operator), for comparison with relation-aware normalisation.
    """
    if merge:
        return [normalise_relation(edges, num_nodes, add_self_loops, device)]
    out: List[Adjacency] = []
    for r in range(num_relations):
        sel = edges[:, rel == r]
        out.append(normalise_relation(sel, num_nodes, add_self_loops, device))
    return out


def propagate(x: torch.Tensor, adj: Adjacency) -> torch.Tensor:
    edge_index, weight = adj
    row, col = edge_index
    msg = x.index_select(0, col) * weight.unsqueeze(-1)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)
    out.index_add_(0, row, msg)
    return out


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #
class RelationalGCNLayer(nn.Module):
    """One multi-relation convolution with per-relation normalisation and convex mixing."""

    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 3,
                 relation_specific_weights: bool = True, mixing: str = "learned",
                 bias: bool = True) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.relation_specific_weights = relation_specific_weights
        self.mixing = mixing

        # The three relation projections are stored as one (in_dim, R * out_dim)
        # matrix so the dominant cost of the first layer is a single large GEMM
        # instead of three small ones. Mathematically identical; on two CPU cores
        # it is about 1.4x faster because BLAS gets a better shaped problem.
        self.out_dim = out_dim
        n_proj = num_relations if relation_specific_weights else 1
        self.n_proj = n_proj
        self.lins = nn.ModuleList([nn.Linear(in_dim, out_dim * n_proj, bias=False)])

        if mixing == "learned":
            self.mix_logits = nn.Parameter(torch.zeros(num_relations))
        else:
            self.register_buffer("mix_logits", torch.zeros(num_relations))

        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for lin in self.lins:
            # fan-in/fan-out computed per relation block, not on the fused matrix
            for i in range(self.n_proj):
                nn.init.xavier_uniform_(lin.weight[i * self.out_dim:(i + 1) * self.out_dim])
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def mixing_coefficients(self) -> torch.Tensor:
        if self.mixing == "learned":
            return torch.softmax(self.mix_logits, dim=0)
        return torch.full((self.num_relations,), 1.0 / self.num_relations,
                          device=self.mix_logits.device)

    def forward(self, x: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        proj = self.lins[0](x)                              # one GEMM for all relations
        if len(adjs) == 1:                                  # merged / single-relation mode
            h = proj[:, :self.out_dim]
            out = propagate(h, adjs[0]) if adjs[0] is not None else torch.zeros_like(h)
        else:
            alpha = self.mixing_coefficients()
            present = [r for r, a in enumerate(adjs) if a is not None]
            if not present:
                raise ValueError("no relation carries any edge")
            # renormalise over the relations actually present, so an ablated
            # relation does not silently shrink the layer's output scale
            denom = alpha[present].sum()
            out = None
            for r in present:
                slot = r if self.relation_specific_weights else 0
                h = proj[:, slot * self.out_dim:(slot + 1) * self.out_dim]
                contrib = (alpha[r] / denom) * propagate(h, adjs[r])
                out = contrib if out is None else out + contrib
        if self.bias is not None:
            out = out + self.bias
        return out


class Encoder(nn.Module):
    """Two-layer multi-relation encoder, 1792 -> 112 -> 28 by default."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_relations: int = 3,
                 relation_specific_weights: bool = True, mixing: str = "learned",
                 dropout: float = 0.5, final_activation: bool = True,
                 dropout_final: bool = False) -> None:
        super().__init__()
        n_rel = 1 if mixing == "single" else num_relations
        self.layer1 = RelationalGCNLayer(in_dim, hidden_dim, n_rel,
                                         relation_specific_weights, mixing)
        self.layer2 = RelationalGCNLayer(hidden_dim, out_dim, n_rel,
                                         relation_specific_weights, mixing)
        self.dropout = dropout
        self.final_activation = final_activation
        self.dropout_final = dropout_final

    def forward(self, x: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        h = F.relu(self.layer1(x, adjs))
        h = F.dropout(h, p=self.dropout, training=self.training)
        z = self.layer2(h, adjs)
        if self.final_activation:
            z = F.relu(z)
        # Dropout after the *output* layer corrupts the very embeddings the
        # decoder scores, so it is off by default and applied to hidden layers only.
        if self.dropout_final:
            z = F.dropout(z, p=self.dropout, training=self.training)
        return z


class Decoder(nn.Module):
    """Bilinear link scorer: Eq. (4)-(6).

    ``M`` is initialised at the identity, so training starts from the inner
    product. ``kind`` can be ``diagonal`` (DistMult) or ``inner`` for comparison.
    """

    def __init__(self, dim: int, kind: str = "bilinear", symmetric: bool = True,
                 hidden: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        self.kind = kind
        self.symmetric = symmetric
        if kind == "bilinear":
            self.M = nn.Parameter(torch.eye(dim) + 0.01 * torch.randn(dim, dim))
        elif kind == "diagonal":
            self.w = nn.Parameter(torch.ones(dim))
        elif kind == "mlp":
            # Bilinear, diagonal and inner scores are all rank-limited bilinear
            # forms in (h_i, h_j): they can only weight coordinate products. The
            # graph-free diagnostic on Graph 2 shows an MLP over the raw feature
            # pair beating a factorised two-tower score by about 0.025 AUROC on
            # the unseen-gene split, which is interaction the bilinear family
            # cannot express. This decoder restores it. Inputs are symmetrised
            # (sum and absolute difference) so the score is order-invariant, as
            # an undirected edge requires.
            self.net = nn.Sequential(
                nn.Linear(3 * dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden // 2, 1))
        elif kind == "bilinear_mlp":
            # HOGCN-style decoder: 64 symmetric bilinear forms a^T W_k b, ELU, MLP.
            self.W = nn.Parameter(torch.randn(64, dim, dim) / dim)
            self.bb = nn.Parameter(torch.zeros(64))
            self.net = nn.Sequential(nn.ELU(), nn.Dropout(dropout), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 1))
        elif kind != "inner":
            raise ValueError(f"unknown decoder {kind!r}")
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        hi = z.index_select(0, pairs[0])
        hj = z.index_select(0, pairs[1])
        if self.kind == "bilinear":
            M = 0.5 * (self.M + self.M.t()) if self.symmetric else self.M
            score = ((hi @ M) * hj).sum(-1)
        elif self.kind == "diagonal":
            score = (hi * hj * self.w).sum(-1)
        elif self.kind == "mlp":
            score = self.net(torch.cat([hi + hj, (hi - hj).abs(), hi * hj], dim=-1)).squeeze(-1)
        elif self.kind == "bilinear_mlp":
            Ws = 0.5 * (self.W + self.W.transpose(1, 2))
            k, d, _ = Ws.shape
            Wf = Ws.permute(2, 0, 1).reshape(d, k * d)

            def _f(a, b):
                t = (b @ Wf).view(-1, k, d)
                return self.net((t * a.unsqueeze(1)).sum(-1) + self.bb).squeeze(-1)
            if hi.shape[0] <= 16384:
                score = _f(hi, hj)
            else:
                from torch.utils.checkpoint import checkpoint
                score = torch.cat([checkpoint(_f, hi[i:i + 16384], hj[i:i + 16384], use_reentrant=False)
                                   if torch.is_grad_enabled() else _f(hi[i:i + 16384], hj[i:i + 16384])
                                   for i in range(0, hi.shape[0], 16384)])
        else:
            score = (hi * hj).sum(-1)
        return score + self.bias


class GLaDiGAtor(nn.Module):
    def __init__(self, in_dim: int, cfg) -> None:
        super().__init__()
        self.encoder = Encoder(
            in_dim, cfg.hidden_dim, cfg.out_dim,
            relation_specific_weights=cfg.relation_specific_weights,
            mixing=cfg.mixing, dropout=cfg.dropout,
            final_activation=cfg.final_activation,
            dropout_final=cfg.dropout_final,
        )
        self.decoder = Decoder(cfg.out_dim, cfg.decoder, cfg.symmetric_decoder)

    def encode(self, x: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        return self.encoder(x, adjs)

    def decode(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return self.decoder(z, pairs)

    def relation_weights(self) -> dict:
        """Learned convex mixing coefficients, for reporting in the paper."""
        names = ("GG", "DD", "GD")
        out = {}
        for i, layer in enumerate((self.encoder.layer1, self.encoder.layer2), start=1):
            a = layer.mixing_coefficients().detach().cpu().tolist()
            if len(a) == len(names):
                out[f"layer{i}"] = {n: round(v, 4) for n, v in zip(names, a)}
            else:
                out[f"layer{i}"] = {"merged": 1.0}
        return out
