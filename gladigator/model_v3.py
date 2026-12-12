"""GLaDiGAtor v3: a type-aware dual-view encoder for cold-start disease-gene links.

Design
------
Four properties of a plain multi-relation GCN limit it under cold-start evaluation,
and each one is addressed here:

1.  *Zero-padded inputs.* Every node carried a 1792-dim vector in which half the
    coordinates were structurally zero: the BioBERT block for a gene, the ProtT5
    block for a disease. A single weight matrix had to serve both, so half of
    every GEMM was spent multiplying zeros and the two modalities were forced
    into one shared input basis for no reason. v3 gives each node type its own
    projection, 1024 -> h for genes and 768 -> h for diseases.

2.  *A single scalar mixing coefficient per relation per layer.* alpha_r was
    global: every node in the graph weighted protein-protein evidence against
    disease-disease evidence identically. A cold-start gene with eight PPI
    partners and no disease edges, and a hub disease with 300 gene edges, are
    not in the same position and should not mix relations the same way. v3
    computes alpha_{v,r} per node from that node's own state.

3.  *Two layers, no residual path.* Two hops is the bare minimum for a held-out
    gene to reach any disease at all (gene -> PPI partner -> that partner's
    diseases), which leaves the model no depth to spare and no shorter path to
    fall back on. v3 uses residual connections, LayerNorm and a
    jumping-knowledge readout, so depth is a hyperparameter rather than a hard
    constraint at the minimum viable value.

4.  *No usable path for a node with no neighbours.* This is the substantive one.
    In the cold-start settings the whole point is that the test gene, or the
    test disease, or both, have no gene-disease edges in the message-passing
    graph. A pure message-passing encoder gives such a node its own transformed
    features plus whatever its structural neighbours contribute, and the
    language-model features are never asked to do anything on their own. v3
    runs a second, graph-free *semantic* view over the same features and trains
    it to reproduce the structural view on nodes that have structural support
    (cross-view distillation). The two views are then combined by a gate driven
    by how much observed structural support the node actually has.

On the gate and degree
----------------------
The gate reads observed degrees, which a degree shortcut between positives and
negatives could exploit. It is legitimate here only because
the default negative sampler permutes the endpoints of a split's own positives,
so positives and negatives share their gene and disease degree marginals
exactly and no degree statistic can separate the classes (the run-time
degree audit reports 0.500, and it is computed on every run). The gate can
therefore use degree to decide *which view to trust*, but not to decide the
label. Degrees are read from the message-passing adjacency that is passed in,
never from the global graph, so they carry no held-out information.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Adjacency, Decoder, propagate
from .neighbor_attention import NeighborAttention, build_neighbor_table
from .ppi_evidence import PPIEvidence
from .relational_layers import RelationalMessageLayer
from .hybrid_layers import SupportRoutedMoOLayer


# --------------------------------------------------------------------------- #
# input
# --------------------------------------------------------------------------- #
class TypedInputProjection(nn.Module):
    """One projection per node type, replacing the zero-padded shared basis."""

    def __init__(self, prot_dim: int, text_dim: int, hidden: int, dropout: float = 0.0,
                 standardise: bool = True) -> None:
        super().__init__()
        self.gene = nn.Linear(prot_dim, hidden)
        self.disease = nn.Linear(text_dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = dropout
        self.standardise = standardise
        self.register_buffer("gene_mean", torch.zeros(prot_dim))
        self.register_buffer("gene_std", torch.ones(prot_dim))
        self.register_buffer("dis_mean", torch.zeros(text_dim))
        self.register_buffer("dis_std", torch.ones(text_dim))

    @torch.no_grad()
    def fit_standardiser(self, prot: torch.Tensor, text: torch.Tensor,
                         is_gene: torch.Tensor) -> None:
        """Per-modality statistics over the nodes that own that modality.

        ProtT5 and BioBERT have different coordinate scales; without this the
        relation mixing spends its first epochs undoing a units mismatch.
        Computed from node features only, so it is split-independent.
        """
        if int(is_gene.sum()):
            g = prot[is_gene]
            self.gene_mean.copy_(g.mean(0))
            self.gene_std.copy_(g.std(0).clamp_min(1e-6))
        if int((~is_gene).sum()):
            d = text[~is_gene]
            self.dis_mean.copy_(d.mean(0))
            self.dis_std.copy_(d.std(0).clamp_min(1e-6))

    def forward(self, prot: torch.Tensor, text: torch.Tensor,
                is_gene: torch.Tensor) -> torch.Tensor:
        if self.standardise:
            prot = (prot - self.gene_mean) / self.gene_std
            text = (text - self.dis_mean) / self.dis_std
        h = prot.new_zeros(prot.shape[0], self.gene.out_features)
        if int(is_gene.sum()):
            h[is_gene] = self.gene(prot[is_gene])
        if int((~is_gene).sum()):
            h[~is_gene] = self.disease(text[~is_gene])
        h = self.norm(h)
        return F.dropout(h, p=self.dropout, training=self.training)


# --------------------------------------------------------------------------- #
# structural view
# --------------------------------------------------------------------------- #
class GatedRelationalLayer(nn.Module):
    """Relation-specific transform, per-node convex mixing, residual, LayerNorm.

        m_r(v)  = sum_{u in N_r(v)} a_hat_r[v,u] * (W_r h_u)
        alpha_v = softmax_r( g^T h_v )                 (per node, sums to 1)
        h'_v    = LN( W_self h_v + sum_r alpha_{v,r} m_r(v) + b )

    ``W_self`` is an explicit self transform, so the adjacencies are built
    *without* self-loops and a node with no edges still has a defined output.
    """

    def __init__(self, in_dim: int, out_dim: int, num_relations: int = 3,
                 gate: str = "node", relation_specific_weights: bool = True,
                 dropout: float = 0.0, residual: bool = True) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.out_dim = out_dim
        self.relation_specific_weights = relation_specific_weights
        self.gate_mode = gate
        n_proj = num_relations if relation_specific_weights else 1
        self.n_proj = n_proj
        self.lin = nn.Linear(in_dim, out_dim * n_proj, bias=False)
        self.self_lin = nn.Linear(in_dim, out_dim, bias=False)
        if gate == "node":
            self.gate = nn.Linear(in_dim, num_relations)
        elif gate == "global":
            self.mix_logits = nn.Parameter(torch.zeros(num_relations))
        elif gate == "uniform":
            self.register_buffer("mix_logits", torch.zeros(num_relations))
        else:
            raise ValueError(f"unknown gate {gate!r}")
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = dropout
        self.residual = residual and (in_dim == out_dim)
        self._last_alpha: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.n_proj):
            nn.init.xavier_uniform_(self.lin.weight[i * self.out_dim:(i + 1) * self.out_dim])
        nn.init.xavier_uniform_(self.self_lin.weight)
        if self.gate_mode == "node":
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.bias)

    def alphas(self, h: torch.Tensor) -> torch.Tensor:
        if self.gate_mode == "node":
            return torch.softmax(self.gate(h), dim=-1)                 # [N, R]
        return torch.softmax(self.mix_logits, dim=0).unsqueeze(0)      # [1, R]

    def forward(self, h: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        proj = self.lin(h)
        alpha = self.alphas(h)
        present = [r for r, a in enumerate(adjs) if a is not None]
        out = self.self_lin(h)
        if present:
            # renormalise over the relations that actually carry edges, so an
            # ablated relation does not silently shrink the output scale
            denom = alpha[:, present].sum(dim=-1, keepdim=True).clamp_min(1e-9)
            for r in present:
                slot = r if self.relation_specific_weights else 0
                hr = proj[:, slot * self.out_dim:(slot + 1) * self.out_dim]
                out = out + (alpha[:, r:r + 1] / denom) * propagate(hr, adjs[r])
        out = out + self.bias
        if self.residual:
            out = out + h
        out = self.norm(out)
        self._last_alpha = alpha.detach()
        return F.dropout(out, p=self.dropout, training=self.training)


class StructuralEncoder(nn.Module):
    """``num_layers`` gated relational layers with a jumping-knowledge readout."""

    def __init__(self, hidden: int, out_dim: int, num_layers: int = 3,
                 num_relations: int = 3, gate: str = "node",
                 relation_specific_weights: bool = True, dropout: float = 0.3,
                 jk: bool = True, layer_type: str = "gcn", heads: int = 4,
                 experts: str = "mean,gat,pna", router: str = "shared", mask_empty: bool = True) -> None:
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "gcn":
            self.layers = nn.ModuleList([
                GatedRelationalLayer(hidden, hidden, num_relations, gate,
                                     relation_specific_weights, dropout)
                for _ in range(num_layers)])
        elif layer_type == "moo":
            self.layers = nn.ModuleList([
                SupportRoutedMoOLayer(hidden, hidden, num_relations, experts=tuple(experts.split(",")),
                                      heads=heads, dropout=dropout, router=router, mask_empty=mask_empty,
                                      anchor_dim=hidden)
                for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([
                RelationalMessageLayer(hidden, hidden, num_relations, msg=layer_type,
                                       heads=heads, dropout=dropout, anchor_dim=hidden)
                for _ in range(num_layers)])
        self.node_type = None
        self.jk = jk
        readout_in = hidden * (num_layers + 1) if jk else hidden
        self.readout = nn.Linear(readout_in, out_dim)

    def forward(self, h: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        # The input projection is included in the jumping-knowledge stack: for a
        # node with no neighbours at all it is the only informative term, and
        # keeping it gives the readout a zero-hop path to that node's features.
        states = [h]
        anchor = h
        for layer in self.layers:
            if self.layer_type == "gcn":
                h = layer(h, adjs)
            elif self.layer_type == "moo":
                if self.training and torch.is_grad_enabled():
                    # The operator bank keeps several edge-sized tensors per relation;
                    # recomputing them in the backward pass keeps Graph 3-4 within 32 GB.
                    from torch.utils.checkpoint import checkpoint
                    h = checkpoint(lambda hh, aa: layer(hh, adjs, anchor=aa, node_type=self.node_type),
                                   h, anchor, use_reentrant=False)
                else:
                    h = layer(h, adjs, anchor=anchor, node_type=self.node_type)
            elif self.layer_type in ("srga", "gat") and self.training and torch.is_grad_enabled():
                # SRMA + attention per relation: recompute in backward to fit Graph 3-4 in 32 GB
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(lambda hh, aa: layer(hh, adjs, anchor=aa), h, anchor, use_reentrant=False)
            else:
                h = layer(h, adjs, anchor=anchor)
            states.append(h)
        return self.readout(torch.cat(states, dim=-1) if self.jk else h)


# --------------------------------------------------------------------------- #
# semantic view
# --------------------------------------------------------------------------- #
class SemanticTower(nn.Module):
    """Graph-free per-type MLP: the only path an isolated node has."""

    def __init__(self, hidden: int, out_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


# --------------------------------------------------------------------------- #
# full model
# --------------------------------------------------------------------------- #
class GLaDiGAtorV3(nn.Module):
    """Dual-view encoder with support-gated fusion and cross-view distillation."""

    def __init__(self, prot_dim: int, text_dim: int, is_gene: torch.Tensor,
                 prot_slice: slice, text_slice: slice, cfg) -> None:
        super().__init__()
        self.register_buffer("is_gene", is_gene.clone())
        self.prot_slice = prot_slice
        self.text_slice = text_slice
        self.cfg_self_loops = bool(getattr(cfg, "self_loops", False))
        self.fusion = getattr(cfg, "v3_fusion", "gate")
        self.align_weight = float(getattr(cfg, "v3_align_weight", 0.1))
        self.align_kind = getattr(cfg, "v3_align", "cosine")

        hidden = int(getattr(cfg, "v3_hidden", 256))
        out_dim = int(cfg.out_dim)
        self.input = TypedInputProjection(prot_dim, text_dim, hidden,
                                          dropout=float(getattr(cfg, "v3_input_dropout", 0.1)),
                                          standardise=bool(getattr(cfg, "v3_standardise", True)))
        self.structural = StructuralEncoder(
            hidden, out_dim,
            num_layers=int(getattr(cfg, "v3_layers", 3)),
            gate=getattr(cfg, "v3_gate", "node"),
            relation_specific_weights=bool(cfg.relation_specific_weights),
            dropout=float(cfg.dropout),
            jk=bool(getattr(cfg, "v3_jk", True)),
            layer_type=getattr(cfg, "v3_layer", "gcn"),
            heads=int(getattr(cfg, "v3_heads", 4)),
            experts=getattr(cfg, "v3_experts", "mean,gat,pna"),
            router=getattr(cfg, "v3_router", "shared"),
            mask_empty=bool(getattr(cfg, "v3_mask_empty", True)),
            num_relations=4 if int(getattr(cfg, "knn_k", 0)) > 0 else 3)
        self.semantic = SemanticTower(hidden, out_dim, dropout=float(cfg.dropout))
        # gate inputs: log1p(observed GD degree), log1p(observed structural
        # degree), gene indicator. Three numbers, so the gate cannot smuggle in
        # anything else.
        self.gate = nn.Linear(3, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.out_dim = out_dim
        dec_hidden = int(getattr(cfg, "v3_decoder_hidden", 256))
        dec_drop = float(getattr(cfg, "v3_decoder_dropout", 0.2))
        dec_dim = out_dim * 2 if self.fusion == "concat" else out_dim
        self.decoder = Decoder(dec_dim, cfg.decoder, cfg.symmetric_decoder,
                               hidden=dec_hidden, dropout=dec_drop)

        # Residual fusion: score = s_sem(g, d) + s_graph(g, d).
        #
        # ``self.decoder`` scores the semantic view alone and is, by itself, the
        # graph-free model. ``res_decoder`` sees both views and its output layer
        # is initialised at zero, so training starts from exactly the graph-free
        # model and the graph term has to earn every bit of its contribution.
        # Paired with branch supervision (train.py) the semantic score is also
        # trained to stand alone, which stops the joint model from letting the
        # structural path do the work on training pairs and leaving the semantic
        # path under-trained for the cold-start pairs where it is all there is.
        self.res_decoder = None
        if self.fusion == "residual":
            self.res_decoder = Decoder(out_dim * 2, "mlp", cfg.symmetric_decoder,
                                       hidden=dec_hidden, dropout=dec_drop)
            nn.init.zeros_(self.res_decoder.net[-1].weight)
            nn.init.zeros_(self.res_decoder.net[-1].bias)
        # Diagnostic switch: score with the semantic branch only, structural
        # branch removed. Used at evaluation time to test whether joint training
        # has weakened the semantic path.
        self.force_sem_only = False
        self._last_sem_logits: Optional[torch.Tensor] = None
        # Explicit protein-interaction evidence; added to the score,
        # zero-initialised, so switching it off is an exact ablation.
        self.ppi = PPIEvidence(out_dim) if bool(getattr(cfg, "v3_ppi_evidence", False)) else None

        # Query-conditioned retrieval over the endpoints' observed partners.
        # Added to the decoder's score rather than replacing it, so switching it
        # off is an exact ablation of this term and nothing else.
        self.nbr_k = int(getattr(cfg, "v3_nbr_neighbors", 16))
        self.nbr_shuffle = bool(getattr(cfg, "v3_nbr_shuffle", False))
        self.use_nbr = bool(getattr(cfg, "v3_neighbor_attention", True)) and self.nbr_k > 0
        if self.use_nbr:
            attn_out = int(getattr(cfg, "v3_nbr_out", 32))
            self.nbr = NeighborAttention(out_dim, attn_dim=int(getattr(cfg, "v3_nbr_dim", 32)),
                                         out_dim=attn_out, dropout=float(cfg.dropout) * 0.5)
            self.nbr_head = nn.Sequential(
                nn.Linear(2 * attn_out + 2, 64), nn.ReLU(),
                nn.Linear(64, 1))
            nn.init.zeros_(self.nbr_head[-1].weight)
            nn.init.zeros_(self.nbr_head[-1].bias)
        else:
            self.nbr = None
        self._table = None
        self._h_attn: Optional[torch.Tensor] = None
        self._views: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    # ------------------------------------------------------------------ utils
    def fit_standardiser(self, x: torch.Tensor) -> None:
        self.input.fit_standardiser(x[:, self.prot_slice], x[:, self.text_slice], self.is_gene)

    def _degrees(self, adjs: Sequence[Adjacency], n: int, device) -> torch.Tensor:
        """Observed degree per node, per relation group, from the given adjacency."""
        gd = torch.zeros(n, device=device)
        struct = torch.zeros(n, device=device)
        for r, a in enumerate(adjs):
            if a is None:
                continue
            row = a[0][0]
            d = torch.zeros(n, device=device)
            d.index_add_(0, row, torch.ones(row.numel(), device=device))
            if self.cfg_self_loops:
                d = (d - 1.0).clamp_min(0.0)
            if r == 2:                      # REL_GD
                gd = gd + d
            elif r == 3:                    # semantic backfill: not observed support
                continue
            else:
                struct = struct + d
        return torch.stack([torch.log1p(gd), torch.log1p(struct)], dim=-1)

    # ---------------------------------------------------------------- forward
    def encode(self, x: torch.Tensor, adjs: Sequence[Adjacency]) -> torch.Tensor:
        h = self.input(x[:, self.prot_slice], x[:, self.text_slice], self.is_gene)
        self.structural.node_type = self.is_gene
        z_struct = self.structural(h, adjs)
        z_sem = self.semantic(h)
        n = x.shape[0]
        deg = self._degrees(adjs, n, x.device)
        gate_in = torch.cat([deg, self.is_gene.float().unsqueeze(-1)], dim=-1)
        beta = torch.sigmoid(self.gate(gate_in))               # [N, 1]; 0.5 at init
        if self.fusion == "struct":
            z = z_struct
        elif self.fusion == "sem":
            z = z_sem
        elif self.fusion == "mean":
            z = 0.5 * (z_struct + z_sem)
        elif self.fusion == "concat":
            # A convex gate forces the two views into one space and one budget:
            # whatever the structural view contributes, the semantic view loses.
            # Concatenation keeps both and lets the decoder decide, at the cost
            # of doubling the decoder's input width. The gate is still applied,
            # as a scaling of the structural half, so the "how much structural
            # support does this node have" signal is retained.
            z = torch.cat([beta * z_struct, z_sem], dim=-1)
        elif self.fusion == "residual":
            # both views are kept whole; decode() splits them again
            z = torch.cat([z_struct, z_sem], dim=-1)
        self._views = (z_struct, z_sem, deg)
        if self.ppi is not None:
            self.ppi.prepare(adjs, z_sem, self.is_gene)
        if self.use_nbr:
            # Neighbour sets come from the gene-disease relation of the very
            # adjacency being encoded, so they inherit its leak guarantees.
            gd = adjs[2]
            self._table = build_neighbor_table(
                gd[0] if gd is not None else x.new_zeros(2, 0, dtype=torch.long),
                x.shape[0], self.nbr_k, shuffle=self.nbr_shuffle)
            # The similarity kernel runs over the graph-free view: it should
            # measure "is this protein like the ones already known for this
            # disease", not re-use a representation that has already averaged
            # over those same neighbours.
            self._h_attn = z_sem
        return z

    def decode(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        self._last_sem_logits = None
        d = self.out_dim
        if self.fusion == "residual":
            s_sem = self.decoder(z[:, d:], pairs)
            self._last_sem_logits = s_sem
            if self.force_sem_only:
                return s_sem
            score = s_sem + self.res_decoder(z, pairs)
        elif self.fusion == "concat" and self.force_sem_only:
            # remove the structural half; what is left is the semantic branch
            # exactly as the jointly trained decoder sees it
            z = torch.cat([torch.zeros_like(z[:, :d]), z[:, d:]], dim=-1)
            return self.decoder(z, pairs)
        else:
            score = self.decoder(z, pairs)
        if self.ppi is not None and not self.force_sem_only:
            score = score + self.ppi(self._views[1], pairs, self.is_gene)
        if self.use_nbr and self._table is not None and not self.force_sem_only:
            feats = self.nbr(self._h_attn, pairs[0], pairs[1], self._table, self.is_gene)
            score = score + self.nbr_head(feats).squeeze(-1)
        return score

    # ------------------------------------------------------------- aux losses
    def aux_loss(self) -> torch.Tensor:
        """Cross-view distillation.

        The semantic tower is trained to reproduce the structural embedding of
        nodes that *have* structural support. The structural side is detached,
        so this is distillation into the semantic tower and cannot degrade the
        structural view to make the two agree. Nodes with no observed edges are
        excluded: there is nothing to imitate for them, and they are exactly the
        nodes the semantic view will have to carry alone at test time.
        """
        if self._views is None or self.align_weight <= 0:
            return torch.zeros((), device=self.gate.weight.device)
        z_struct, z_sem, deg = self._views
        support = (deg.sum(dim=-1) > 0)
        if int(support.sum()) == 0:
            return torch.zeros((), device=z_sem.device)
        a = F.normalize(z_sem[support], dim=-1)
        b = F.normalize(z_struct[support].detach(), dim=-1)
        if self.align_kind == "mse":
            loss = ((a - b) ** 2).sum(-1).mean()
        else:
            loss = (1.0 - (a * b).sum(-1)).mean()
        return self.align_weight * loss

    # ------------------------------------------------------------- reporting
    def relation_weights(self) -> dict:
        names = ("GG", "DD", "GD", "SIM")
        out = {}
        for i, layer in enumerate(self.structural.layers, start=1):
            a = getattr(layer, "_last_alpha", None)
            if a is not None:
                m = a.mean(dim=0) if a.dim() == 2 else a
                out[f"layer{i}"] = {n: round(float(v), 4) for n, v in zip(names, m.tolist())}
            if getattr(layer, "_route_log", None):
                out[f"layer{i}_route"] = layer._route_log
            if getattr(layer, "_sg_log", None):
                out[f"layer{i}_support_gate"] = layer._sg_log
            if getattr(layer, "_last_attn_mass", None):
                out[f"layer{i}_neighbour_mass"] = layer._last_attn_mass
        if self._views is not None:
            _, _, deg = self._views
            with torch.no_grad():
                gate_in = torch.cat([deg, self.is_gene.float().unsqueeze(-1)], dim=-1)
                beta = torch.sigmoid(self.gate(gate_in)).squeeze(-1)
            cold = deg.sum(dim=-1) == 0
            out["fusion_beta_mean"] = round(float(beta.mean()), 4)
            if int(cold.sum()):
                out["fusion_beta_isolated_nodes"] = round(float(beta[cold].mean()), 4)
            warm = ~cold
            if int(warm.sum()):
                out["fusion_beta_connected_nodes"] = round(float(beta[warm].mean()), 4)
        return out
