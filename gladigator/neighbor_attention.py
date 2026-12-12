"""Query-conditioned neighbourhood attention over the observed associations.

What this adds that message passing cannot
------------------------------------------
A GCN encoder summarises a disease by averaging over its neighbours *before*
it knows which gene it is being asked about. The question a disease-gene
predictor actually has to answer is the opposite way round: *given this gene,
does it look like the genes already known for this disease?* That is a
retrieval operation conditioned on the query, and an encoder-decoder whose
decoder only sees two fixed vectors cannot express it - the disease's summary
is the same vector whichever gene is scored against it.

Both families of method that work on this task are special cases of that
operation:

* Adamic-Adar and the other topological references count *how many* neighbours
  the two endpoints share, weighting each by its degree, with no notion of
  whether a neighbour is biologically similar to the query.
* A nearest-neighbour transfer over ProtT5 asks how similar the query gene is
  to the disease's known genes, with no notion of graph structure.

Attention with the query gene as the query vector and the disease's known genes
as keys subsumes both: the attention logits are a learned similarity in
embedding space, and the aggregation is over exactly the neighbour set the
topological methods count.

Leakage
-------
The neighbour sets are read from the adjacency the encoder is given, and
nothing else. During training that adjacency is the structural edges plus the
message half of the training associations; at test time it is the structural
edges plus the training and validation associations. Held-out positives are
never in it, so a test edge can never be its own evidence. The per-run leakage
report already asserts this property of the adjacency, so it covers this module
for free.

Cost
----
Neighbour sets are small on these graphs (Graph 2 averages under two gene
edges per disease), so the padded gather is cheap. ``max_neighbors`` caps the
worst case at the hubs; keys and queries are projected to a narrow attention
dimension so that scoring a few hundred thousand candidate pairs during the
ranking evaluation stays within memory.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CSR:
    """Padded neighbour table built once per adjacency."""

    __slots__ = ("index", "mask", "k")

    def __init__(self, index: torch.Tensor, mask: torch.Tensor, k: int) -> None:
        self.index = index          # [N, K] long, neighbour node ids (0 where masked)
        self.mask = mask            # [N, K] bool, True where a real neighbour sits
        self.k = k


def build_neighbor_table(edge_index: torch.Tensor, num_nodes: int, max_neighbors: int,
                         generator: Optional[torch.Generator] = None,
                         shuffle: bool = False) -> CSR:
    """Padded [N, K] neighbour table from a materialised (both-directions) edge list.

    ``edge_index[0]`` is the receiving node, ``edge_index[1]`` the sending one,
    matching the convention of ``model.normalise_relation``. Nodes with more
    than ``max_neighbors`` keep a random subset, drawn once per table; nodes
    with fewer are padded and masked.
    """
    device = edge_index.device
    k = max_neighbors
    index = torch.zeros(num_nodes, k, dtype=torch.long, device=device)
    mask = torch.zeros(num_nodes, k, dtype=torch.bool, device=device)
    if edge_index.numel() == 0:
        return CSR(index, mask, k)

    row, col = edge_index[0], edge_index[1]
    order = torch.argsort(row)
    row, col = row[order], col[order]
    counts = torch.bincount(row, minlength=num_nodes)
    # position of each edge within its own node's run
    starts = torch.cumsum(counts, 0) - counts
    within = torch.arange(row.numel(), device=device) - starts[row]

    keep = within < k
    if int((~keep).sum()):
        # For the few nodes over the cap, replace the deterministic prefix with
        # a random subset so a hub is not always represented by the same
        # neighbours across epochs.
        perm = torch.randperm(row.numel(), generator=generator, device=device)
        row_p, col_p = row[perm], col[perm]
        order2 = torch.argsort(row_p, stable=True)
        row, col = row_p[order2], col_p[order2]
        within = torch.arange(row.numel(), device=device) - starts[row]
        keep = within < k

    r, c, w = row[keep], col[keep], within[keep]
    index[r, w] = c
    mask[r, w] = True
    if shuffle:
        # Control:each node keeps a neighbour set of the same size distribution,
        # but it is some other node's. Degree, sparsity pattern and the
        # has-evidence indicator are all preserved; only the identity of the
        # neighbours is destroyed. If the retrieval term's gain survives this,
        # the gain is not coming from the observed associations.
        perm = torch.randperm(num_nodes, generator=generator, device=device)
        index, mask = index[perm], mask[perm]
    return CSR(index, mask, k)


class NeighborAttention(nn.Module):
    """Score a pair by attending from each endpoint over the other's neighbours."""

    def __init__(self, dim: int, attn_dim: int = 32, out_dim: int = 32,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.q = nn.Linear(dim, attn_dim, bias=False)
        self.k = nn.Linear(dim, attn_dim, bias=False)
        self.v = nn.Linear(dim, out_dim, bias=False)
        self.scale = attn_dim ** -0.5
        self.out_dim = out_dim
        self.dropout = dropout

    def _context(self, h: torch.Tensor, query_nodes: torch.Tensor,
                 neighbour_owner: torch.Tensor, table: CSR
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend from ``query_nodes`` over the neighbours of ``neighbour_owner``."""
        idx = table.index[neighbour_owner]                       # [P, K]
        msk = table.mask[neighbour_owner]                        # [P, K]
        q = self.q(h[query_nodes])                               # [P, A]
        kv_src = h[idx.reshape(-1)]                              # [P*K, D]
        kk = self.k(kv_src).view(idx.shape[0], table.k, -1)      # [P, K, A]
        vv = self.v(kv_src).view(idx.shape[0], table.k, -1)      # [P, K, O]
        logits = (kk * q.unsqueeze(1)).sum(-1) * self.scale      # [P, K]
        logits = logits.masked_fill(~msk, float("-inf"))
        empty = ~msk.any(dim=1)
        # softmax over an all-masked row is undefined; those rows are zeroed and
        # flagged instead, which is the "this endpoint has no known partners"
        # case the cold-start splits are made of
        logits = torch.where(empty.unsqueeze(1), torch.zeros_like(logits), logits)
        attn = torch.softmax(logits, dim=1)
        attn = torch.where(empty.unsqueeze(1), torch.zeros_like(attn), attn)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        ctx = (attn.unsqueeze(-1) * vv).sum(1)                   # [P, O]
        return ctx, (~empty).float().unsqueeze(-1)

    def forward(self, h: torch.Tensor, a_nodes: torch.Tensor, b_nodes: torch.Tensor,
                table: CSR, is_gene: torch.Tensor) -> torch.Tensor:
        """Returns [P, 2*out_dim + 2], with slots assigned by node **type**.

        The first slot is always "the gene, attending over the disease's known
        genes" and the second always "the disease, attending over the gene's
        known diseases", whichever order the caller passed the pair in. Slot
        assignment by argument position instead would make the score
        order-dependent, and endpoint order is not a property of an undirected
        edge - it is an artefact of how the pair was stored. (It was also, in
        the released pipeline, correlated with the label: see defect 4 in
        ``data.py``.)
        """
        a_is_gene = is_gene[a_nodes]
        gene_nodes = torch.where(a_is_gene, a_nodes, b_nodes)
        dis_nodes = torch.where(a_is_gene, b_nodes, a_nodes)
        ctx_g, has_dis_partners = self._context(h, gene_nodes, dis_nodes, table)
        ctx_d, has_gene_partners = self._context(h, dis_nodes, gene_nodes, table)
        return torch.cat([ctx_g, ctx_d, has_dis_partners, has_gene_partners], dim=-1)
