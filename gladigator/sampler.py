"""Mini-batch subgraph sampling.

Per-relation neighbour sampling with a per-hop fanout cap: each batch of positive
and negative edges is scored on the induced subgraph of their neighbourhoods, which lets the larger graph variants
(Graph 4 has roughly one million edges) train without holding the whole
feature matrix activation in memory.

Two details matter for correctness:

* the sampler only ever walks the *message-passing* edge set, which by
  construction excludes held-out supervision edges;
* the current batch's own positive edges are removed from the sampled subgraph,
  so a training edge cannot be used as evidence for itself.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _arange_within(counts: np.ndarray) -> np.ndarray:
    """[0,1,2,0,1,0,...] laid out according to ``counts``."""
    if counts.size == 0:
        return np.zeros(0, dtype=np.int64)
    total = int(counts.sum())
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return np.arange(total, dtype=np.int64) - starts


class NeighborSampler:
    def __init__(self, edges: torch.Tensor, rel: torch.Tensor, num_nodes: int,
                 num_relations: int = 3) -> None:
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        e = edges.numpy()
        r = rel.numpy()
        self.indptr: List[np.ndarray] = []
        self.indices: List[np.ndarray] = []
        for rid in range(num_relations):
            sel = r == rid
            u, v = e[0][sel], e[1][sel]
            row = np.concatenate([u, v])
            col = np.concatenate([v, u])
            order = np.argsort(row, kind="stable")
            row, col = row[order], col[order]
            indptr = np.searchsorted(row, np.arange(num_nodes + 1), side="left")
            self.indptr.append(indptr.astype(np.int64))
            self.indices.append(col.astype(np.int64))

    # ------------------------------------------------------------------ hops
    def _hop(self, rid: int, frontier: np.ndarray, fanout: Optional[int],
             rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        indptr, indices = self.indptr[rid], self.indices[rid]
        if frontier.size == 0 or indices.size == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        deg = indptr[frontier + 1] - indptr[frontier]
        if fanout and fanout > 0:
            counts = np.minimum(deg, fanout)
        else:
            counts = deg
        keep = counts > 0
        frontier, counts, deg = frontier[keep], counts[keep], deg[keep]
        if frontier.size == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        base = np.repeat(indptr[frontier], counts)
        if fanout and fanout > 0:
            offs = (rng.random(int(counts.sum())) * np.repeat(deg, counts)).astype(np.int64)
        else:
            offs = _arange_within(counts)
        src = np.repeat(frontier, counts)
        dst = indices[base + offs]
        return src, dst

    # ---------------------------------------------------------------- public
    def sample(self, seeds: np.ndarray, fanouts: Sequence[Optional[int]],
               rng: np.random.Generator, exclude_keys: Optional[set] = None
               ) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, Dict[int, int]]:
        """Return (nodes, local_edges, local_rel, global->local map)."""
        seeds = np.unique(seeds)
        seen = {int(n): i for i, n in enumerate(seeds)}
        nodes: List[int] = list(seeds.tolist())
        frontier = seeds
        e_u: List[np.ndarray] = []
        e_v: List[np.ndarray] = []
        e_r: List[np.ndarray] = []

        for fanout in fanouts:
            new_nodes: List[int] = []
            next_frontier: List[np.ndarray] = []
            for rid in range(self.num_relations):
                src, dst = self._hop(rid, frontier, fanout, rng)
                if src.size == 0:
                    continue
                e_u.append(src)
                e_v.append(dst)
                e_r.append(np.full(src.size, rid, dtype=np.int64))
                next_frontier.append(dst)
            if next_frontier:
                cand = np.unique(np.concatenate(next_frontier))
                for node in cand.tolist():
                    if node not in seen:
                        seen[node] = len(nodes)
                        nodes.append(node)
                        new_nodes.append(node)
            frontier = np.asarray(new_nodes, dtype=np.int64)
            if frontier.size == 0:
                break

        node_arr = np.asarray(nodes, dtype=np.int64)
        if not e_u:
            return (node_arr, torch.zeros((2, 0), dtype=torch.long),
                    torch.zeros(0, dtype=torch.long), seen)

        u = np.concatenate(e_u)
        v = np.concatenate(e_v)
        r = np.concatenate(e_r)
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        keys = lo * self.num_nodes + hi
        if exclude_keys:
            mask = ~np.isin(keys, np.fromiter(exclude_keys, dtype=np.int64,
                                              count=len(exclude_keys)))
            lo, hi, r, keys = lo[mask], hi[mask], r[mask], keys[mask]
        if lo.size:
            _, uniq = np.unique(keys * self.num_relations + r, return_index=True)
            lo, hi, r = lo[uniq], hi[uniq], r[uniq]

        remap = np.full(self.num_nodes, -1, dtype=np.int64)
        remap[node_arr] = np.arange(node_arr.size, dtype=np.int64)
        local = np.stack([remap[lo], remap[hi]])
        ok = (local[0] >= 0) & (local[1] >= 0)
        local, r = local[:, ok], r[ok]
        return (node_arr, torch.from_numpy(local).long(), torch.from_numpy(r).long(), seen)


def relabel_pairs(pairs: torch.Tensor, mapping: Dict[int, int]) -> torch.Tensor:
    a = pairs[0].tolist()
    b = pairs[1].tolist()
    return torch.tensor([[mapping[x] for x in a], [mapping[y] for y in b]], dtype=torch.long)
