"""Topological reference scores.

Two purposes:

* they tell you whether the graph contains any exploitable signal for a given
  split at all, before attributing anything to the learned model;
* they are cheap, parameter-free reference scores computed under exactly the
  same split, negatives and message-passing graph as the learned models.

All scores are computed on the message-passing graph of the split being
evaluated, so they see precisely what the model sees.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import torch

from .metrics import binary_metrics


def _adjacency(edges: torch.Tensor, num_nodes: int) -> List[set]:
    adj: List[set] = [set() for _ in range(num_nodes)]
    e = edges.numpy()
    for u, v in zip(e[0].tolist(), e[1].tolist()):
        adj[u].add(v)
        adj[v].add(u)
    return adj


def topological_scores(edges: torch.Tensor, num_nodes: int, pairs: torch.Tensor
                       ) -> Dict[str, np.ndarray]:
    """Common neighbours, Adamic-Adar, resource allocation, preferential attachment."""
    adj = _adjacency(edges, num_nodes)
    a, b = pairs[0].tolist(), pairs[1].tolist()
    cn = np.zeros(len(a))
    aa = np.zeros(len(a))
    ra = np.zeros(len(a))
    pa = np.zeros(len(a))
    for i, (u, v) in enumerate(zip(a, b)):
        shared = adj[u] & adj[v]
        cn[i] = len(shared)
        pa[i] = len(adj[u]) * len(adj[v])
        for w in shared:
            d = len(adj[w])
            if d > 1:
                aa[i] += 1.0 / math.log(d)
            if d > 0:
                ra[i] += 1.0 / d
    return {"common_neighbors": cn, "adamic_adar": aa,
            "resource_allocation": ra, "preferential_attachment": pa}


def evaluate_baselines(edges: torch.Tensor, num_nodes: int, pairs: torch.Tensor,
                       labels: np.ndarray) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name, score in topological_scores(edges, num_nodes, pairs).items():
        # these are unbounded scores, so only the ranking metrics are meaningful
        m = binary_metrics(labels, score.astype(float), threshold=np.median(score))
        out[name] = {"auroc": m["auroc"], "ap": m["ap"]}
    return out
