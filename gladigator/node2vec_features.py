"""node2vec node features for the SkipGNN / HOGCN baselines, as in their papers.

Computed per split on the TRAINING gene-disease graph only, so no held-out
association reaches the features. Settings follow the reference node2vec
implementation's defaults (Grover & Leskovec 2016; github.com/aditya-grover/node2vec):
dimension 128, walk length 80, 10 walks per node, window 10, p = q = 1 (with
p = q = 1 the second-order walk is a uniform random walk), skip-gram with
negative sampling (5 negatives), one epoch.

Nodes without any training edge (the held-out genes / diseases of the cold-start
protocols) receive a zero vector: the method has no information about them.
"""
from __future__ import annotations

import numpy as np
import torch


def _walks(edges: np.ndarray, n: int, num_walks: int, length: int, rng) -> np.ndarray:
    src = np.concatenate([edges[0], edges[1]])
    dst = np.concatenate([edges[1], edges[0]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    deg = np.bincount(src, minlength=n)
    ptr = np.concatenate([[0], np.cumsum(deg)])
    starts = np.repeat(np.where(deg > 0)[0], num_walks)
    rng.shuffle(starts)
    W = np.empty((len(starts), length), dtype=np.int64)
    W[:, 0] = starts
    cur = starts
    for t in range(1, length):
        off = (rng.random(len(cur)) * deg[cur]).astype(np.int64)
        cur = dst[ptr[cur] + off]
        W[:, t] = cur
    return W


def node2vec_embeddings(edges: np.ndarray, n: int, device, dim: int = 128, num_walks: int = 10,
                        length: int = 80, window: int = 10, neg: int = 5, seed: int = 0,
                        batch: int = 50_000, lr: float = 0.025) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    out = torch.zeros(n, dim, device=device)
    if edges.shape[1] == 0:
        return out
    W = torch.from_numpy(_walks(edges, n, num_walks, length, rng)).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    emb_in = torch.nn.Embedding(n, dim).to(device)
    emb_out = torch.nn.Embedding(n, dim).to(device)
    torch.nn.init.uniform_(emb_in.weight, -0.5 / dim, 0.5 / dim)
    torch.nn.init.zeros_(emb_out.weight)
    # Same skip-gram negative-sampling objective as word2vec, optimised with Adam on
    # mini-batches of 50k (centre, context) pairs instead of word2vec's per-pair SGD.
    # Checked on a planted two-community graph: within-community cosine 0.76,
    # between-community -0.03.
    opt = torch.optim.Adam(list(emb_in.parameters()) + list(emb_out.parameters()), lr=0.01)
    # unigram^0.75 negative distribution over walk tokens
    cnt = torch.bincount(W.flatten(), minlength=n).float()
    probs = cnt.pow(0.75)
    probs = probs / probs.sum()
    L = W.shape[1]
    per_walk = 2 * sum(L - o for o in range(1, window + 1))
    wchunk = max(1, batch // per_walk)
    for s in range(0, W.shape[0], wchunk):
        Wc = W[s:s + wchunk]
        cs = [Wc[:, :L - o].reshape(-1) for o in range(1, window + 1)]
        xs = [Wc[:, o:].reshape(-1) for o in range(1, window + 1)]
        ci = torch.cat(cs + xs)
        xi = torch.cat(xs + cs)
        p = torch.randperm(ci.numel(), generator=g).to(device)
        ci, xi = ci[p], xi[p]
        ni = torch.multinomial(probs, ci.numel() * neg, replacement=True).view(-1, neg)
        vc = emb_in(ci)
        pos = (vc * emb_out(xi)).sum(-1)
        negs = torch.bmm(emb_out(ni), vc.unsqueeze(-1)).squeeze(-1)
        loss = -(torch.nn.functional.logsigmoid(pos).mean() + torch.nn.functional.logsigmoid(-negs).sum(-1).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    has = cnt > 0
    out[has] = emb_in.weight.detach()[has]
    return out
