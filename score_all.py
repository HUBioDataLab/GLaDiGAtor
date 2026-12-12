"""Score every gene x disease pair of a graph with an ensemble of saved models.

Each saved file holds a trained model and its test-graph embeddings (the graph
built from all training + validation associations). For every model the logit
of every gene-disease pair is converted to a within-model percentile rank, so
models on different logit scales are averaged fairly; the ensemble score is the
mean percentile. Pairs already associated in the graph are excluded. Writes the
top-K pairs with the ensemble score and every member's percentile.

usage: score_all.py OUT.tsv.gz TOPK model1.pt model2.pt ...
"""
import gzip
import sys

import numpy as np
import torch

sys.path.insert(0, ".")

out_path, topk = sys.argv[1], int(sys.argv[2])
files = sys.argv[3:]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

first = torch.load(files[0], map_location="cpu", weights_only=False)
is_gene = first["model"].is_gene.cpu().numpy().astype(bool)
genes = np.where(is_gene)[0]
dis = np.where(~is_gene)[0]
G, Dn = len(genes), len(dis)
print(f"genes {G} diseases {Dn} pairs {G * Dn:,}", flush=True)

known = set()
for f in files:
    kp = torch.load(f, map_location="cpu", weights_only=False)["known_pairs"].numpy()
    for a, b in zip(kp[0].tolist(), kp[1].tolist()):
        known.add((min(a, b), max(a, b)))
print(f"known pairs excluded: {len(known):,}", flush=True)

acc = np.zeros((G, Dn), dtype=np.float32)
members = []
for f in files:
    ck = torch.load(f, map_location="cpu", weights_only=False)
    model = ck["model"].to(dev).eval()
    z = ck["z"].to(dev)
    logit = np.zeros((G, Dn), dtype=np.float32)
    dis_t = torch.from_numpy(dis).long().to(dev)
    step = max(1, 2_000_000 // Dn)
    with torch.no_grad():
        for i in range(0, G, step):
            g = torch.from_numpy(genes[i:i + step]).long().to(dev)
            gg = g.repeat_interleave(Dn)
            dd = dis_t.repeat(len(g))
            logit[i:i + len(g)] = model.decode(z, torch.stack([gg, dd])).float().view(len(g), Dn).cpu().numpy()
    # within-model percentile rank (0..1)
    flat = logit.ravel()
    order = np.argsort(flat, kind="stable")
    pct = np.empty_like(flat)
    pct[order] = np.arange(flat.size, dtype=np.float32) / (flat.size - 1)
    pct = pct.reshape(G, Dn)
    acc += pct
    members.append(pct.astype(np.float16))
    print(f"scored {f}", flush=True)
    del model, z, logit, flat, order
    torch.cuda.empty_cache()
acc /= len(files)

# mask known pairs
gi = {int(n): k for k, n in enumerate(genes)}
di = {int(n): k for k, n in enumerate(dis)}
for a, b in known:
    if a in gi and b in di:
        acc[gi[a], di[b]] = -1.0
    elif b in gi and a in di:
        acc[gi[b], di[a]] = -1.0

flat = acc.ravel()
top = np.argpartition(-flat, topk)[:topk]
top = top[np.argsort(-flat[top])]
with gzip.open(out_path, "wt") as fh:
    names = [f.rsplit("/", 1)[-1].replace(".pt", "") for f in files]
    fh.write("gene_idx\tdisease_idx\tensemble_pct\t" + "\t".join(names) + "\n")
    for t in top:
        r, c = divmod(int(t), Dn)
        fh.write(f"{genes[r]}\t{dis[c]}\t{flat[t]:.6f}\t" +
                 "\t".join(f"{float(m[r, c]):.5f}" for m in members) + "\n")
# per-gene and per-disease summary of how high each node ranks overall
np.save(out_path.replace(".tsv.gz", "_gene_maxpct.npy"), acc.max(axis=1))
print("done", flush=True)
