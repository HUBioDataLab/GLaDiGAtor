"""Ensemble of the four GLaDiGAtor variants from stored per-pair test scores (cfg.save_scores=True).

The ensemble probability is the mean of the members' probabilities on the same split (same seed);
its threshold is the mean of the members' validation-selected thresholds.
usage: python analysis/ensemble_metrics.py --json-dirs results/ensemble/G4_json ... --out results/ensemble/ensemble_metrics.csv
"""
import argparse, glob, gzip, json, os
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

ap = argparse.ArgumentParser(); ap.add_argument("--json-dirs", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sig = lambda x: 1 / (1 + np.exp(-x))
recs = {}
for d in a.json_dirs:
    for f in glob.glob(os.path.join(d, "**", "*.json*"), recursive=True):
        j = json.loads(gzip.open(f).read() if f.endswith(".gz") else open(f).read())
        ts = j.get("test_scores")
        if not ts: continue
        cfg = j["config"]
        variant = cfg["name"].split("-", 1)[1].split("_")[-1]
        recs[(cfg["split_mode"], cfg["seed"], variant)] = ts


def mets(y, p, th):
    yh = (p >= th).astype(int)
    return dict(test_auroc=roc_auc_score(y, p), test_ap=average_precision_score(y, p), test_accuracy=accuracy_score(y, yh),
                test_precision=precision_score(y, yh, zero_division=0), test_recall=recall_score(y, yh),
                test_f1=f1_score(y, yh), test_mcc=matthews_corrcoef(y, yh))


rows = []
for (mode, seed) in sorted({(m, s) for m, s, _ in recs}):
    mem = {v: recs[(mode, seed, v)] for v in ("GCN", "GATv2", "SRMA", "SRGA") if (mode, seed, v) in recs}
    if len(mem) < 4: continue
    pairs = np.array(mem["GCN"]["pairs"]); y = np.array(mem["GCN"]["labels"])
    for v, r in mem.items():
        assert (np.array(r["pairs"]) == pairs).all(), "members must share the split"
        rows.append(dict(model=v, split_mode=mode, seed=seed, **mets(y, sig(np.array(r["logits"])), sig(r["threshold"]))))
    p = np.mean([sig(np.array(r["logits"])) for r in mem.values()], 0)
    th = np.mean([sig(r["threshold"]) for r in mem.values()])
    rows.append(dict(model="Ensemble", split_mode=mode, seed=seed, **mets(y, p, th)))
df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)
print(df.groupby(["split_mode", "model"]).test_auroc.agg(["mean", "std"]).round(3).to_string())
