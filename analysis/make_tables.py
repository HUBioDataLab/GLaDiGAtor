"""Build the paper's performance tables from the result CSVs written by reproduce.py.

Table 1 (Graph 4) and Supplementary Table S2 (Graph 5): mean ± s.d. over seeds of AUROC, accuracy, precision, recall,
F1 and MCC for every method and split protocol; bold = best, underline = second best. Methods whose MCC is ~0
(degenerate all-positive classifiers) are not ranked on the threshold-dependent metrics.
Also writes absolute-AUROC tables for all graphs (S3), ablations (S6) and the time-based split (S7).
usage: python analysis/make_tables.py --results results --out results/tables
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="results/tables")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
MET = [("test_auroc", "AUROC"), ("test_accuracy", "Accuracy"), ("test_precision", "Precision"), ("test_recall", "Recall"),
       ("test_f1", "F1"), ("test_mcc", "MCC")]
LABEL = {"GraphFree": "Graph-free", "GCN": "GCN", "GATv2": "GATv2", "SRMA": "SRMA", "SRGA": "SRGA", "HOGCN": "HOGCN",
         "SkipGNN": "SkipGNN", "ResMGCN_published_decoder": "ResMGCN", "Ensemble": "Ensemble"}
ORDER = ["Ensemble", "SRMA", "SRGA", "GATv2", "GCN", "Graph-free", "HOGCN", "SkipGNN", "ResMGCN"]
PROT = [("random", "Random split"), ("gene", "Unseen genes"), ("disease", "Unseen diseases"), ("both", "Both unseen")]


def load(pattern):
    """Read result CSVs; the graph (G1..G6) is taken from the file name (results/<step>/<G>[_<backbone>].csv)."""
    fs = glob.glob(os.path.join(a.results, pattern))
    dfs = []
    for f in fs:
        d = pd.read_csv(f)
        g = os.path.basename(f).split("_")[0].split(".")[0]
        d["G"] = g
        d["run_set"] = os.path.basename(f)[:-4]   # e.g. G5_GCN for ablations
        if "name" in d:   # run names are "<entry>" or "<G>-<entry>"
            d["name"] = g + "-" + d["name"].astype(str).str.replace(r"^G\d-", "", regex=True)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def table(df, graph):
    df = df.assign(method=df["name"].str.split("-", n=1).str[1].map(LABEL)).dropna(subset=["method"])
    out = []
    for mode, plabel in PROT:
        d = df[df.split_mode == mode]
        if d.empty: continue
        g = d.groupby("method")[[m for m, _ in MET]].agg(["mean", "std"])
        for m, mlabel in MET:
            col = g[m]
            rankable = col.index if m == "test_auroc" else [k for k in col.index if g.loc[k, ("test_mcc", "mean")] > 0.05]
            top = col.loc[rankable, "mean"].round(3).sort_values(ascending=False)
            for meth in [o for o in ORDER if o in col.index]:
                s = f"{col.loc[meth, 'mean']:.3f} ± {col.loc[meth, 'std']:.3f}"
                if meth in rankable and len(top) and round(col.loc[meth, "mean"], 3) == top.iloc[0]: s = f"**{s}**"
                elif meth in rankable and len(top) > 1 and round(col.loc[meth, "mean"], 3) == top.iloc[1]: s = f"<u>{s}</u>"
                out.append(dict(graph=graph, protocol=plabel, method=meth, metric=mlabel, value=s))
    t = pd.DataFrame(out)
    return t.pivot_table(index=["protocol", "method"], columns="metric", values="value", aggfunc="first", sort=False)[[l for _, l in MET]]


def md(t):
    h = ["Protocol", "Method"] + list(t.columns)
    L = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    L += ["| " + " | ".join(list(i) + [str(v) for v in r]) + " |" for i, r in zip(t.index, t.values)]
    return "\n".join(L) + "\n"


bench, base = load("benchmark/*.csv"), load("baselines/*.csv")
ens = load("ensemble/ensemble_metrics.csv")
for graph, tname in [("G4", "Table1_G4"), ("G5", "TableS2_G5")]:
    parts = [x[x["name"].str.startswith(graph + "-")] for x in (bench, base) if len(x)]
    if graph == "G4" and len(ens):
        parts.append(ens[ens.model == "Ensemble"].assign(name="G4-Ensemble"))
    if not parts: continue
    t = table(pd.concat(parts, ignore_index=True), graph)
    t.to_csv(os.path.join(a.out, tname + ".csv")); open(os.path.join(a.out, tname + ".md"), "w").write(md(t))
    print(tname, t.shape)
allr = pd.concat([x for x in (bench, base) if len(x)], ignore_index=True) if len(bench) or len(base) else pd.DataFrame()
if len(allr):
    allr.groupby(["G", "name", "split_mode"]).test_auroc.agg(["mean", "std", "count"]).round(4).to_csv(
        os.path.join(a.out, "TableS3_all_graphs_auroc.csv"))
abl = load("ablations/*.csv")
if len(abl):
    abl.groupby(["run_set", "name", "split_mode"]).test_auroc.agg(["mean", "std", "count"]).round(4).to_csv(
        os.path.join(a.out, "TableS6_ablations_auroc.csv"))
tmp = load("temporal/*.csv")
if len(tmp):
    cols = [c for c in tmp.columns if c.startswith("test_") and tmp[c].dtype != object]
    tmp.groupby("name")[cols].agg(["mean", "std"]).round(4).to_csv(os.path.join(a.out, "TableS7_temporal.csv"))
print("tables written to", a.out)
