"""Sweep driver for the v3 encoder.

The graph file and the UniRef clustering are loaded once and reused across
every configuration in the sweep; both are functions of the input files alone,
so this is exact and removes the dominant per-run cost on the larger graphs.

Each entry of SWEEPS is a name and a dict of overrides applied to a base
config. Results are appended to a CSV as they complete, so an interrupted
sweep still leaves usable rows.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
import traceback

from gladigator.config import RunConfig
from gladigator.data import build_uniref_clusters, load_graph, make_splits
from gladigator.train import run

FIELDS = ["graph", "name", "split_mode", "seed", "arch", "test_auroc", "test_ap", "test_f1",
          "test_accuracy", "test_balanced_accuracy", "test_precision", "test_recall",
          "test_specificity", "test_mcc", "test_threshold",
          "auroc_at_1to10", "ap_at_1to10", "f1_at_1to10", "mcc_at_1to10", "precision_at_100_1to100", "baseline_adamic_adar", "baseline_common_neighbours",
          "unseen_gene_seen_disease_auroc", "unseen_gene_unseen_disease_auroc",
          "seen_both_auroc", "seen_gene_unseen_disease_auroc", "n_test_strata", "temporal_gg", "test_by_degree", "auroc_at_1to100", "ap_at_1to100", "hits_at_10", "mrr",
          "sem_branch_auroc", "val_auroc", "auroc_dis_with_dd", "auroc_dis_without_dd",
          "n_pairs_dis_with_dd", "n_pairs_dis_without_dd", "test_dis_frac_no_DD", "test_gene_frac_no_GD", "test_gene_frac_isolated",
          "test_dis_frac_no_GD", "test_dis_frac_isolated", "train_gene_frac_no_GD",
          "train_dis_frac_no_GD", "sim_genes_masked", "sim_diseases_masked", "sim_pairs_doubly_cold",
          "best_epoch", "seconds", "overrides"]


def _get(d, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


# Fields make_splits actually reads. Two configurations that agree on all of
# them produce byte-identical splits, negatives and message-passing graphs, so
# the result can be reused; rebuilding it costs ~90 s on Graph 2, which is
# otherwise paid once per grid entry for no reason.
SPLIT_KEY_FIELDS = ("split_ratios", "split_mode", "leaky_split", "neg_ratio",
                    "negative_mode", "negatives_within_split", "dd_mode",
                    "dd_jaccard_min", "onto_dd_path", "onto_dd_min_sim", "onto_dd_max_sim", "onto_dd_permute",
                    "onto_dd_exclude_name", "eval_neg_ratios", "ablate_relations", "seed",
                    "temporal_years_gd", "temporal_years_gg", "temporal_train_end", "temporal_val_end",
                    "temporal_undated", "knn_k")


def split_key(cfg: RunConfig):
    return tuple(tuple(v) if isinstance(v, (list, tuple)) else v
                 for v in (getattr(cfg, f) for f in SPLIT_KEY_FIELDS))


def _round(v, nd: int = 4):
    return round(float(v), nd) if isinstance(v, (int, float)) else v


def flatten(name: str, cfg: RunConfig, res: dict, overrides: dict) -> dict:
    tb = res.get("test_balanced", {})
    base = res.get("test_topological_baselines", {})
    strata = res.get("test_strata", {})
    imb = res.get("test_imbalanced", {})
    rank = res.get("test_ranking", {})
    return {
        "graph": os.path.basename(cfg.graph).replace(".pt", ""),
        "name": name,
        "split_mode": cfg.split_mode,
        "seed": cfg.seed,
        "arch": cfg.arch,
        "test_auroc": round(float(tb.get("auroc", float("nan"))), 4),
        "test_ap": round(float(tb.get("ap", float("nan"))), 4),
        "test_f1": round(float(tb.get("f1", float("nan"))), 4),
        "test_accuracy": round(float(tb.get("accuracy", float("nan"))), 4),
        "test_balanced_accuracy": _round(tb.get("balanced_accuracy")),
        "test_precision": _round(tb.get("precision")),
        "test_recall": _round(tb.get("recall")),
        "test_specificity": _round(tb.get("specificity")),
        "test_mcc": _round(tb.get("mcc")),
        "test_threshold": _round(tb.get("threshold")),
        "auroc_at_1to10": _round(_get(imb, "1:10", "auroc")),
        "ap_at_1to10": _round(_get(imb, "1:10", "ap")),
        "f1_at_1to10": _round(_get(imb, "1:10", "f1")),
        "mcc_at_1to10": _round(_get(imb, "1:10", "mcc")),
        "precision_at_100_1to100": _round(_get(imb, "1:100", "precision@100")),
        "baseline_adamic_adar": _round(_get(base, "adamic_adar", "auroc")),
        "baseline_common_neighbours": _round(_get(base, "common_neighbors", "auroc")),
        "unseen_gene_seen_disease_auroc": _round(_get(strata, "unseen_gene_seen_disease", "auroc")),
        "unseen_gene_unseen_disease_auroc": _round(
            _get(strata, "unseen_gene_unseen_disease", "auroc")),
        "seen_both_auroc": _round(_get(strata, "seen_gene_seen_disease", "auroc")),
        "seen_gene_unseen_disease_auroc": _round(_get(strata, "seen_gene_unseen_disease", "auroc")),
        "n_test_strata": json.dumps({k: int(v.get("n", 0)) for k, v in (strata or {}).items()}),
        "temporal_gg": json.dumps(_get(res, "split_stats", "temporal_gg", default=None)),
        "test_by_degree": json.dumps(res.get("test_by_degree")),
        "auroc_at_1to100": _round(_get(imb, "1:100", "auroc")),
        "ap_at_1to100": _round(_get(imb, "1:100", "ap")),
        "hits_at_10": _round(_get(rank, "hits@10")),
        "mrr": _round(_get(rank, "mrr")),
        "sem_branch_auroc": _round(_get(res, "test_balanced_sem_branch_only", "auroc")),
        "val_auroc": _round(_get(res, "val_best", "auroc")),
        "auroc_dis_with_dd": _get(res, "test_by_dd_support", "with_dd", "auroc"),
        "auroc_dis_without_dd": _get(res, "test_by_dd_support", "without_dd", "auroc"),
        "n_pairs_dis_with_dd": _get(res, "test_by_dd_support", "with_dd", "n_pairs"),
        "n_pairs_dis_without_dd": _get(res, "test_by_dd_support", "without_dd", "n_pairs"),
        "test_dis_frac_no_DD": _get(res, "structural_support", "test_diseases", "frac_no_DD"),
        "test_gene_frac_no_GD": _get(res, "structural_support", "test_genes", "frac_no_GD"),
        "test_gene_frac_isolated": _get(res, "structural_support", "test_genes", "frac_isolated"),
        "test_dis_frac_no_GD": _get(res, "structural_support", "test_diseases", "frac_no_GD"),
        "test_dis_frac_isolated": _get(res, "structural_support", "test_diseases", "frac_isolated"),
        "train_gene_frac_no_GD": _get(res, "structural_support", "train_genes", "frac_no_GD"),
        "train_dis_frac_no_GD": _get(res, "structural_support", "train_diseases", "frac_no_GD"),
        "sim_genes_masked": _get(res, "cold_sim_realised", "frac_supervised_genes_masked"),
        "sim_diseases_masked": _get(res, "cold_sim_realised", "frac_supervised_diseases_masked"),
        "sim_pairs_doubly_cold": _get(res, "cold_sim_realised", "frac_supervised_pairs_doubly_cold"),
        "best_epoch": res.get("best_epoch"),
        "seconds": res.get("seconds"),
        "overrides": json.dumps(overrides, sort_keys=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--uniref", required=True)
    ap.add_argument("--name", default="Graph2")
    ap.add_argument("--split-modes", default="gene")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--grid", required=True, help="path to a JSON list of {name, overrides}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-dir", default="results/sweep")
    ap.add_argument("--json-dir", default="", help="also write each run's full result dict (gzip JSON)")
    args = ap.parse_args()

    with open(args.grid) as fh:
        grid = json.load(fh)

    t0 = time.time()
    bundle = load_graph(args.graph)
    clusters = build_uniref_clusters(args.uniref, bundle)
    print(f"[load] {args.graph} in {time.time() - t0:.0f}s", flush=True)
    split_cache = {}

    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for mode in args.split_modes.split(","):
            for seed in (int(s) for s in args.seeds.split(",")):
                for entry in grid:
                    ov = entry["overrides"]
                    cfg = RunConfig(graph=args.graph, uniref=args.uniref,
                                    name=f"{args.name}-{entry['name']}",
                                    split_mode=mode, seed=seed, epochs=args.epochs,
                                    patience=args.patience, out_dir=args.out_dir,
                                    save_predictions=False, verbose=False)
                    for k, v in ov.items():
                        if not hasattr(cfg, k):
                            raise KeyError(f"unknown config field {k!r}")
                        setattr(cfg, k, v)
                    tag = f"{entry['name']}/{mode}/s{seed}"
                    key = split_key(cfg)
                    if key not in split_cache:
                        split_cache.clear()          # one entry is enough; these are large
                        split_cache[key] = make_splits(bundle, clusters, cfg)
                    try:
                        res = run(copy.copy(cfg), bundle=bundle, clusters=clusters,
                                  splits=split_cache[key])
                    except Exception:
                        print(f"[fail] {tag}\n{traceback.format_exc()}", flush=True)
                        continue
                    row = flatten(entry["name"], cfg, res, ov)
                    if args.json_dir:
                        import gzip as _gz
                        os.makedirs(args.json_dir, exist_ok=True)
                        slim = {k: v for k, v in res.items() if k != "history"}
                        fn = f"{args.name}__{entry['name']}__{mode}__s{seed}.json.gz".replace("/", "_")
                        with _gz.open(os.path.join(args.json_dir, fn), "wt") as jf:
                            json.dump(slim, jf, default=str)
                    w.writerow(row)
                    fh.flush()
                    print(f"[ok] {tag:38s} AUROC {row['test_auroc']:.4f}  "
                          f"AP {row['test_ap']:.4f}  AA {row['baseline_adamic_adar']}  "
                          f"({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
