#!/usr/bin/env python
"""Reproduce every experiment of the GLaDiGAtor paper with one command per step.

  python reproduce.py data                                  # graphs + derived data into data/
  python reproduce.py benchmark  --graph G4 --gpu 0         # 5 GLaDiGAtor models x 4 protocols x 4 seeds
  python reproduce.py baselines  --graph G4 --gpu 0         # SkipGNN, HOGCN, ResMGCN (own featurisation)
  python reproduce.py ablations  --graph G5 --backbone GCN  # component ablations + ontology permutation control
  python reproduce.py temporal   --gpu 0                    # time-based split (train <=2014, test 2017-2019)
  python reproduce.py ensemble   --gpu 0                    # per-pair scores of the 4 variants + ensemble metrics
  python reproduce.py final      --gpu 0                    # models for prospective use + weight export
  python reproduce.py prospective                           # rank all unobserved pairs, filter candidates
  python reproduce.py tables                                # Table 1, Supplementary Tables (from results/)
  python reproduce.py figures                               # Figures 1-5 and S1-S4 (from figures/*.csv)
  python reproduce.py all        --gpu 0                    # everything above, in order

Add --dry-run to print the commands without running them, --seeds 0 for a quick single-seed run,
--protocols random,gene to restrict the split protocols,
and --epochs 10 for a smoke test.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHS = {"G1": "GLaDiGAtor_graph1.pt", "G2": "GLaDiGAtor_graph2.pt", "G3": "GLaDiGAtor_graph3.pt", "G4": "GLaDiGAtor_graph4.pt",
          "G5": "GLaDiGAtor_graph5.pt", "G6": "GLaDiGAtor_graph6.pt"}
PROTOCOLS = "random,gene,disease,both"


def sh(cmd, a, env_extra=None):
    print("$", cmd, flush=True)
    if a.dry_run:
        return
    env = dict(os.environ, PYTHONPATH=HERE)
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.deterministic:
        env["GLADIGATOR_DETERMINISTIC"] = "1"
    env.update(env_extra or {})
    r = subprocess.run(cmd, shell=True, cwd=HERE, env=env)
    if r.returncode:
        sys.exit(r.returncode)


def sweep(a, graph, config, out, protocols=None, seeds=None):
    os.makedirs(os.path.dirname(os.path.join(HERE, out)), exist_ok=True)
    tag = out.replace(".csv", "")
    sh(f"{sys.executable} -u sweep_v3.py --graph data/graphs/{GRAPHS[graph]} --uniref data/graphs/GeneFeatures_Uniref50.csv "
       f"--name {graph} --split-modes {protocols or a.protocols} --seeds {seeds or a.seeds} --epochs {a.epochs} --patience {a.patience} "
       f"--grid {config} --out {out} --json-dir {tag}_json", a)


def step(name, a):
    if name == "data":
        sh(f"{sys.executable} scripts/get_data.py", a)
    elif name == "benchmark":
        for g in a.graphs:
            sweep(a, g, f"configs/benchmark/{g}.json", f"results/benchmark/{g}.csv")
    elif name == "baselines":
        for g in a.graphs:
            sweep(a, g, f"configs/baselines/{g}.json", f"results/baselines/{g}.csv")
    elif name == "ablations":
        for g in a.graphs:
            for b in a.backbones:
                sweep(a, g, f"configs/ablations/{g}_{b}.json", f"results/ablations/{g}_{b}.csv")
    elif name == "temporal":
        sweep(a, "G4", "configs/temporal/G4.json", "results/temporal/G4.csv", protocols="temporal")
        sweep(a, "G4", "configs/temporal/G4_sensitivity.json", "results/temporal/G4_sensitivity.csv", protocols="temporal")
    elif name == "ensemble":
        sweep(a, "G4", "configs/ensemble/G4.json", "results/ensemble/G4.csv")
        sweep(a, "G4", "configs/ensemble/G4_temporal.json", "results/ensemble/G4_temporal.csv", protocols="temporal")
        sh(f"{sys.executable} analysis/ensemble_metrics.py --json-dirs results/ensemble/G4_json results/ensemble/G4_temporal_json "
           f"--out results/ensemble/ensemble_metrics.csv", a)
    elif name == "final":
        sweep(a, "G4", "configs/final/G4.json", "results/final/G4.csv", protocols="random", seeds="0,1")
        sh(f"{sys.executable} scripts/export_weights.py --ckpt-dir results/final_models --configs configs/final/G4.json --out weights", a)
    elif name == "prospective":
        sh(f"{sys.executable} score_all.py results/prospective_top.tsv.gz 300000 results/final_models/*/*.pt", a)
        sh(f"{sys.executable} prospective/pros_pipeline.py", a)
    elif name == "figures":
        sh(f"{sys.executable} figures/make_figures.py", a)
    elif name == "tables":
        sh(f"{sys.executable} analysis/make_tables.py --results results --out results/tables", a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["data", "benchmark", "baselines", "ablations", "temporal", "ensemble", "final",
                                     "prospective", "tables", "figures", "all"])
    ap.add_argument("--graph", default="all", help="G1..G6 or 'all' (benchmark, baselines); G2,G4,G5 for ablations")
    ap.add_argument("--backbone", default="all", help="GCN, GATv2 or all (ablations)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--protocols", default=PROTOCOLS)
    ap.add_argument("--epochs", type=int, default=250, help="training epochs (paper: 250)")
    ap.add_argument("--patience", type=int, default=60, help="early-stopping patience in epochs (paper: 60)")
    ap.add_argument("--deterministic", action="store_true", help="request deterministic GPU kernels (slower)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    abl = a.step == "ablations"
    a.graphs = (["G2", "G4", "G5"] if abl else list(GRAPHS)) if a.graph == "all" else a.graph.split(",")
    a.backbones = ["GCN", "GATv2"] if a.backbone == "all" else a.backbone.split(",")
    steps = ["data", "benchmark", "baselines", "ablations", "temporal", "ensemble", "final", "prospective", "tables"] \
        if a.step == "all" else [a.step]
    for s in steps:
        if a.step == "all":
            a.graphs = ["G2", "G4", "G5"] if s == "ablations" else list(GRAPHS)
        step(s, a)


if __name__ == "__main__":
    main()
