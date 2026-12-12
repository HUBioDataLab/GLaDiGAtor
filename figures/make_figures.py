"""Redraw the paper figures from the result tables in this folder.
usage (from the repository root or this folder):  python figures/make_figures.py   -> figures/figs/*.png, *.pdf
Inputs: tidy_all_runs.csv (all benchmark runs), ensemble_G4_fullmetrics.csv, temporal_G4_summary.csv,
temporal_G4_ensemble_strata.csv, ablations_abs_long.csv, pros/literature_validation_v2.csv (Table S9), pros/funnel.json.
Fig. 4 and Figs. S1-S2 also read G4_degree_strata_long.csv, h1strata.csv, ensemble_G4.csv and crossgraph_variants.csv."""
import os, sys, runpy
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
os.makedirs("figs", exist_ok=True)
runpy.run_path("fig1.py", run_name="__main__")
st = pd.read_csv("temporal_G4_ensemble_strata.csv"); st = st[st.model == "Ensemble"]
cols = ["seen_both_auroc", "unseen_gene_seen_disease_auroc", "seen_gene_unseen_disease_auroc", "unseen_gene_unseen_disease_auroc"]
ENS = pd.DataFrame({c: [st[c].mean(), st[c].std(ddof=1)] for c in cols}, index=["mean", "std"])
runpy.run_path("fig2.py", init_globals=dict(T=pd.read_csv("tidy_all_runs.csv", low_memory=False),
                                            EN=pd.read_csv("ensemble_G4_fullmetrics.csv"), ENS_STRATA=ENS), run_name="__main__")
for bb, out in [("GCN", "figs/Fig3_ablations.png"), ("GATv2", "figs/FigS4_ablations_GATv2.png")]:
    sys.argv = ["fig3_abs.py", bb, out]; runpy.run_path("fig3_abs.py", run_name="__main__")
runpy.run_path("fig5.py", run_name="__main__")
runpy.run_path("figS3.py", run_name="__main__")
for f in ["fig4.py", "figS1.py", "figS2.py"]:
    runpy.run_path(f, run_name="__main__")
print("figures written to", os.path.join(HERE, "figs"))
