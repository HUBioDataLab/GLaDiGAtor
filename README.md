# GLaDiGAtor: Graph Learning-based Disease–Gene Associator

**G**raph **L**earning-b**a**sed **Di**sease–**G**ene **A**ssocia**tor** predicts gene–disease associations (GDAs) on a
heterogeneous graph of genes, diseases, gene–disease associations (DisGeNET), protein–protein interactions (BioGRID)
and ontology-derived disease–disease relations (MONDO, HPO, MeSH). Genes are described by ProtT5-XL-UniRef50 protein
embeddings and diseases by BioBERT embeddings of their names and definitions.

![The GLaDiGAtor framework](docs/figures/GLaDiGAtor_framework.png)

*The GLaDiGAtor framework. (a) Inputs and the heterogeneous graph: ProtT5-XL gene features, BioBERT disease
features, BioGRID protein–protein, ontology disease–disease and training gene–disease relations. (b) Two-pathway
encoder–decoder: a graph-free semantic pathway scores every pair from the language-model features, and a relational
pathway (three relational layers with per-node relation gating and jumping knowledge) refines that score; cold-start
simulation hides the gene–disease edges of 30% of genes and diseases in each training epoch. (c) The four exchangeable
message functions. (d) Leakage-controlled evaluation protocols: Random split, Unseen genes, Unseen diseases, Both
unseen and Time-based split.*

GLaDiGAtor is a framework with four exchangeable message functions:

| Variant | Message function |
|---|---|
| `gcn` | Graph convolution: degree-normalised sum of neighbour messages |
| `gatv2` | GATv2 attention: learned neighbour weights that sum to one |
| `srma` | Support-routed multi-aggregator: mean, max, standard deviation and a degree-scaled mean; the node's support (log-degree) also enters the relation gate |
| `srga` | Support-gated SRMA + GATv2: a gate on node support mixes SRMA and GATv2 messages |
| `ensemble` | Mean probability of the four variants (2 seeds each, 8 models); **recommended** |

The ensemble is the released predictor. On Graph 4 it improves on the best single variant under every evaluation
protocol (AUROC: Random split 0.889, Unseen genes 0.716, Unseen diseases 0.842, Both unseen 0.672, Time-based split 0.660).

---

## Data and models

Trained weights, graphs and derived data: Zenodo, DOI [10.5281/zenodo.25097015](https://doi.org/10.5281/zenodo.25097015)
(https://zenodo.org/records/25097015). `predict.py --download` and `reproduce.py data` fetch the files from there and
verify their SHA-256 checksums. The DisGeNET v7.0 export (`AllGeneDiseaseLinkedData40.csv`) is not redistributed; download it
from https://www.disgenet.org and place it at `data/disgenet/` (needed only for the prospective step and for rebuilding
publication years).

## 1. Installation

```bash
git clone https://github.com/HUBioDataLab/GLaDiGAtor.git
cd GLaDiGAtor
conda create -n gladigator python=3.11 -y && conda activate gladigator
pip install torch                       # choose the CUDA/CPU build for your machine: https://pytorch.org
pip install torch_geometric
pip install -r requirements.txt
```

Inference runs on CPU (8 GB RAM is sufficient). Training needs a GPU with ≥24 GB memory for Graphs 1–4.

## 2. Download the trained models

```bash
python predict.py --download            # 8 weight packages (~250 MB) + Graph 4 (~0.6 GB) into weights/ and data/graphs/
```

Every file is checked against the SHA-256 in `weights/manifest.json`. A weight package (`gladigator-weights-v1`) holds
the model configuration, the state dict, the precomputed node embeddings `z` (fp16), the validation-selected
decision threshold and the training associations, so prediction needs no message passing and no GPU.

## 3. Predict in one line

```bash
# diseases most likely associated with a gene (ensemble, top 20)
python predict.py --gene DNAAF2 --top 20

# genes most likely associated with a disease (UMLS CUI or exact DisGeNET name)
python predict.py --disease "Kartagener Syndrome" --top 50
python predict.py --disease C0022521 --top 50

# score specific gene x disease combinations
python predict.py --gene NPHP4 CNGB3 --disease C0022680 "Kartagener Syndrome"

# score a list of pairs with one variant and save the result
printf "NPHP4\tC0022680\nABCA4\tC0035334\n" > my_pairs.tsv
python predict.py --pairs my_pairs.tsv --model srma --out my_scores.tsv

# any variant: ensemble (default) | gcn | gatv2 | srma | srga
python predict.py --gene TNNI3 --model gatv2 --top 10 --include-known
```

Output columns:

| Column | Meaning |
|---|---|
| `probability` | Predicted association probability (ensemble: mean over the 8 models) |
| `percentile` | Rank of the score among 1,000,000 random gene–disease pairs (0.999 = top 0.1 %) |
| `known` | `True` if the pair is a DisGeNET association used for training |
| `p_<model>` | Per-model probabilities (written with `--out`) |

Known associations are excluded from rankings unless `--include-known` is given. Predictions are available for the
14,185 genes and 21,220 diseases of Graph 4; `data/disease_names.tsv` lists the disease CUIs and names.

## 4. Python API

```python
from gladigator.inference import Predictor

# ensemble of all 8 models; model="gcn" | "gatv2" | "srma" | "srga" loads a single variant (both seeds)
p = Predictor.from_dir("weights", "data/graphs/GLaDiGAtor_graph4.pt", model="ensemble", device="cpu")

top = p.rank_diseases("DNAAF2", top=20)                 # pandas DataFrame
print(top[["disease_cui", "disease_name", "probability", "percentile"]])

genes = p.rank_genes("Kartagener Syndrome", top=50)      # name or CUI
scores = p.score_pairs([("NPHP4", "C0022680"), ("ABCA4", "C0035334")])

# a single variant and a single seed
gcn0 = Predictor.from_dir("weights", "data/graphs/GLaDiGAtor_graph4.pt", model="gcn", seeds=[0])
```

Loading a weight package directly:

```python
import torch
pkg = torch.load("weights/GLaDiGAtor_SRMA_s0.pt", map_location="cpu", weights_only=False)
pkg.keys()        # format, variant, seed, config, state_dict, z, threshold, known_pairs
pkg["config"]     # all hyper-parameters (gladigator.config.Config fields)
```

## 5. Reproduce the paper

All experiments run through `sweep_v3.py` with the JSON configurations in `configs/`. `reproduce.py` wraps each step in
a single command; add `--dry-run` to see the exact commands, `--gpu N` to select a GPU and `--seeds 0` for a quick
single-seed run.

```bash
python reproduce.py data                                 # download graphs, features and derived data (data/manifest.json)
python reproduce.py benchmark  --graph G4 --gpu 0        # Graph-free, GCN, GATv2, SRMA, SRGA; 4 protocols x 4 seeds
python reproduce.py baselines  --graph G4 --gpu 0        # SkipGNN, HOGCN, ResMGCN with their own featurisation
python reproduce.py ablations  --graph G5 --backbone GCN # component ablations and the ontology permutation control
python reproduce.py temporal   --gpu 0                   # time-based split (train <=2014, validate 2015-16, test 2017-19)
python reproduce.py ensemble   --gpu 0                   # per-pair scores of the 4 variants + ensemble metrics/strata
python reproduce.py final      --gpu 0                   # models for prospective use; exports weights/ packages
python reproduce.py prospective                          # score all unobserved pairs; candidate filtering
python reproduce.py tables                               # Table 1, Table S2, S3, S6, S7 from results/
python reproduce.py figures                              # Figures 1-5 and S1-S4 from the result tables in figures/
python reproduce.py all        --gpu 0                   # everything, in order
```

| Paper item | Command | Output |
|---|---|---|
| Table 1 (Graph 4), Table S2 (Graph 5) | `benchmark`, `baselines`, `ensemble`, `tables` | `results/tables/Table1_G4.md`, `TableS2_G5.md` |
| Fig. 2a–e, Fig. S2, Table S3 | `benchmark --graph all`, `baselines --graph all` | `results/benchmark/*.csv`, `results/baselines/*.csv` |
| Fig. 2f–g (time-based split, ensemble) | `temporal`, `ensemble` | `results/temporal/`, `results/ensemble/ensemble_metrics.csv` |
| Fig. 3, Fig. S4, Table S6 (ablations) | `ablations --graph G4,G5` | `results/ablations/*.csv` |
| Fig. 4 (variant analyses) | `benchmark --graph all` | `results/benchmark/*.csv` |
| Fig. 5, Table S9 (prospective) | `final`, `prospective`; literature search in `prospective/` | `results/prospective/` |

Approximate cost on one 24–48 GB GPU: one Graph 4 run takes 2–10 min, `benchmark --graph G4` (80 runs) a few
GPU-hours, and `all` several GPU-days. The four protocols are:

* `random` – random split of associations (transductive);
* `gene` / `disease` / `both` – test associations involve genes, diseases or both that have no training associations
  (their associations are removed from the training graph);
* `temporal` – associations first reported up to 2014 train, 2015–2016 validate, 2017–2019 test.

### Seeds and determinism

All reported experiments use seeds **0, 1, 2 and 3** (`--seeds 0,1,2,3`, the default of `reproduce.py`); the released
models use seeds **0 and 1** (`configs/final/G4.json`, files `GLaDiGAtor_<variant>_s<seed>.pt`). The seed is stored in
every result row (`seed` column), every per-run JSON (`config.seed`) and every weight package (`pkg["seed"]`).

`gladigator.train.set_seed` fixes the Python, NumPy and PyTorch (CPU and CUDA) generators, and every stochastic step
derives its own generator from the run seed: the train/validation/test split (`seed`), negative sampling, cold-start
simulation masks, random replacement vectors in the feature ablations, the ontology permutation control
(`seed + 7919`) and node2vec walks for the baselines. The same seed therefore gives the same split for every model,
which is what makes the seed-paired tests in the paper valid. GPU message passing uses atomic scatter operations, so
repeated runs on a GPU can differ in the third or fourth decimal of AUROC; `python reproduce.py ... --deterministic`
(or `GLADIGATOR_DETERMINISTIC=1`) requests deterministic kernels where PyTorch provides them.

### Running one configuration directly

```bash
python sweep_v3.py --graph data/graphs/GLaDiGAtor_graph4.pt --uniref data/graphs/GeneFeatures_Uniref50.csv \
    --name G4 --grid configs/benchmark/G4.json --split-modes gene --seeds 0 --epochs 250 --patience 60 \
    --out results/my_run.csv --json-dir results/my_run_json
```

A grid file is a list of `{"name": ..., "overrides": {...}}` entries; overrides are fields of
`gladigator/config.py::Config` (e.g. `"arch": "v3"`, `"v3_conv": "srma"`, `"use_lm_features": false`).

## 6. Data preparation from primary sources

The derived files in `data/` can be rebuilt:

```bash
# 1) download MONDO, HPO, MeSH and MedGen releases (with a provenance manifest) and report coverage
python ontology_build/fetch_ontologies.py --graph data/graphs/GLaDiGAtor_graph4.pt --out-dir data/ontology/raw --mesh-year 2026
python ontology_build/crosswalk_coverage.py --graph data/graphs/GLaDiGAtor_graph4.pt --ont-dir data/ontology/raw --repo-source <DisGeNET source-files dir>
python ontology_build/coverage_bridges.py --graph data/graphs/GLaDiGAtor_graph4.pt --ont-dir data/ontology/raw

# 2) map graph diseases into the hierarchies and build the merged simGIC relation (k = 10, similarity >= 0.4)
i=1
for G in GLaDiGAtor_graph1 GLaDiGAtor_graph2 GLaDiGAtor_graph3 GLaDiGAtor_graph4 GLaDiGAtor_graph5 GLaDiGAtor_graph6; do
  python ontology_build/build_onto_dd_v2.py --graph data/graphs/$G.pt --ont-dir data/ontology/raw --out data/ontology/onto_dd_G$i.tsv.gz
  i=$((i+1))
done
```

The publication-year tables `data/temporal/gd_years.tsv` (first and last DisGeNET evidence year of each association)
and `gg_years.tsv` (BioGRID interactions) are distributed with the repository. They can be rebuilt from the DisGeNET and
BioGRID source files and PubMed publication dates (NCBI E-utilities); the rebuilt tables are identical to the shipped ones:

```bash
# arguments: graph folder, DisGeNET/BioGRID source-files folder, folder with disgenet_dump/
mkdir -p rebuild && cd rebuild
python ../temporal_build/temporal_feasibility.py ../data/graphs <source-files dir> <ontology raw dir>   # -> gd_years.tsv, gg_years.tsv
```

The graphs themselves (Graph 1–4 at DisGeNET score thresholds 0.9, 0.5, 0.1 and 0.05; Graph 5 = the curated SkipGNN
benchmark; Graph 6 = the OGB comparison graph) are distributed as `.pt` files (`data/manifest.json`).

## 7. Repository layout

```
predict.py              one-line inference (CLI)
reproduce.py            one-line reproduction of every experiment
sweep_v3.py             experiment runner (grid x split protocols x seeds)
score_all.py            score all gene-disease pairs with trained models
gladigator/             model, data, training, metrics, baselines and inference code
configs/                benchmark/, baselines/, ablations/, temporal/, ensemble/, final/
analysis/               ensemble metrics and paper tables
figures/                make_figures.py redraws Figures 1-5 and S1-S4 from the paper's result tables (included)
prospective/            candidate filtering and literature validation
ontology_build/, temporal_build/   derived-data construction
weights/                released model packages + manifest.json
data/                   graphs, ontology relations, publication years, disease names
```

## 8. Citation

If you use GLaDiGAtor, its models or its data, please cite the article and the data archive:

- Kuzucu, O. O. & Doğan, T. Graph representation learning for predicting disease genes beyond the known association
  graph. Manuscript submitted (2026).
- Kuzucu, O. O. & Doğan, T. GLaDiGAtor: trained models and data for leakage-controlled gene–disease association
  prediction (version 2.0). Zenodo <https://doi.org/10.5281/zenodo.25097015> (2026).

Please also cite the resources the data are built from (DisGeNET, BioGRID, MONDO, HPO, MeSH, ogbl-biokg, ProtTrans and
BioBERT); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## 9. License

### Source code: MIT License

The source code in this repository is released under the MIT License; the full text is in [LICENSE](LICENSE).

- **You may** use, copy, modify, merge, publish, distribute, sublicense and sell copies of the code, for academic or
  commercial purposes, and permit others to whom the code is furnished to do so.
- **You must** include the copyright notice and the permission notice of [LICENSE](LICENSE) in all copies or
  substantial portions of the code.
- **No warranty:** the software is provided "as is", without warranty of any kind, express or implied, including the
  warranties of merchantability, fitness for a particular purpose and noninfringement. In no event shall the authors or
  copyright holders be liable for any claim, damages or other liability arising from, out of or in connection with the
  software or its use.

### Data and trained models: CC BY-NC-SA 4.0

The MIT License does not cover data. The graphs, ontology relations, publication-year tables, disease names and trained
models (in `data/` and at Zenodo) are derived from third-party resources, including DisGeNET v7.0, and are distributed
under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>). Users must also comply with the terms of each original resource,
listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The DisGeNET export used to build the graphs is not
redistributed and must be obtained from DisGeNET.

### Intended use

GLaDiGAtor is a research tool. Its predictions are computational hypotheses and are not intended for clinical diagnosis
or treatment decisions.

### Contact

Tunca Doğan, Biological Data Science Lab, Department of Computer Engineering, Hacettepe University, Ankara, Türkiye
(tuncadogan@gmail.com).
