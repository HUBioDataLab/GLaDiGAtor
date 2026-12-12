# Third-party data, models and licences

The MIT License in [LICENSE](LICENSE) applies to the **source code** of this repository only. It does not apply to
data. The data files in `data/` and the graphs, features, derived tables and trained models archived at Zenodo
(<https://doi.org/10.5281/zenodo.25097015>) are derived from the third-party resources listed below. Because the
gene–disease associations are derived from DisGeNET v7.0, these data files and models are distributed under the
**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0)**
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>). Users of the data must also comply with the terms of each
original resource.

## Resources used

| Resource | Used for | Files in this project | Licence or terms of the original resource |
|---|---|---|---|
| DisGeNET v7.0 (<https://www.disgenet.org>) | Gene–disease associations of Graphs 1–5; first-publication years of associations; disease names | `GLaDiGAtor_graph1–5.pt`, `gd_years.tsv`, `disease_names.tsv` (Zenodo); `data/temporal/gd_years.tsv`, `data/disease_names.tsv` | CC BY-NC-SA 4.0. The DisGeNET export used to build the graphs is **not** redistributed; obtain it from DisGeNET. |
| BioGRID (<https://thebiogrid.org>) | Protein–protein interactions; their first-publication years | all graphs; `gg_years.tsv` (Zenodo) | MIT License, as stated on the BioGRID download site |
| Open Graph Benchmark, ogbl-biokg (<https://ogb.stanford.edu>) | Protein–disease edges of Graph 6 | `GLaDiGAtor_graph6.pt` (Zenodo) | CC0, as stated in the OGB documentation |
| MONDO Disease Ontology (<https://mondo.monarchinitiative.org>) | Ontology-derived disease–disease relation | `onto_dd_G1–G6.tsv.gz` | CC BY 4.0 |
| Human Phenotype Ontology (<https://hpo.jax.org>) | Ontology-derived disease–disease relation | `onto_dd_G1–G6.tsv.gz` | Freely available under the HPO terms of use: the HPO Consortium must be acknowledged, and HPO files must not be altered. HPO files are not redistributed here; only similarity scores computed from them are. |
| Medical Subject Headings, MeSH (<https://www.nlm.nih.gov/mesh>) | Ontology-derived disease–disease relation | `onto_dd_G1–G6.tsv.gz` | U.S. National Library of Medicine terms and conditions for MeSH |
| NCBI MedGen and Gene (<https://www.ncbi.nlm.nih.gov>) | Mapping of disease concepts; gene aliases and disease synonyms for the literature search | not redistributed | NCBI website and data usage policies |
| UniProt UniRef50 (<https://www.uniprot.org>) | Homology-disjoint gene partitions | not redistributed | CC BY 4.0 |
| UMLS concept identifiers | Disease identifiers, as distributed by DisGeNET | all files with disease identifiers | Use of the UMLS Metathesaurus itself is subject to the UMLS Metathesaurus License of the U.S. National Library of Medicine. |
| ProtT5-XL-UniRef50 (ProtTrans, <https://github.com/agemagician/ProtTrans>) | 1,024-dimensional gene (protein) features | `GeneFeatures_Uniref50.csv`, all graphs | Embeddings computed with the published model; see the ProtTrans repository for the model licence. |
| BioBERT v1.1 (<https://github.com/dmis-lab/biobert>) | 768-dimensional disease features | all graphs | Embeddings computed with the published model; see the BioBERT repository for the model licence. |

## Required acknowledgements

- This product uses the Human Phenotype Ontology (release 2026-09-01). Find out more at <https://hpo.jax.org>.
- Ontology relations were built with MONDO release 2026-12-01 and MeSH 2026.
- Please cite DisGeNET, BioGRID and the other resources as listed in the reference list of the accompanying article.

## No warranty

The third-party data are provided as obtained from their sources and as processed by the authors, without any
warranty of correctness or fitness for a particular purpose. Predictions are computational hypotheses for research
use and are not intended for clinical diagnosis or treatment decisions.
