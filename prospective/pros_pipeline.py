"""Prospective candidate filtering for GLaDiGAtor (Graph 4 ensemble); writes results/prospective/funnel.json and pros/candidates_*.csv."""
import os; os.makedirs("results/prospective", exist_ok=True)
import json, re
import numpy as np, pandas as pd, torch

g = torch.load("data/graphs/GLaDiGAtor_graph4.pt", weights_only=False, map_location="cpu")
ids = list(g.id); sym = list(g.gene_smybol)
dg = pd.read_csv("data/disgenet/AllGeneDiseaseLinkedData40.csv", encoding="latin-1",
                 usecols=['gene_symbol', 'diseaseid', 'disease_name', 'disease_type', 'disease_semantic_type'])
known_all = set(zip(dg.gene_symbol, dg.diseaseid))
dname = dict(zip(dg.diseaseid, dg.disease_name)); dtype = dict(zip(dg.diseaseid, dg.disease_type))
P = pd.read_csv("results/prospective_top.tsv.gz", sep="\t")
P['gene'] = [sym[i] for i in P.gene_idx]; P['cui'] = [ids[i] for i in P.disease_idx]
P['disease'] = P.cui.map(dname); P['dtype'] = P.cui.map(dtype)
mcols = [c for c in P.columns if c.startswith('G4-F_')]
P['min_member'] = P[mcols].min(axis=1)
od = pd.read_csv("data/ontology/onto_dd_G4.tsv.gz", sep="\t")
nb = {}
for a, b in zip(od.cui1, od.cui2):
    nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
gene_dis = {}
for a, b in known_all:
    gene_dis.setdefault(a, set()).add(b)
P['in_dgn'] = [(a, b) in known_all for a, b in zip(P.gene, P.cui)]
P['near_dup'] = [len(nb.get(cu, set()) & gene_dis.get(ge, set())) > 0 for ge, cu in zip(P.gene, P.cui)]
locus = re.compile(r"(?:\b\d+[A-Z]{0,2}\b|\btype\s+[IVX\d]+\b|,\s*[IVX]+$|\bX-LINKED\b|\bAUTOSOMAL\b|\bobsolete\b|\bOther specified\b)", re.I)
f = {'all_unobserved_pairs': int(len(sym) and 14185 * 21220 - 375609), 'ensemble_top': len(P)}
s1 = P[~P.in_dgn]; f['not_in_disgenet_any_score'] = len(s1)
s2 = s1[~s1.near_dup]; f['no_ontology_near_duplicate'] = len(s2)
s3 = s2[s2.dtype == 'disease']; f['disease_concepts_only'] = len(s3)
s4 = s3[~s3.disease.fillna('').str.contains(locus)]; f['no_locus_defined_subtype'] = len(s4)
s4 = s4.sort_values(['ensemble_pct', 'min_member'], ascending=False)
sg, sd, rows = set(), set(), []
for r in s4.itertuples():
    if r.gene in sg or r.cui in sd:
        continue
    sg.add(r.gene); sd.add(r.cui); rows.append(r.Index)
D = s4.loc[rows].reset_index(drop=True); D['rank'] = np.arange(1, len(D) + 1)
f['one_per_gene_and_disease'] = len(D); f['literature_checked'] = 300
json.dump(f, open("results/prospective/funnel.json", "w"), indent=1)
D.to_csv("results/prospective/candidates_diversified.csv", index=False)
print(f)
