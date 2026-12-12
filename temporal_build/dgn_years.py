import csv, glob, os, sys, json
from collections import Counter, defaultdict
ONT, JOB = sys.argv[1], sys.argv[2]
import torch, numpy as np
g = torch.load(os.path.join(sys.argv[3], "GLaDiGAtor_graph4.pt"), weights_only=False, map_location="cpu")
ids, sym = list(g.id), list(g.gene_smybol)
gy = {}
for r in csv.DictReader(open(os.path.join(JOB, "gd_years.tsv")), delimiter="\t"):
    gy[(sym[int(r["gene_idx"])], ids[int(r["disease_idx"])])] = r["year_initial"]
f = glob.glob(os.path.join(ONT, "disgenet_dump", "*.csv"))[0]
rows = defaultdict(list)
with open(f, encoding="utf-8", errors="replace") as fh:
    head = fh.readline(); delim = "\t" if head.count("\t") > head.count(",") else ","
    cols = [c.strip().strip('"') for c in head.rstrip("\n").split(delim)]; ix = {c: i for i, c in enumerate(cols)}
    for row in csv.reader(fh, delimiter=delim):
        try: k = (row[ix["gene_symbol"]].strip(), row[ix["diseaseid"]].strip())
        except IndexError: continue
        if k in gy: rows[k].append((row[ix["year_initial"]].strip(), row[ix["source"]].strip(), row[ix["el"]].strip(), row[ix["score"]].strip(), row[ix["ei"]].strip()))
out = {"edges": len(gy), "edges_in_dump": len(rows), "rows_per_edge": dict(Counter(min(len(v),5) for v in rows.values()))}
noyr = [k for k, y in gy.items() if y == ""]
out["no_year"] = len(noyr); out["no_year_absent_from_dump"] = sum(k not in rows for k in noyr)
src = Counter(); el = Counter(); ei = Counter(); yv = Counter()
for k in noyr:
    for y, s, l, sc, e in rows.get(k, []):
        src[s] += 1; el[l or "NA"] += 1; ei[e[:4] or "NA"] += 1; yv[y[:6] or "EMPTY"] += 1
out["no_year_sources"] = src.most_common(25); out["no_year_el"] = el.most_common(); out["no_year_ei"] = ei.most_common(10); out["no_year_raw_year_values"] = yv.most_common(10)
ys = Counter()
for k, y in gy.items():
    if y:
        for _, s, _, _, _ in rows.get(k, []): ys[s] += 1
out["with_year_sources"] = ys.most_common(25)
print(json.dumps(out))
