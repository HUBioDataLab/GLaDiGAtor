"""Can Graph 4 be split by time, for BOTH the prediction edges (gene-disease) and
the graph edges (PPI, ontology DD)?

Outputs temporal_feasibility.json and gd_years.tsv / gg_years.tsv (edge -> year)
so that a time-based split can be built without re-deriving anything.
"""
import csv, gzip, io, json, os, re, sys, time, urllib.request, glob
from collections import Counter, defaultdict
import numpy as np
import torch

GF = sys.argv[1]; SRC = sys.argv[2]; ONT = sys.argv[3]
out = {}
g = torch.load(os.path.join(GF, "GLaDiGAtor_graph4.pt"), weights_only=False, map_location="cpu")
ids, sym = list(g.id), list(g.gene_smybol)
is_gene = np.array([s != "" for s in sym])
ei = g.edge_index.numpy()
lo, hi = np.minimum(ei[0], ei[1]), np.maximum(ei[0], ei[1])
keep = lo != hi
pairs = sorted(set(zip(lo[keep].tolist(), hi[keep].tolist())))
gd = [(a, b) for a, b in pairs if is_gene[a] != is_gene[b]]
gg = [(a, b) for a, b in pairs if is_gene[a] and is_gene[b]]
out["n_gd"], out["n_gg"] = len(gd), len(gg)

# ---------------- gene-disease years (DisGeNET all-GDA file)
f = glob.glob(os.path.join(ONT, "disgenet_dump", "*.csv"))[0]
with open(f, encoding="utf-8", errors="replace") as fh:
    head = fh.readline()
    delim = "\t" if head.count("\t") > head.count(",") else ","
    cols = [c.strip().strip('"') for c in head.rstrip("\n").split(delim)]
out["disgenet_columns"] = cols
ix = {c: i for i, c in enumerate(cols)}
gcol = next(c for c in ("geneSymbol", "gene_symbol", "symbolOfGene") if c in ix)
dcol = next(c for c in ("diseaseId", "diseaseid") if c in ix)
y0col = next((c for c in ("YearInitial", "year_initial", "yearInitial") if c in ix), None)
y1col = next((c for c in ("YearFinal", "year_final", "yearFinal") if c in ix), None)
yr = {}
with open(f, encoding="utf-8", errors="replace") as fh:
    fh.readline()
    for row in csv.reader(fh, delimiter=delim):
        try:
            k = (row[ix[gcol]].strip(), row[ix[dcol]].strip())
            y0 = row[ix[y0col]].strip() if y0col else ""
            y1 = row[ix[y1col]].strip() if y1col else ""
        except IndexError:
            continue
        try:
            y0 = int(float(y0)) if y0 not in ("", "NA", "nan", "None") else None
            y1 = int(float(y1)) if y1 not in ("", "NA", "nan", "None") else None
        except ValueError:
            y0 = y1 = None
        if k not in yr or (y0 and (yr[k][0] is None or y0 < yr[k][0])):
            yr[k] = (y0, y1)
gd_year = []
for a, b in gd:
    gi, di = (a, b) if is_gene[a] else (b, a)
    y = yr.get((sym[gi], ids[di]), (None, None))
    gd_year.append((gi, di, y[0], y[1]))
ys = [r[2] for r in gd_year if r[2]]
out["gd_with_year_initial"] = len(ys)
out["gd_year_initial_quantiles"] = np.percentile(ys, [1, 5, 25, 50, 75, 95, 99]).tolist() if ys else []
out["gd_year_hist"] = dict(sorted(Counter(ys).items()))
with open("gd_years.tsv", "w") as fh:
    fh.write("gene_idx\tdisease_idx\tyear_initial\tyear_final\n")
    for r in gd_year:
        fh.write("\t".join("" if v is None else str(v) for v in r) + "\n")

first_g, first_d = defaultdict(lambda: 9999), defaultdict(lambda: 9999)
for gi, di, y0, _ in gd_year:
    if y0:
        first_g[gi] = min(first_g[gi], y0); first_d[di] = min(first_d[di], y0)
cuts = {}
for tr_end, va_end in [(2012, 2014), (2014, 2016), (2015, 2017), (2016, 2018), (2017, 2019), (2018, 2020)]:
    tr = [r for r in gd_year if r[2] and r[2] <= tr_end]
    va = [r for r in gd_year if r[2] and tr_end < r[2] <= va_end]
    te = [r for r in gd_year if r[2] and r[2] > va_end]
    cuts[f"train<={tr_end},val<={va_end}"] = {"train": len(tr), "val": len(va), "test": len(te),
        "test_gene_new": sum(1 for r in te if first_g[r[0]] > tr_end),
        "test_disease_new": sum(1 for r in te if first_d[r[1]] > tr_end),
        "test_both_new": sum(1 for r in te if first_g[r[0]] > tr_end and first_d[r[1]] > tr_end)}
out["gd_cutoffs"] = cuts

# ---------------- PPI years (BioGRID PubMed IDs -> publication year)
import py7zr
bdir = "biogrid"; os.makedirs(bdir, exist_ok=True)
with py7zr.SevenZipFile(os.path.join(SRC, "BIOGRID-ORGANISM-Homo_sapiens-4.4.217.tab.txt.7z")) as z:
    z.extractall(bdir)
bf = [p for p in glob.glob(bdir + "/**/*", recursive=True) if os.path.isfile(p)][0]
with open(bf, encoding="utf-8", errors="replace") as fh:
    lines = fh.readlines()
hdr_i = next(i for i, l in enumerate(lines) if "OFFICIAL_SYMBOL_A" in l.upper() or "OFFICIAL SYMBOL INTERACTOR A" in l.upper())
hdr = lines[hdr_i].lstrip("#").rstrip("\n").split("\t")
out["biogrid_columns"] = hdr
hx = {c: i for i, c in enumerate(hdr)}
ca = next(c for c in hdr if c.upper() in ("OFFICIAL_SYMBOL_A", "OFFICIAL SYMBOL INTERACTOR A"))
cb = next(c for c in hdr if c.upper() in ("OFFICIAL_SYMBOL_B", "OFFICIAL SYMBOL INTERACTOR B"))
cp = next(c for c in hdr if "PUBMED" in c.upper() or "PUBLICATION" in c.upper())
pm_by_pair = defaultdict(set)
for l in lines[hdr_i + 1:]:
    p = l.rstrip("\n").split("\t")
    if len(p) <= max(hx[ca], hx[cb], hx[cp]):
        continue
    a, b, pm = p[hx[ca]], p[hx[cb]], re.sub(r"\D", "", p[hx[cp]])
    if pm:
        pm_by_pair[frozenset((a, b))].add(int(pm))
gg_pm = [(a, b, pm_by_pair.get(frozenset((sym[a], sym[b])), set())) for a, b in gg]
pmids = sorted({p for _, _, s in gg_pm for p in s})
out["gg_with_pmid"] = sum(1 for *_, s in gg_pm if s)
out["unique_pmids"] = len(pmids)
pyear, fails = {}, 0
for i in range(0, len(pmids), 400):
    chunk = pmids[i:i + 400]
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=" + ",".join(map(str, chunk))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                js = json.load(r)
            for k, v in js.get("result", {}).items():
                if k == "uids":
                    continue
                m = re.match(r"(\d{4})", v.get("sortpubdate", "") or v.get("pubdate", ""))
                if m:
                    pyear[int(k)] = int(m.group(1))
            break
        except Exception:
            fails += 1
            time.sleep(2 + 3 * attempt)
    time.sleep(0.4)
out["pmids_with_year"], out["eutils_failures"] = len(pyear), fails
json.dump({str(k): v for k, v in pyear.items()}, open("pmid_year.json", "w"))
gg_year = [(a, b, min((pyear[p] for p in s if p in pyear), default=None)) for a, b, s in gg_pm]
gy = [y for *_, y in gg_year if y]
out["gg_with_year"] = len(gy)
out["gg_year_quantiles"] = np.percentile(gy, [1, 5, 25, 50, 75, 95, 99]).tolist() if gy else []
out["gg_year_hist"] = dict(sorted(Counter(gy).items()))
with open("gg_years.tsv", "w") as fh:
    fh.write("gene_a\tgene_b\tyear_first_publication\n")
    for a, b, y in gg_year:
        fh.write(f"{a}\t{b}\t{'' if y is None else y}\n")

od = {"rows": 0, "with_mesh_date": 0, "with_annot_date": 0, "mondo_or_hpo_isa_only": 0}
with gzip.open(os.path.join(ONT, "onto_dd_merged_id.tsv.gz"), "rt") as fh:
    cols = fh.readline().rstrip("\n").split("\t"); cx = {c: i for i, c in enumerate(cols)}
    for l in fh:
        p = l.rstrip("\n").split("\t")
        od["rows"] += 1
        od["with_mesh_date"] += int(bool(p[cx["mesh_date_both_exist"]]))
        od["with_annot_date"] += int(bool(p[cx["annot_date_latest"]]))
        od["mondo_or_hpo_isa_only"] += int(set(p[cx["sources"]].split(",")) <= {"MONDO_isa", "HPO_isa"})
out["onto_dd"] = od
json.dump(out, open("temporal_feasibility.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.endswith("hist")}, indent=1)[:6000])
