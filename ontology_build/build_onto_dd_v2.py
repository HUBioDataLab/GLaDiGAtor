"""Step 3 (v2): ONE merged ontology disease-disease relation, with provenance and dates.

Mapping of each graph disease (UMLS CUI) into four hierarchies, using every bridge
validated in coverage_bridges.py:

  MONDO      : MONDO UMLS xref | MedGen MONDO code | MedGen OMIM / Orphanet / MeSH /
               NCIT / SNOMED CT code -> MONDO term cross-referencing it
  HPO        : MedGen HPO mapping + MGCONSO SAB=HPO
  HPO_annot  : MedGen OMIM / Orphanet code -> curated HPO phenotype profile (phenotype.hpoa)
  MESH       : MedGen MSH descriptor, or supplementary concept -> mapped descriptor;
               tree numbers in C (diseases) and F03 (mental disorders)
  (optional) : --name-match: diseases with no ID route are matched by exact
               normalised name / exact synonym to MONDO and HPO terms. Flagged per edge.

Similarity per source = simGIC with intrinsic (structure-only) IC; per disease
top-k partners with sim >= min_sim; union of sources merged into ONE relation:
  sim = max over sources; per-source sims, releases and dates kept.

Leak control: an edge is dropped when both endpoints map to MONDO classes defined
by a germline mutation in the SAME gene (has_material_basis_in_germline_mutation_in
HGNC:x); those edges would encode a shared gene directly. Count reported.

No gene-disease association enters any step.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import io
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse


def parse_obo(path, prefix):
    terms, cur, header, in_header = {}, None, {}, True
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("["):
                in_header = False
                if cur and cur.get("id", "").startswith(prefix):
                    terms[cur["id"]] = cur
                cur = {"is_a": [], "obsolete": False, "genes": [], "xref": [], "names": []} \
                    if line == "[Term]" else None
                continue
            if in_header:
                if ":" in line:
                    k, v = line.split(":", 1)
                    header.setdefault(k.strip(), v.strip())
                continue
            if cur is None or ":" not in line:
                continue
            k, v = [s.strip() for s in line.split(":", 1)]
            if k == "id":
                cur["id"] = v
            elif k == "name":
                cur["names"].append(v)
            elif k == "synonym" and " EXACT" in v:
                m = re.match(r'"(.*)"', v)
                if m:
                    cur["names"].append(m.group(1))
            elif k == "is_a":
                p = v.split("!")[0].strip().split(" ")[0]
                if p.startswith(prefix):
                    cur["is_a"].append(p)
            elif k == "xref":
                cur["xref"].append(v.split()[0])
            elif k == "is_obsolete" and v == "true":
                cur["obsolete"] = True
            elif k == "relationship" and v.startswith("has_material_basis_in_germline_mutation_in"):
                cur["genes"].append(v.split()[1])
        if cur and cur.get("id", "").startswith(prefix):
            terms[cur["id"]] = cur
    return {k: t for k, t in terms.items() if not t["obsolete"]}, header.get("data-version", "")


def closure(terms):
    anc = {}
    for t0 in terms:
        if t0 in anc:
            continue
        stack = [(t0, False)]
        while stack:
            t, done = stack.pop()
            if t in anc:
                continue
            parents = [p for p in terms.get(t, {}).get("is_a", []) if p in terms]
            if done or not parents:
                s = {t}
                for p in parents:
                    s |= anc.get(p, {p})
                anc[t] = frozenset(s)
            else:
                stack.append((t, True))
                stack.extend((p, False) for p in parents if p not in anc)
    return anc


def intrinsic_ic(anc):
    desc = defaultdict(int)
    for a in anc.values():
        for x in a:
            desc[x] += 1
    n = max(2, len(anc))
    return {t: 1.0 - math.log(desc[t]) / math.log(n) for t in anc}


def simgic_topk(profiles, ic, k, min_sim, block=2000):
    cuis = sorted(profiles)
    vocab = sorted({t for s in profiles.values() for t in s})
    col = {t: j for j, t in enumerate(vocab)}
    w = np.array([max(ic.get(t, 0.0), 0.0) for t in vocab], dtype=np.float32)
    rows, cols = [], []
    for i, c in enumerate(cuis):
        for t in profiles[c]:
            rows.append(i)
            cols.append(col[t])
    B = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(cuis), len(vocab)))
    BW = B.multiply(w).tocsr()
    wsum = np.asarray(BW.sum(axis=1)).ravel()
    BT = B.T.tocsc()
    best = {}
    for s in range(0, len(cuis), block):
        e = min(s + block, len(cuis))
        inter = (BW[s:e] @ BT).toarray()
        union = wsum[s:e, None] + wsum[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        sim[np.arange(e - s), np.arange(s, e)] = 0.0
        kk = min(k, sim.shape[1] - 1)
        top = np.argpartition(-sim, kk, axis=1)[:, :kk]
        for r in range(e - s):
            for j in top[r]:
                v = float(sim[r, j])
                if v >= min_sim and (s + r) != j:
                    a, b = cuis[s + r], cuis[j]
                    key = (min(a, b), max(a, b))
                    if v > best.get(key, -1):
                        best[key] = v
    return best


def norm_name(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--ont-dir", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-sim", type=float, default=0.4)
    ap.add_argument("--mesh-year", default="2026")
    ap.add_argument("--name-match", action="store_true")
    ap.add_argument("--out", default="onto_dd_merged.tsv.gz")
    args = ap.parse_args()
    D = args.ont_dir

    import torch
    g = torch.load(args.graph, weights_only=False, map_location="cpu")
    dis = sorted({i for i, s in zip(list(g.id), list(g.gene_smybol)) if s == ""})
    dis_set = set(dis)
    print(f"[graph] {len(dis)} disease nodes", flush=True)

    # ---- DisGeNET names / types
    meta = {}
    for f in glob.glob(os.path.join(D, "disgenet_dump", "**", "*"), recursive=True) + \
            glob.glob("/home/tuncadogan/gladigator_data/repo/source-files/*.tsv"):
        if os.path.isdir(f):
            continue
        with open(f, encoding="utf-8", errors="replace") as fh:
            head = fh.readline()
            delim = "\t" if head.count("\t") > head.count(",") else ","
            cols = [c.strip().strip('"') for c in head.rstrip("\n").split(delim)]
            if "diseaseId" not in cols:
                continue
            ix = {c: cols.index(c) for c in ("diseaseId", "diseaseName", "diseaseType") if c in cols}
            for row in csv.reader(fh, delimiter=delim):
                if len(row) > ix["diseaseId"] and row[ix["diseaseId"]] in dis_set and row[ix["diseaseId"]] not in meta:
                    meta[row[ix["diseaseId"]]] = {k: (row[i].strip() if i < len(row) else "") for k, i in ix.items()}
    dtype = {c: meta.get(c, {}).get("diseaseType", "unknown") or "unknown" for c in dis}

    # ---- MedGen codes + strings
    codes = defaultdict(lambda: defaultdict(set))
    strings = defaultdict(set)
    with io.TextIOWrapper(gzip.open(os.path.join(D, "MGCONSO.RRF.gz")), encoding="utf-8", errors="replace") as fh:
        header = fh.readline().lstrip("#").rstrip("\n").split("|")
        ix = {c: k for k, c in enumerate(header)}
        for line in fh:
            p = line.rstrip("\n").split("|")
            if len(p) < len(header) or p[ix["CUI"]] not in dis_set:
                continue
            c, sab = p[ix["CUI"]], p[ix["SAB"]]
            for key in ("SDUI", "SCUI", "CODE"):
                v = p[ix[key]] if key in ix else ""
                if v:
                    codes[c][sab].add(v)
            if "STR" in ix and p[ix["STR"]]:
                strings[c].add(p[ix["STR"]])
    with io.TextIOWrapper(gzip.open(os.path.join(D, "MedGen_HPO_Mapping.txt.gz")), encoding="utf-8", errors="replace") as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("|")
            if len(p) >= 2 and p[0] in dis_set and p[1].startswith("HP:"):
                codes[p[0]]["HPO"].add(p[1])
    for c in dis:
        if meta.get(c, {}).get("diseaseName"):
            strings[c].add(meta[c]["diseaseName"])

    # ---- MONDO
    mondo, mondo_ver = parse_obo(os.path.join(D, "mondo.obo"), "MONDO:")
    m_anc, = (closure(mondo),)
    m_ic = intrinsic_ic(m_anc)
    mondo_x = defaultdict(set)
    for t, v in mondo.items():
        for x in v["xref"]:
            if ":" in x:
                pre, code = x.split(":", 1)
                mondo_x[(pre, code)].add(t)
    term_genes = {t: set(v["genes"]) for t, v in mondo.items() if v["genes"]}
    bridges = {"OMIM": ("OMIM", lambda v: v if v.isdigit() else None),
               "ORDO": ("Orphanet", lambda v: v.split("_")[-1] if v.startswith("Orphanet_") else None),
               "MSH": ("MESH", lambda v: v if re.match(r"^[DC]\d+$", v) else None),
               "NCI": ("NCIT", lambda v: v if re.match(r"^C\d+$", v) else None),
               "SNOMEDCT_US": ("SCTID", lambda v: v if v.isdigit() else None)}
    mmap, mroute = {}, {}
    for c in dis:
        direct = (mondo_x.get(("UMLS", c), set()) | {m for m in codes[c].get("MONDO", ()) if m.startswith("MONDO:")}) & set(m_anc)
        if direct:
            mmap[c], mroute[c] = direct, "direct"
            continue
        found = set()
        for sab, (pre, nf) in bridges.items():
            for v in codes[c].get(sab, ()):
                k = nf(v)
                if k:
                    found |= mondo_x.get((pre, k), set())
        found &= set(m_anc)
        if found:
            mmap[c], mroute[c] = found, "bridge"

    # ---- HPO
    hpo, hpo_ver = parse_obo(os.path.join(D, "hp.obo"), "HP:")
    h_anc = closure(hpo)
    h_ic = intrinsic_ic(h_anc)
    hmap = {c: {t for t in codes[c].get("HPO", ()) if t in h_anc} for c in dis}
    hmap = {c: s for c, s in hmap.items() if s}

    # ---- HPO annotation profiles
    code2cui = defaultdict(set)
    for c in dis:
        for o in codes[c].get("OMIM", ()):
            if o.isdigit():
                code2cui[f"OMIM:{o}"].add(c)
        for o in codes[c].get("ORDO", ()):
            if o.startswith("Orphanet_"):
                code2cui[f"ORPHA:{o.split('_')[-1]}"].add(c)
    ann, ann_date, hpoa_ver = defaultdict(set), defaultdict(list), ""
    with open(os.path.join(D, "phenotype.hpoa"), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                if "version" in line.lower() and not hpoa_ver:
                    hpoa_ver = line.strip("#\n ")
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 12 or p[0] == "database_id" or p[2] == "NOT" or p[10] != "P":
                continue
            for c in code2cui.get(p[0], ()):
                if p[3] in h_anc:
                    ann[c].add(p[3])
                    ann_date[c] += re.findall(r"\[(\d{4}-\d{2}-\d{2})\]", p[11])
    ann_last = {c: max(v) for c, v in ann_date.items() if v}

    # ---- MeSH
    desc = {}
    with gzip.open(os.path.join(D, f"desc{args.mesh_year}.gz")) as fh:
        for _, el in ET.iterparse(fh):
            if el.tag == "DescriptorRecord":
                dc = el.find("DateCreated")
                date = f"{dc.findtext('Year')}-{dc.findtext('Month')}-{dc.findtext('Day')}" if dc is not None else ""
                desc[el.findtext("DescriptorUI")] = {"trees": [t.text for t in el.findall("./TreeNumberList/TreeNumber")],
                                                     "date": date}
                el.clear()
    scr = defaultdict(set)
    with gzip.open(os.path.join(D, f"supp{args.mesh_year}.gz")) as fh:
        for _, el in ET.iterparse(fh):
            if el.tag == "SupplementalRecord":
                ui = el.findtext("SupplementalRecordUI")
                for h in el.findall("./HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI"):
                    scr[ui].add(h.text.lstrip("*"))
                el.clear()
    nodes = set()
    for d in desc.values():
        for tn in d["trees"]:
            if tn.startswith("C") or tn.startswith("F03"):
                parts = tn.split(".")
                nodes |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
    t_terms = {tn: {"is_a": [".".join(tn.split(".")[:-1])] if "." in tn else []} for tn in nodes}
    t_anc = closure(t_terms)
    t_ic = intrinsic_ic(t_anc)
    meshmap, mesh_date = {}, {}
    for c in dis:
        s, dates = set(), []
        for v in codes[c].get("MSH", ()):
            for d in ({v} if v.startswith("D") else scr.get(v, set())):
                info = desc.get(d)
                if not info:
                    continue
                trees = [tn for tn in info["trees"] if tn in t_anc]
                if trees:
                    s |= set(trees)
                    if info["date"]:
                        dates.append(info["date"])
        if s:
            meshmap[c] = s
            mesh_date[c] = max(dates) if dates else ""

    # ---- optional exact-name matching for diseases with no ID route
    name_matched = set()
    id_cov = set(mmap) | set(hmap) | set(ann) | set(meshmap)
    if args.name_match:
        idx_m, idx_h = defaultdict(set), defaultdict(set)
        for t, v in mondo.items():
            for n in v["names"]:
                idx_m[norm_name(n)].add(t)
        for t, v in hpo.items():
            for n in v["names"]:
                idx_h[norm_name(n)].add(t)
        for c in dis:
            if c in id_cov:
                continue
            ns = {norm_name(s) for s in strings[c]} - {""}
            mm = set().union(*(idx_m.get(n, set()) for n in ns)) if ns else set()
            hh = set().union(*(idx_h.get(n, set()) for n in ns)) if ns else set()
            mm = {t for t in mm if len(idx_m) and t in m_anc}
            if mm:
                mmap[c], mroute[c] = mm, "name"
                name_matched.add(c)
            if hh:
                hmap[c] = hh
                name_matched.add(c)

    # ---- profiles + similarities
    sources = {}
    sources["MONDO_isa"] = (simgic_topk({c: set().union(*(m_anc[t] for t in s)) for c, s in mmap.items()},
                                        m_ic, args.k, args.min_sim), mondo_ver)
    sources["HPO_isa"] = (simgic_topk({c: set().union(*(h_anc[t] for t in s)) for c, s in hmap.items()},
                                      h_ic, args.k, args.min_sim), hpo_ver)
    sources["HPO_annot"] = (simgic_topk({c: set().union(*(h_anc[t] for t in s)) for c, s in ann.items()},
                                        h_ic, args.k, args.min_sim), hpoa_ver or hpo_ver)
    sources["MESH_tree"] = (simgic_topk({c: set().union(*(t_anc[t] for t in s)) for c, s in meshmap.items()},
                                        t_ic, args.k, args.min_sim), f"MeSH {args.mesh_year}")
    for k, (e, rel) in sources.items():
        print(f"[{k}] {len(e)} pairs  release={rel}", flush=True)

    # ---- merge into one relation
    merged = defaultdict(dict)
    for k, (e, _) in sources.items():
        for pair, v in e.items():
            merged[pair][k] = v
    cui_genes = {c: set().union(*(term_genes.get(t, set()) for t in mmap.get(c, ()))) for c in dis}
    dropped, kept = [], []
    for (a, b), per in merged.items():
        shared = cui_genes[a] & cui_genes[b]
        (dropped if shared else kept).append((a, b, per, shared))
    rels = {k: r for k, (_, r) in sources.items()}
    with gzip.open(args.out, "wt") as fh:
        fh.write("cui1\tcui2\tsim\tsources\tsim_per_source\tsource_releases\tmesh_date_both_exist"
                 "\tannot_date_latest\tname_matched\tgene_defined_either\n")
        for a, b, per, _ in kept:
            srcs = sorted(per)
            md = max(mesh_date.get(a, ""), mesh_date.get(b, "")) if "MESH_tree" in per else ""
            ad = max(ann_last.get(a, ""), ann_last.get(b, "")) if "HPO_annot" in per else ""
            fh.write(f"{a}\t{b}\t{max(per.values()):.4f}\t{','.join(srcs)}\t"
                     f"{';'.join(f'{s}:{per[s]:.4f}' for s in srcs)}\t{';'.join(f'{s}={rels[s]}' for s in srcs)}\t"
                     f"{md}\t{ad}\t{int(a in name_matched or b in name_matched)}\t"
                     f"{int(bool(cui_genes[a]) or bool(cui_genes[b]))}\n")
    with gzip.open(args.out.replace(".tsv.gz", "_dropped_same_gene.tsv.gz"), "wt") as fh:
        fh.write("cui1\tcui2\tsim\tsources\tshared_genes\n")
        for a, b, per, sh in dropped:
            fh.write(f"{a}\t{b}\t{max(per.values()):.4f}\t{','.join(sorted(per))}\t{','.join(sorted(sh))}\n")
    with open("onto_cui_map.tsv", "w") as fh:
        fh.write("cui\tdisgenet_type\tmondo_route\tmondo\thpo\thpo_annot_n\tmesh\tname_matched\n")
        for c in dis:
            fh.write(f"{c}\t{dtype[c]}\t{mroute.get(c, '')}\t{','.join(sorted(mmap.get(c, ())))}\t"
                     f"{','.join(sorted(hmap.get(c, ())))}\t{len(ann.get(c, ()))}\t{','.join(sorted(meshmap.get(c, ())))}\t"
                     f"{int(c in name_matched)}\n")

    covered = Counter()
    deg = Counter()
    for a, b, _, _ in kept:
        deg[a] += 1
        deg[b] += 1
    mapped_any = set(mmap) | set(hmap) | set(ann) | set(meshmap)
    nsrc = Counter(len(per) for _, _, per, _ in kept)
    summary = {
        "params": vars(args), "releases": rels,
        "n_disease_nodes": len(dis),
        "mapped": {"MONDO": len(mmap), "MONDO_direct": sum(1 for v in mroute.values() if v == "direct"),
                   "MONDO_bridge": sum(1 for v in mroute.values() if v == "bridge"),
                   "MONDO_name": sum(1 for v in mroute.values() if v == "name"),
                   "HPO": len(hmap), "HPO_annot": len(ann), "MESH": len(meshmap),
                   "any": len(mapped_any), "any_frac": round(len(mapped_any) / len(dis), 4),
                   "name_matched_only": len(name_matched)},
        "pairs_per_source": {k: len(e) for k, (e, _) in sources.items()},
        "merged_pairs_before_drop": len(merged),
        "dropped_same_gene": len(dropped), "kept_pairs": len(kept),
        "pairs_by_n_sources": dict(sorted(nsrc.items())),
        "diseases_with_edge": len(deg), "diseases_with_edge_frac": round(len(deg) / len(dis), 4),
        "edge_frac_by_type": {t: round(sum(1 for c in dis if dtype[c] == t and deg[c]) /
                                       max(1, sum(1 for c in dis if dtype[c] == t)), 4) for t in sorted(set(dtype.values()))},
        "degree_median": float(np.median([deg[c] for c in deg])) if deg else 0,
        "degree_p95": float(np.percentile([deg[c] for c in deg], 95)) if deg else 0,
        "sim_quantiles": [round(float(q), 3) for q in np.quantile([max(p.values()) for _, _, p, _ in kept], [.1, .5, .9])],
        "edges_with_gene_defined_endpoint": sum(1 for a, b, _, _ in kept if cui_genes[a] or cui_genes[b]),
        "mapped_but_edgeless": len(mapped_any - set(deg)),
    }
    json.dump(summary, open("onto_dd_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
