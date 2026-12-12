"""How far can graph diseases be placed in an ontology, using every bridge?

Routes from a graph disease (UMLS CUI) into a hierarchy, in the order they are tried:

  MONDO  direct      MONDO's own UMLS xref, or MedGen's MONDO code for the CUI
  MONDO  via bridge  CUI -> {OMIM, Orphanet, MeSH, NCI Thesaurus, SNOMED CT} code (MedGen)
                     -> the MONDO term that cross-references that code
  HPO                CUI -> HPO term (MedGen HPO mapping + MGCONSO SAB=HPO)
  HPO_annot          CUI -> OMIM / Orphanet disease that has curated HPO phenotypes
  MeSH tree          CUI -> MeSH descriptor (or supplementary concept -> its mapped
                     descriptor) with a tree number in C (diseases) or F03 (mental disorders)

Reports the incremental gain of each route, the final union, coverage by DisGeNET
disease type, and what the uncovered diseases are (semantic types and examples),
so the remaining gap can be judged rather than assumed. Every new download is
appended to the provenance manifest.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import gzip
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


def fetch(name, url, ont_dir, manifest):
    path = os.path.join(ont_dir, os.path.basename(url))
    if os.path.exists(path):
        return path
    t0 = dt.datetime.now(dt.timezone.utc)
    with urllib.request.urlopen(url, timeout=1200) as r:
        data, lm = r.read(), r.headers.get("Last-Modified")
        if "text/html" in r.headers.get("Content-Type", ""):
            raise RuntimeError(f"{url} returned HTML")
    with open(path, "wb") as fh:
        fh.write(data)
    manifest.append({"source": name, "url": url, "path": path, "retrieved_utc": t0.isoformat(timespec="seconds"),
                     "http_last_modified": lm, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--ont-dir", required=True)
    ap.add_argument("--mesh-year", default="2026")
    args = ap.parse_args()
    D = args.ont_dir
    man_path = os.path.join(D, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else []

    import torch
    g = torch.load(args.graph, weights_only=False, map_location="cpu")
    dis = sorted({i for i, s in zip(list(g.id), list(g.gene_smybol)) if s == ""})
    dis_set = set(dis)

    # ---- DisGeNET type, semantic type and name per node (repository dump)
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
            ix = {c: cols.index(c) for c in ("diseaseId", "diseaseName", "diseaseType", "diseaseSemanticType") if c in cols}
            for row in csv.reader(fh, delimiter=delim):
                if len(row) <= ix["diseaseId"] or row[ix["diseaseId"]] not in dis_set:
                    continue
                c = row[ix["diseaseId"]]
                if c not in meta:
                    meta[c] = {k: (row[i].strip() if i < len(row) else "") for k, i in ix.items()}
    dtype = {c: meta.get(c, {}).get("diseaseType", "unknown") or "unknown" for c in dis}

    # ---- MedGen: every source code for every graph CUI
    codes = defaultdict(lambda: defaultdict(set))
    sab_count = Counter()
    with io.TextIOWrapper(gzip.open(os.path.join(D, "MGCONSO.RRF.gz")), encoding="utf-8", errors="replace") as fh:
        header = fh.readline().lstrip("#").rstrip("\n").split("|")
        ix = {c: k for k, c in enumerate(header)}
        for line in fh:
            p = line.rstrip("\n").split("|")
            if len(p) < len(header) or p[ix["CUI"]] not in dis_set:
                continue
            sab = p[ix["SAB"]]
            for key in ("SDUI", "SCUI", "CODE"):
                v = p[ix[key]] if key in ix else ""
                if v:
                    codes[p[ix["CUI"]]][sab].add(v)
            sab_count[sab] += 1
    with io.TextIOWrapper(gzip.open(os.path.join(D, "MedGen_HPO_Mapping.txt.gz")), encoding="utf-8",
                          errors="replace") as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("|")
            if len(p) >= 2 and p[0] in dis_set and p[1].startswith("HP:"):
                codes[p[0]]["HPO"].add(p[1])
    graph_sabs = Counter(sab for c in dis for sab in codes[c])

    # ---- MONDO xref index: (prefix, code) -> MONDO ids; and MONDO's own UMLS xrefs
    mondo_x = defaultdict(set)
    cur, obs = None, False
    with open(os.path.join(D, "mondo.obo"), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("[Term]"):
                cur, obs = None, False
            elif line.startswith("id: MONDO:"):
                cur = line.split(":", 1)[1].strip()
            elif line.startswith("is_obsolete: true"):
                obs = True
            elif line.startswith("xref: ") and cur and not obs:
                x = line.split()[1]
                if ":" in x:
                    pre, code = x.split(":", 1)
                    mondo_x[(pre, code)].add(cur)

    def mondo_via(cui):
        hits = {}
        direct = set(mondo_x.get(("UMLS", cui), set())) | {m for m in codes[cui].get("MONDO", ()) if m.startswith("MONDO:")}
        if direct:
            hits["direct"] = direct
        bridges = {"OMIM": ("OMIM", lambda v: v if v.isdigit() else None),
                   "ORDO": ("Orphanet", lambda v: v.split("_")[-1] if v.startswith("Orphanet_") else None),
                   "MSH": ("MESH", lambda v: v if re.match(r"^[DC]\d+$", v) else None),
                   "NCI": ("NCIT", lambda v: v if re.match(r"^C\d+$", v) else None),
                   "SNOMEDCT_US": ("SCTID", lambda v: v if v.isdigit() else None)}
        for sab, (pre, norm) in bridges.items():
            found = set()
            for v in codes[cui].get(sab, ()):
                k = norm(v)
                if k:
                    found |= mondo_x.get((pre, k), set())
            if found:
                hits[f"via_{sab}"] = found
        return hits

    # ---- HPO annotations: which OMIM / Orphanet ids have phenotype profiles
    annotated = set()
    with open(os.path.join(D, "phenotype.hpoa"), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("database_id"):
                continue
            p = line.split("\t")
            if len(p) > 10 and p[10] == "P" and p[2] != "NOT":
                annotated.add(p[0])

    # ---- MeSH descriptors + supplementary concepts
    desc_trees, scr_to_desc = {}, defaultdict(set)
    try:
        dp = fetch("mesh_desc_xml", f"https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc{args.mesh_year}.gz", D, manifest)
        with gzip.open(dp) as fh:
            for _, el in ET.iterparse(fh):
                if el.tag == "DescriptorRecord":
                    desc_trees[el.findtext("DescriptorUI")] = [t.text for t in el.findall("./TreeNumberList/TreeNumber")]
                    el.clear()
        sp = fetch("mesh_supp_xml", f"https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/supp{args.mesh_year}.gz", D, manifest)
        with gzip.open(sp) as fh:
            for _, el in ET.iterparse(fh):
                if el.tag == "SupplementalRecord":
                    ui = el.findtext("SupplementalRecordUI")
                    for h in el.findall("./HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI"):
                        scr_to_desc[ui].add(h.text.lstrip("*"))
                    el.clear()
    except Exception as e:
        print(f"[mesh] {e!r}", flush=True)

    def mesh_disease_tree(cui):
        for v in codes[cui].get("MSH", ()):
            descs = {v} if v.startswith("D") else scr_to_desc.get(v, set())
            for d in descs:
                if any(t.startswith("C") or t.startswith("F03") for t in desc_trees.get(d, [])):
                    return True
        return False

    # ---- route-by-route coverage, incremental
    routes = {}
    for c in dis:
        r = set()
        mv = mondo_via(c)
        if "direct" in mv:
            r.add("MONDO_direct")
        if any(k.startswith("via_") for k in mv):
            r.add("MONDO_bridge")
        if codes[c].get("HPO"):
            r.add("HPO")
        omim = {f"OMIM:{v}" for v in codes[c].get("OMIM", ()) if v.isdigit()}
        orpha = {f"ORPHA:{v.split('_')[-1]}" for v in codes[c].get("ORDO", ()) if v.startswith("Orphanet_")}
        if (omim | orpha) & annotated:
            r.add("HPO_annot")
        if mesh_disease_tree(c):
            r.add("MESH_tree")
        routes[c] = r
    order = ["MONDO_direct", "MONDO_bridge", "HPO", "HPO_annot", "MESH_tree"]
    cum, inc = set(), {}
    for k in order:
        new = {c for c in dis if k in routes[c]} - cum
        inc[k] = {"alone": sum(1 for c in dis if k in routes[c]), "adds": len(new)}
        cum |= new
    uncovered = [c for c in dis if not routes[c]]
    by_type = {}
    for t in sorted(set(dtype.values())):
        nodes = [c for c in dis if dtype[c] == t]
        by_type[t] = {"n": len(nodes), "covered_frac": round(sum(1 for c in nodes if routes[c]) / len(nodes), 4)}
    st = Counter(meta.get(c, {}).get("diseaseSemanticType", "?") for c in uncovered)
    examples = [(c, meta.get(c, {}).get("diseaseName", "?"), dtype[c]) for c in uncovered[:: max(1, len(uncovered) // 40)]][:40]
    unc_sabs = Counter(sab for c in uncovered for sab in codes[c])
    report = {"n_disease_nodes": len(dis), "route_order": order, "incremental": inc,
              "covered_total": len(dis) - len(uncovered),
              "covered_frac": round(1 - len(uncovered) / len(dis), 4),
              "uncovered": len(uncovered), "by_disgenet_type": by_type,
              "uncovered_semantic_types_top": st.most_common(15),
              "uncovered_medgen_sources_top": unc_sabs.most_common(15),
              "uncovered_with_no_medgen_code_at_all": sum(1 for c in uncovered if not codes[c]),
              "uncovered_examples": examples,
              "graph_cui_medgen_sources_top": graph_sabs.most_common(20),
              "mesh_descriptors": len(desc_trees), "mesh_supplementary_mapped": len(scr_to_desc)}
    json.dump(manifest, open(man_path, "w"), indent=2)
    json.dump(report, open("coverage_bridges.json", "w"), indent=2)
    with open(os.path.join(D, "cui_routes.tsv"), "w") as fh:
        fh.write("cui\tdisgenet_type\troutes\n")
        for c in dis:
            fh.write(f"{c}\t{dtype[c]}\t{','.join(sorted(routes[c]))}\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
