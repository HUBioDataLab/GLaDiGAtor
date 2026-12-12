"""Step 2 of ontology DD edges: a CUI crosswalk, MeSH trees, and coverage by disease type.

Adds to step 1 (fetch_ontologies.py):
* MedGen MGCONSO.RRF  - NCBI's public concept table keyed by UMLS CUI; maps a CUI to
                         MeSH, HPO, OMIM, Orphanet and MONDO identifiers. Replaces the
                         UMLS xrefs HPO no longer ships.
* MedGen_HPO_Mapping   - explicit HPO term <-> CUI mapping.
* MeSH ASCII descriptors (d{year}.bin) - tree numbers for the MeSH hierarchy.
* DisGeNET disease type per graph node (disease / phenotype / group), read from the
  association dump shipped in the GLaDiGAtor repository.

Every download is added to the provenance manifest with retrieval time, HTTP
Last-Modified and sha256. Output: coverage of graph disease nodes per resource,
overall and broken down by DisGeNET disease type.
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
from collections import Counter, defaultdict

DOWNLOADS = {
    "medgen_conso": "https://ftp.ncbi.nlm.nih.gov/pub/medgen/MGCONSO.RRF.gz",
    "medgen_hpo": "https://ftp.ncbi.nlm.nih.gov/pub/medgen/MedGen_HPO_Mapping.txt.gz",
    "mesh_desc": "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/asciimesh/d{year}.bin",
}
# NLM no longer serves the ASCII MeSH files for recent years; the XML descriptor file is used as a fallback.
MESH_XML = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc{year}.gz"


def fetch(name, url, out_dir):
    path = os.path.join(out_dir, os.path.basename(url))
    t0 = dt.datetime.now(dt.timezone.utc)
    with urllib.request.urlopen(url, timeout=600) as r:
        data = r.read()
        lm, final = r.headers.get("Last-Modified"), r.geturl()
        ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype:
        raise RuntimeError(f"{url} returned HTML ({ctype}), not a data file")
    with open(path, "wb") as fh:
        fh.write(data)
    return {"source": name, "url": url, "final_url": final, "path": path,
            "retrieved_utc": t0.isoformat(timespec="seconds"), "http_last_modified": lm,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def open_text(path):
    return io.TextIOWrapper(gzip.open(path), encoding="utf-8", errors="replace") \
        if path.endswith(".gz") else open(path, encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--ont-dir", required=True)
    ap.add_argument("--repo-source", required=True, help="GLaDiGAtor repo source-files directory")
    ap.add_argument("--mesh-year", default=str(dt.date.today().year))
    args = ap.parse_args()

    man_path = os.path.join(args.ont_dir, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else []
    have = {m["source"] for m in manifest if "error" not in m}
    manifest = [m for m in manifest if m["source"] != "mesh_trees"]   # step 1 got HTML

    paths = {}
    for name, url in DOWNLOADS.items():
        tried = [url.format(year=args.mesh_year)]
        if "{year}" in url:
            tried.append(url.format(year=int(args.mesh_year) - 1))
        row = None
        for u in tried:
            try:
                row = fetch(name, u, args.ont_dir)
                break
            except Exception as e:
                row = {"source": name, "url": u, "error": repr(e)}
        manifest = [m for m in manifest if m["source"] != name] + [row]
        print(f"[fetch] {name}: {row.get('bytes', 'FAILED')} {row.get('error', '')}", flush=True)
        if "error" not in row:
            paths[name] = row["path"]
    if "mesh_desc" not in paths:
        for y in (args.mesh_year, int(args.mesh_year) - 1):
            try:
                xp = os.path.join(args.ont_dir, f"desc{y}.gz")
                row = {"source": "mesh_desc_xml", "path": xp} if os.path.exists(xp) else fetch("mesh_desc_xml", MESH_XML.format(year=y), args.ont_dir)
                manifest = [m for m in manifest if m["source"] != "mesh_desc_xml"] + [row]
                paths["mesh_desc_xml"] = row["path"]; print(f"[fetch] mesh_desc_xml: {row['path']}", flush=True); break
            except Exception as e:
                print(f"[fetch] mesh_desc_xml {y}: FAILED {e!r}", flush=True)

    # ---- graph disease nodes
    import torch
    g = torch.load(args.graph, weights_only=False, map_location="cpu")
    dis = sorted({i for i, s in zip(list(g.id), list(g.gene_smybol)) if s == ""})
    dis_set = set(dis)

    # ---- DisGeNET disease type per node, from the repository's association dump
    dtype = {}
    src_files = glob.glob(os.path.join(args.repo_source, "*.tsv")) + \
        glob.glob(os.path.join(args.repo_source, "*.csv"))
    sevenz = os.path.join(args.repo_source, "AllGeneDiseaseLinkedData40.7z")
    if os.path.exists(sevenz):
        try:
            import py7zr
            outd = os.path.join(args.ont_dir, "disgenet_dump")
            os.makedirs(outd, exist_ok=True)
            if not glob.glob(outd + "/*"):
                with py7zr.SevenZipFile(sevenz) as z:
                    z.extractall(outd)
            src_files += glob.glob(outd + "/**/*", recursive=True)
        except Exception as e:
            print(f"[warn] could not extract {sevenz}: {e!r}")
    for f in src_files:
        if os.path.isdir(f):
            continue
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                head = fh.readline()
                delim = "\t" if head.count("\t") > head.count(",") else ","
                cols = [c.strip().strip('"') for c in head.rstrip("\n").split(delim)]
                if "diseaseId" not in cols or "diseaseType" not in cols:
                    continue
                i_id, i_t = cols.index("diseaseId"), cols.index("diseaseType")
                for row in csv.reader(fh, delimiter=delim):
                    if len(row) > max(i_id, i_t) and row[i_id] in dis_set:
                        dtype.setdefault(row[i_id], row[i_t].strip())
        except Exception:
            continue
    print(f"[types] disease type known for {len(dtype)}/{len(dis)} nodes "
          f"{dict(Counter(dtype.values()))}", flush=True)

    # ---- crosswalk CUI -> identifiers from MGCONSO
    xw = defaultdict(lambda: defaultdict(set))
    sab_map = {"MSH": "MESH", "HPO": "HPO", "OMIM": "OMIM", "ORDO": "ORPHA", "MONDO": "MONDO"}
    if "medgen_conso" in paths:
        with open_text(paths["medgen_conso"]) as fh:
            header = fh.readline().lstrip("#").rstrip("\n").split("|")
            ix = {c: k for k, c in enumerate(header)}
            for line in fh:
                p = line.rstrip("\n").split("|")
                if len(p) < len(header):
                    continue
                cui, sab = p[ix["CUI"]], p[ix["SAB"]]
                if cui in dis_set and sab in sab_map:
                    code = p[ix["SDUI"]] or p[ix["SCUI"]]
                    if code:
                        xw[cui][sab_map[sab]].add(code)
    if "medgen_hpo" in paths:
        with open_text(paths["medgen_hpo"]) as fh:
            fh.readline()
            for line in fh:
                p = line.rstrip("\n").split("|")
                if len(p) >= 2 and p[0] in dis_set and p[1].startswith("HP:"):
                    xw[p[0]]["HPO"].add(p[1])

    # MONDO direct UMLS xrefs from step 1
    mondo_obo = os.path.join(args.ont_dir, "mondo.obo")
    if os.path.exists(mondo_obo):
        cur = None
        with open(mondo_obo, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("id: MONDO:"):
                    cur = line.split(":", 1)[1].strip()
                elif line.startswith("xref: UMLS:") and cur:
                    c = line.split()[1].split(":")[1]
                    if c in dis_set:
                        xw[c]["MONDO"].add(cur)

    # MeSH tree numbers
    mesh_tree = defaultdict(list)
    if "mesh_desc" in paths:
        ui, mns = None, []
        with open(paths["mesh_desc"], encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("*NEWRECORD"):
                    if ui:
                        mesh_tree[ui] = mns
                    ui, mns = None, []
                elif line.startswith("UI = "):
                    ui = line[5:].strip()
                elif line.startswith("MN = "):
                    mns.append(line[5:].strip())
            if ui:
                mesh_tree[ui] = mns
    elif "mesh_desc_xml" in paths:
        import gzip
        import xml.etree.ElementTree as ET
        for _, el in ET.iterparse(gzip.open(paths["mesh_desc_xml"]), events=("end",)):
            if el.tag == "DescriptorRecord":
                ui = el.findtext("DescriptorUI")
                mesh_tree[ui] = [t.text for t in el.iter("TreeNumber")]
                el.clear()

    # ---- coverage
    def has(c, k):
        if k == "MESH_C_tree":
            return any(any(t.startswith("C") for t in mesh_tree.get(m, [])) for m in xw[c]["MESH"])
        return bool(xw[c][k])

    keys = ["MONDO", "MESH", "MESH_C_tree", "HPO", "OMIM", "ORPHA"]
    cov = {k: sum(1 for c in dis if has(c, k)) for k in keys}
    any_ = sum(1 for c in dis if any(has(c, k) for k in ("MONDO", "MESH_C_tree", "HPO")))
    by_type = {}
    for t in sorted(set(dtype.values()) | {"unknown"}):
        nodes = [c for c in dis if dtype.get(c, "unknown") == t]
        if not nodes:
            continue
        by_type[t] = {"n": len(nodes),
                      **{k: round(sum(1 for c in nodes if has(c, k)) / len(nodes), 3) for k in keys},
                      "MONDO_or_MeSHC_or_HPO": round(sum(1 for c in nodes if any(
                          has(c, k) for k in ("MONDO", "MESH_C_tree", "HPO"))) / len(nodes), 3)}
    report = {"n_disease_nodes": len(dis), "coverage_counts": cov,
              "coverage_frac": {k: round(v / len(dis), 4) for k, v in cov.items()},
              "covered_by_MONDO_or_MeSHC_or_HPO": any_,
              "covered_frac_MONDO_or_MeSHC_or_HPO": round(any_ / len(dis), 4),
              "by_disgenet_type": by_type,
              "mesh_descriptors_parsed": len(mesh_tree)}
    json.dump(report, open("coverage_report_step2.json", "w"), indent=2)
    json.dump(manifest, open(man_path, "w"), indent=2)
    json.dump(manifest, open("manifest.json", "w"), indent=2)
    # persist the crosswalk for the edge-building step
    with open(os.path.join(args.ont_dir, "cui_crosswalk.tsv"), "w") as fh:
        fh.write("cui\tdisgenet_type\tsource\tcode\n")
        for c in dis:
            for k, codes in xw[c].items():
                for code in sorted(codes):
                    fh.write(f"{c}\t{dtype.get(c, 'unknown')}\t{k}\t{code}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
