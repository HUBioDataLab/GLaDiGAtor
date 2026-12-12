"""Download disease ontologies and measure how much of the graph they cover.

Step 1 of adding ontology-based disease-disease (DD) edges. Nothing here builds
edges yet; it answers two questions first:

1. Provenance: what exactly was downloaded, from where, when, and which release.
   Every file gets a manifest row (URL, retrieval time, HTTP Last-Modified,
   sha256, size, and the release/version string declared inside the file).
2. Coverage: what fraction of the graph's disease nodes (UMLS CUIs) each
   resource can place, via the UMLS cross-references the resource itself
   carries. A source that covers 5% of diseases is not worth an edge type.

Date information is kept at the finest grain each source offers:
* release date of the file (all sources);
* per-term ``creation_date`` for ontology terms that declare one (MONDO, DO, HPO);
* per-annotation biocuration date for HPO disease-phenotype annotations.
Ontology is-a links carry no date of their own in a single release; a per-link
"first seen" date requires diffing archived releases and is deferred until a
temporal split is actually run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import urllib.request
from collections import defaultdict

SOURCES = {
    # name: (url, kind)
    "mondo": ("https://github.com/monarch-initiative/mondo/releases/latest/download/mondo.obo", "obo"),
    "doid": ("https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo", "obo"),
    "hpo": ("https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo", "obo"),
    "hpo_annotations": ("https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa", "hpoa"),
    "mesh_trees": ("https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/meshtrees/mtrees{year}.bin", "mtrees"),
}


def fetch(name: str, url: str, out_dir: str) -> dict:
    path = os.path.join(out_dir, os.path.basename(url.split("?")[0]))
    t0 = dt.datetime.now(dt.timezone.utc)
    with urllib.request.urlopen(urllib.request.Request(url), timeout=300) as r:
        data = r.read()
        last_mod = r.headers.get("Last-Modified")
        final_url = r.geturl()
    with open(path, "wb") as fh:
        fh.write(data)
    return {"source": name, "url": url, "final_url": final_url, "path": path,
            "retrieved_utc": t0.isoformat(timespec="seconds"), "http_last_modified": last_mod,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def parse_obo(path: str) -> dict:
    """Minimal OBO reader: id, name, is_a, xref, creation_date, obsolete."""
    header, terms, cur = {}, {}, None
    in_header = True
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("["):
                in_header = False
                if cur and cur.get("id"):
                    terms[cur["id"]] = cur
                cur = {"is_a": [], "xref": [], "obsolete": False} if line == "[Term]" else None
                continue
            if in_header:
                if ":" in line:
                    k, v = line.split(":", 1)
                    header.setdefault(k.strip(), v.strip())
                continue
            if cur is None or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "id":
                cur["id"] = v
            elif k == "name":
                cur["name"] = v
            elif k == "is_a":
                cur["is_a"].append(v.split("!")[0].strip().split(" ")[0])
            elif k == "xref":
                cur["xref"].append(v.split(" ")[0])
            elif k == "creation_date":
                cur["creation_date"] = v
            elif k == "is_obsolete" and v == "true":
                cur["obsolete"] = True
            elif k == "property_value" and "creation_date" in v and "creation_date" not in cur:
                m = re.search(r'"([^"]+)"', v)
                if m:
                    cur["creation_date"] = m.group(1)
        if cur and cur.get("id"):
            terms[cur["id"]] = cur
    return {"header": header, "terms": terms}


CUI_RE = re.compile(r"^(?:UMLS|UMLS_CUI)[:_](C\d{7})$")


def cui_index(terms: dict) -> dict:
    """UMLS CUI -> set of ontology term ids, from the ontology's own xrefs."""
    idx = defaultdict(set)
    for tid, t in terms.items():
        if t["obsolete"]:
            continue
        for x in t["xref"]:
            m = CUI_RE.match(x)
            if m:
                idx[m.group(1)].add(tid)
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--out-dir", default="ontology_raw")
    ap.add_argument("--mesh-year", default=str(dt.date.today().year))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- 1. download with provenance; a failure is recorded, not fatal
    manifest = []
    for name, (url, kind) in SOURCES.items():
        url = url.format(year=args.mesh_year)
        try:
            row = fetch(name, url, args.out_dir)
        except Exception as e:
            row = {"source": name, "url": url, "error": repr(e)}
            if name == "mesh_trees":                 # the new year's file may not exist yet
                prev = url.replace(args.mesh_year, str(int(args.mesh_year) - 1))
                try:
                    row = fetch(name, prev, args.out_dir)
                except Exception as e2:
                    row = {"source": name, "url": prev, "error": repr(e2)}
        row["kind"] = kind
        manifest.append(row)
        print(f"[fetch] {name}: {row.get('bytes', 'FAILED')} {row.get('error', '')}", flush=True)

    # ---- 2. graph disease nodes
    import torch
    g = torch.load(args.graph, weights_only=False, map_location="cpu")
    disease_cuis = sorted({i for i, s in zip(list(g.id), list(g.gene_smybol)) if s == ""})
    n_dis = len(disease_cuis)
    cui_like = sum(1 for c in disease_cuis if re.match(r"^C\d{7}$", c))
    print(f"[graph] {n_dis} disease nodes, {cui_like} look like UMLS CUIs", flush=True)

    # ---- 3. declared version, date availability, and coverage per source
    report = {"graph": args.graph, "n_disease_nodes": n_dis, "n_cui_like": cui_like, "sources": {}}
    union = set()
    for row in manifest:
        if "error" in row:
            continue
        if row["kind"] == "obo":
            o = parse_obo(row["path"])
            live = {k: t for k, t in o["terms"].items() if not t["obsolete"]}
            idx = cui_index(o["terms"])
            covered = [c for c in disease_cuis if c in idx]
            union |= set(covered)
            row["declared_version"] = o["header"].get("data-version") or o["header"].get("date")
            report["sources"][row["source"]] = {
                "declared_version": row["declared_version"],
                "n_terms": len(live),
                "n_terms_with_creation_date": sum(1 for t in live.values() if t.get("creation_date")),
                "n_is_a_links": sum(len(t["is_a"]) for t in live.values()),
                "n_cuis_xrefed": len(idx),
                "graph_diseases_covered": len(covered),
                "graph_coverage_frac": round(len(covered) / max(1, n_dis), 4),
            }
        elif row["kind"] == "hpoa":
            n, dated, dbs = 0, 0, defaultdict(int)
            with open(row["path"], encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("#"):
                        if line[1:].split(":")[0].strip() in ("version", "date", "description"):
                            row.setdefault("declared_version", line.strip("#\n "))
                        continue
                    if line.startswith("database_id"):
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 12:
                        continue
                    n += 1
                    dbs[parts[0].split(":")[0]] += 1
                    if re.search(r"\[\d{4}-\d{2}-\d{2}\]", parts[-1]):
                        dated += 1
            report["sources"]["hpo_annotations"] = {
                "declared_version": row.get("declared_version"), "n_annotations": n,
                "n_with_biocuration_date": dated, "by_disease_db": dict(dbs)}
        elif row["kind"] == "mtrees":
            with open(row["path"], encoding="utf-8", errors="replace") as fh:
                c_terms = sum(1 for line in fh if ";C" in line)
            report["sources"]["mesh_trees"] = {"declared_version": os.path.basename(row["path"]),
                                               "n_disease_tree_entries_C": c_terms}
    report["graph_diseases_covered_by_any_obo"] = len(union)
    report["graph_coverage_any_obo_frac"] = round(len(union) / max(1, n_dis), 4)

    for p in (os.path.join(args.out_dir, "manifest.json"), "manifest.json"):
        with open(p, "w") as fh:
            json.dump(manifest, fh, indent=2)
    with open("coverage_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
