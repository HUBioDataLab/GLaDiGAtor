#!/usr/bin/env python
"""GLaDiGAtor prediction in one line.

  python predict.py --download                                   # fetch weights + Graph 4 (once)
  python predict.py --gene DNAAF2 --top 20                       # diseases for a gene (ensemble)
  python predict.py --disease "Kartagener Syndrome" --top 50     # genes for a disease
  python predict.py --gene NPHP4 CNGB3 --disease C0022680 "Kartagener Syndrome"   # score gene x disease pairs
  python predict.py --pairs my_pairs.tsv --model srma            # score given pairs with one variant
  python predict.py --gene NPHP4 --model gatv2 --out nphp4.tsv   # any of: ensemble, gcn, gatv2, srma, srga
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def download(manifest_path, weights_dir, data_dir):
    man = json.load(open(manifest_path))
    os.makedirs(weights_dir, exist_ok=True); os.makedirs(os.path.join(data_dir, "graphs"), exist_ok=True)
    items = [(m["url"], os.path.join(weights_dir, m["file"]), m.get("sha256")) for m in man["models"]]
    items += [(f["url"], os.path.join(data_dir, f["path"]), f.get("sha256")) for f in man.get("data", [])]
    for url, dst, sha in items:
        if os.path.exists(dst):
            continue
        if "REPLACE" in url:
            sys.exit("weights/manifest.json still has placeholder URLs; set them to the Zenodo record (see README)")
        print(f"downloading {os.path.basename(dst)}", flush=True)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        urllib.request.urlretrieve(url, dst)
        if sha and hashlib.sha256(open(dst, "rb").read()).hexdigest() != sha:
            os.remove(dst); sys.exit(f"checksum mismatch for {dst}")
    print("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ensemble", help="ensemble (default) | gcn | gatv2 | srma | srga")
    ap.add_argument("--gene", nargs="*", default=[])
    ap.add_argument("--disease", nargs="*", default=[], help="UMLS CUI or exact DisGeNET disease name")
    ap.add_argument("--pairs", default="", help="TSV with two columns: gene symbol, disease CUI or name")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--include-known", action="store_true")
    ap.add_argument("--weights", default=os.path.join(HERE, "weights"))
    ap.add_argument("--graph", default=os.path.join(HERE, "data", "graphs", "GLaDiGAtor_graph4.pt"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--download", action="store_true", help="download released weights and Graph 4")
    a = ap.parse_args()
    if a.download:
        download(os.path.join(a.weights, "manifest.json"), a.weights, os.path.join(HERE, "data")); return
    if not (a.gene or a.disease or a.pairs):
        ap.error("give --gene, --disease or --pairs")
    import pandas as pd
    from gladigator.inference import Predictor
    p = Predictor.from_dir(a.weights, a.graph, model=a.model, device=a.device)
    out = []
    if a.gene and a.disease:  # both given: score every gene x disease pair
        out.append(p.score_pairs([(g, d) for g in a.gene for d in a.disease]).assign(query="pair"))
        a.gene, a.disease = [], []
    for g in a.gene:
        out.append(p.rank_diseases(g, a.top, a.include_known).assign(query=g))
    for d in a.disease:
        out.append(p.rank_genes(d, a.top, a.include_known).assign(query=d))
    if a.pairs:
        rows = [l.rstrip("\n").split("\t")[:2] for l in open(a.pairs) if l.strip() and not l.startswith("#")]
        out.append(p.score_pairs(rows).assign(query="pairs"))
    df = pd.concat(out, ignore_index=True)
    cols = ["query", "gene", "disease_cui", "disease_name", "probability", "percentile", "known"]
    df = df[cols + [c for c in df.columns if c not in cols]]
    if a.out:
        df.to_csv(a.out, sep="\t", index=False); print(f"wrote {len(df)} rows to {a.out}")
    else:
        with pd.option_context("display.max_rows", 500, "display.width", 200, "display.max_colwidth", 60):
            print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
