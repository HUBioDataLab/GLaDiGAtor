"""Download the input graphs and the derived data used by all experiments into data/.

Files and checksums are listed in data/manifest.json. Derived data (ontology disease-disease
relations for each graph, publication years of associations and interactions, disease names)
can also be rebuilt from the primary sources with ontology_build/ and temporal_build/.
"""
import hashlib, json, os, sys, tarfile, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
man = json.load(open(os.path.join(HERE, "data", "manifest.json")))
for f in man["files"]:
    dst = os.path.join(HERE, "data", f["path"])
    if os.path.exists(dst) and (not f.get("sha256") or hashlib.sha256(open(dst, "rb").read()).hexdigest() == f["sha256"]):
        print("ok      ", f["path"]); continue
    if f["url"] == "MANUAL":
        print("manual  ", f["path"], "-", f.get("note", "download manually")); continue
    if "REPLACE" in f["url"]:
        sys.exit(f"data/manifest.json still holds a placeholder URL for {f['path']}; see README, section 'Data'")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print("download", f["path"], flush=True)
    urllib.request.urlretrieve(f["url"], dst)
    if f.get("extract"):
        with tarfile.open(dst) as t:
            t.extractall(os.path.dirname(dst))
print("data ready in", os.path.join(HERE, "data"))
