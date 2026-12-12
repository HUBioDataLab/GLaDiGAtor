"""Convert training checkpoints (saved with cfg.save_model_dir) into portable weight packages.

Each package holds the model configuration, the state_dict, the node embeddings of the full
Graph 4 (all known associations in the message-passing graph; float16), the validation-selected
threshold and the known pairs. Packages are loaded by gladigator/inference.py without pickling
any Python class, so they survive code refactoring as long as the model definition is unchanged.

usage: python scripts/export_weights.py --ckpt-dir final_models --configs configs/final/G4.json --out weights
"""
import argparse, glob, hashlib, json, os
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt-dir", required=True)
ap.add_argument("--configs", required=True)
ap.add_argument("--out", default="weights")
ap.add_argument("--graph-name", default="GLaDiGAtor_graph4.pt")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
grid = {e["name"]: e["overrides"] for e in json.load(open(args.configs))}
manifest = {"graph": args.graph_name, "models": []}
for f in sorted(glob.glob(os.path.join(args.ckpt_dir, "**", "*.pt"), recursive=True)):
    ck = torch.load(f, map_location="cpu", weights_only=False)
    base = os.path.basename(f).replace(".pt", "")          # e.g. G4-F_SRMA__random__s0
    entry = base.split("__")[0].split("-", 1)[1]           # F_SRMA
    variant = entry.split("_", 1)[1]
    seed = int(base.rsplit("__s", 1)[1])
    ov = {k: v for k, v in grid[entry].items() if k not in ("save_model_dir", "save_scores")}
    pkg = {"format": "gladigator-weights-v1", "variant": variant, "seed": seed, "config": ov,
           "state_dict": {k: v.cpu() for k, v in ck["model"].state_dict().items()},
           "z": ck["z"].half(), "threshold": float(ck.get("threshold", 0.0)),
           "known_pairs": ck["known_pairs"].int()}
    name = f"GLaDiGAtor_{variant}_s{seed}.pt"
    out = os.path.join(args.out, name)
    torch.save(pkg, out)
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    manifest["models"].append({"file": name, "variant": variant, "seed": seed, "sha256": sha,
                               "size_mb": round(os.path.getsize(out) / 1e6, 1)})
    print(name, manifest["models"][-1]["size_mb"], "MB")
json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
