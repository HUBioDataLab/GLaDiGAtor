"""Inference with released GLaDiGAtor weights (single variants or the ensemble).

Weight packages (see scripts/export_weights.py) contain the configuration, the state_dict and the
node embeddings z computed on the full Graph 4. Scoring a gene-disease pair therefore only needs
the decoders: no message passing is run at prediction time.

    from gladigator.inference import Predictor
    p = Predictor.from_dir("weights", graph="data/graphs/GLaDiGAtor_graph4.pt", model="ensemble")
    p.rank_diseases("DNAAF2", top=20)          # DataFrame
    p.score_pairs([("DNAAF2", "C0022521")])
"""
from __future__ import annotations

import glob
import json
import os
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .config import RunConfig
from .data import load_graph
from .model_v3 import GLaDiGAtorV3

VARIANTS = ("GCN", "GATv2", "SRMA", "SRGA")


def load_package(path: str, bundle, device: str = "cpu"):
    pkg = torch.load(path, map_location="cpu", weights_only=False)
    if pkg.get("format") != "gladigator-weights-v1":
        raise ValueError(f"{path} is not a GLaDiGAtor weight package")
    cfg = RunConfig()
    for k, v in pkg["config"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, tuple(v) if isinstance(v, list) and k == "split_ratios" else v)
    prot_dim = bundle.prot_slice.stop - bundle.prot_slice.start
    text_dim = bundle.text_slice.stop - bundle.text_slice.start
    model = GLaDiGAtorV3(prot_dim, text_dim, bundle.is_gene, bundle.prot_slice, bundle.text_slice, cfg)
    missing, unexpected = model.load_state_dict(pkg["state_dict"], strict=False)
    if [m for m in missing if not m.endswith(("num_batches_tracked",))]:
        raise RuntimeError(f"weights do not match the model definition; missing: {missing[:5]}")
    model.eval().to(device)
    return model, pkg["z"].float().to(device), pkg


class Predictor:
    """Scores gene-disease pairs with one variant or the ensemble of variants."""

    def __init__(self, packages: Sequence[str], graph: str, device: str | None = None,
                 disease_names: str | None = None, ref_sample: int = 1_000_000):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bundle = load_graph(graph)
        self.models = [load_package(p, self.bundle, self.device) for p in packages]
        self.names = [os.path.basename(p).replace(".pt", "") for p in packages]
        is_gene = self.bundle.is_gene.numpy()
        self.genes = np.where(is_gene)[0]
        self.diseases = np.where(~is_gene)[0]
        self.gene_of = {s: i for i, s in enumerate(self.bundle.gene_symbol) if s}
        self.dis_of = {str(c): i for i, c in enumerate(self.bundle.node_id) if not is_gene[i]}
        self.dis_name = {}
        if disease_names and os.path.exists(disease_names):
            dn = pd.read_csv(disease_names, sep="\t")
            self.dis_name = dict(zip(dn.cui, dn.name))
            self.name_to_cui = {str(n).lower(): c for c, n in self.dis_name.items()}
        else:
            self.name_to_cui = {}
        kp = self.models[0][2]["known_pairs"].long().numpy()
        self.known = set(zip(np.minimum(kp[0], kp[1]).tolist(), np.maximum(kp[0], kp[1]).tolist()))
        rng = np.random.default_rng(0)
        ref = torch.tensor(np.stack([rng.choice(self.genes, ref_sample), rng.choice(self.diseases, ref_sample)]))
        self.ref_logits = [np.sort(self._logits(i, ref)) for i in range(len(self.models))]

    @classmethod
    def from_dir(cls, weights_dir: str, graph: str, model: str = "ensemble", seeds: Iterable[int] | None = None, **kw):
        files = sorted(glob.glob(os.path.join(weights_dir, "GLaDiGAtor_*_s*.pt")))
        if model.lower() != "ensemble":
            want = {v.lower(): v for v in VARIANTS}.get(model.lower())
            if want is None:
                raise ValueError(f"model must be 'ensemble' or one of {VARIANTS}")
            files = [f for f in files if f"_{want}_s" in os.path.basename(f)]
        if seeds is not None:
            files = [f for f in files if any(f.endswith(f"_s{s}.pt") for s in seeds)]
        if not files:
            raise FileNotFoundError(f"no weight packages for '{model}' in {weights_dir}; run `python predict.py --download`")
        kw.setdefault("disease_names", os.path.join(os.path.dirname(graph), "..", "disease_names.tsv"))
        return cls(files, graph, **kw)

    @torch.no_grad()
    def _logits(self, i: int, pairs: torch.Tensor) -> np.ndarray:
        model, z, _ = self.models[i]
        out = []
        for s in range(0, pairs.shape[1], 500_000):
            out.append(model.decode(z, pairs[:, s:s + 500_000].to(self.device)).float().cpu())
        return torch.cat(out).numpy()

    def _resolve_disease(self, d: str) -> int:
        if d in self.dis_of:
            return self.dis_of[d]
        cui = self.name_to_cui.get(d.lower())
        if cui is not None and cui in self.dis_of:
            return self.dis_of[cui]
        raise KeyError(f"disease '{d}' is not a node of the graph (use a UMLS CUI or an exact DisGeNET name)")

    def _resolve_gene(self, g: str) -> int:
        if g in self.gene_of:
            return self.gene_of[g]
        raise KeyError(f"gene '{g}' is not a node of the graph")

    def _score(self, pairs: np.ndarray) -> pd.DataFrame:
        P = torch.tensor(pairs.T, dtype=torch.long)
        probs, pcts = [], []
        for i in range(len(self.models)):
            lg = self._logits(i, P)
            probs.append(1 / (1 + np.exp(-lg)))
            pcts.append(np.searchsorted(self.ref_logits[i], lg) / len(self.ref_logits[i]))
        g, d = pairs[:, 0], pairs[:, 1]
        df = pd.DataFrame({
            "gene": [self.bundle.gene_symbol[i] for i in g],
            "disease_cui": [str(self.bundle.node_id[i]) for i in d],
            "disease_name": [self.dis_name.get(str(self.bundle.node_id[i]), "") for i in d],
            "probability": np.mean(probs, 0), "percentile": np.mean(pcts, 0),
            "known": [(min(a, b), max(a, b)) in self.known for a, b in zip(g.tolist(), d.tolist())]})
        if len(self.models) > 1:
            for n, p in zip(self.names, probs):
                df[f"p_{n}"] = p
        return df

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> pd.DataFrame:
        arr = np.array([(self._resolve_gene(g), self._resolve_disease(d)) for g, d in pairs])
        return self._score(arr)

    def rank_diseases(self, gene: str, top: int = 50, include_known: bool = False) -> pd.DataFrame:
        gi = self._resolve_gene(gene)
        df = self._score(np.stack([np.full(len(self.diseases), gi), self.diseases], 1))
        if not include_known:
            df = df[~df.known]
        return df.sort_values("probability", ascending=False).head(top).reset_index(drop=True)

    def rank_genes(self, disease: str, top: int = 50, include_known: bool = False) -> pd.DataFrame:
        di = self._resolve_disease(disease)
        df = self._score(np.stack([self.genes, np.full(len(self.genes), di)], 1))
        if not include_known:
            df = df[~df.known]
        return df.sort_values("probability", ascending=False).head(top).reset_index(drop=True)
