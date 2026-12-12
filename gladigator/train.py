"""Training and evaluation driver."""
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import RunConfig
from .data import (GraphBundle, Splits, apply_feature_ablation, build_uniref_clusters,
                   degree_shortcut_audit, leakage_report, load_graph, make_splits, REL_GD, REL_DD)
from .metrics import (binary_metrics, choose_threshold, cold_start_strata,
                      imbalanced_evaluation, ranking_evaluation)
from .model import GLaDiGAtor, build_adjacencies
from .sampler import NeighborSampler, relabel_pairs


def set_seed(seed: int) -> None:
    """Fix every random number generator used by a run (Python, NumPy, PyTorch CPU and CUDA).

    The data split, negative sampling, cold-start simulation masks, feature-ablation vectors, the ontology
    permutation control and node2vec walks all derive their generators from this seed (seed + fixed offsets),
    so the same seed always gives the same split for every model. Set GLADIGATOR_DETERMINISTIC=1 to also
    request deterministic GPU kernels (slower; some PyTorch Geometric scatter operations have no deterministic
    CUDA implementation and only emit a warning, so bit-identical GPU results are still not guaranteed).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if os.environ.get("GLADIGATOR_DETERMINISTIC") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _pairs_and_labels(splits: Splits, name: str) -> Tuple[torch.Tensor, torch.Tensor]:
    pos, neg = splits.pos[name], splits.neg[name]
    pairs = torch.cat([pos, neg], dim=1)
    labels = torch.cat([torch.ones(pos.shape[1]), torch.zeros(neg.shape[1])])
    return pairs, labels


def _canonical_keys(pairs: torch.Tensor, n: int) -> set:
    if pairs.numel() == 0:
        return set()
    a, b = pairs[0].numpy(), pairs[1].numpy()
    return set((np.minimum(a, b) * n + np.maximum(a, b)).tolist())


def run(cfg: RunConfig, bundle: Optional[GraphBundle] = None,
        clusters: Optional[np.ndarray] = None,
        splits: Optional[Splits] = None) -> Dict[str, object]:
    """Train and evaluate one configuration.

    ``bundle`` and ``clusters`` may be supplied by a sweep driver that has
    already loaded them: both are functions of the graph file and the UniRef
    table alone, not of the config, so reusing them across configurations is
    exact and saves re-reading a 150 MB tensor for every run.
    """
    t0 = time.time()
    set_seed(cfg.seed)
    device = torch.device(cfg.resolved_device())

    if cfg.arch == "v3":
        # v3 layers carry an explicit self transform, so a self-loop in the
        # normalised adjacency would add the node's own state twice and, worse,
        # rescale every other neighbour by the wrong degree.
        cfg.self_loops = False
        if cfg.batch_size:
            raise NotImplementedError(
                "v3 indexes node types and observed degrees on the full node set; "
                "the neighbour sampler relabels nodes, so run v3 with --batch-size 0")

    if cfg.arch == "sota":
        cfg.self_loops = False
    if bundle is None:
        bundle = load_graph(cfg.graph)
    if clusters is None:
        clusters = build_uniref_clusters(cfg.uniref, bundle)
    if splits is None:
        splits = make_splits(bundle, clusters, cfg)
    leak = leakage_report(bundle, splits, cfg)
    audit = degree_shortcut_audit(bundle, splits)
    if cfg.verbose:
        print(f"[data] {json.dumps(splits.stats)}")
        print(f"[leak] {json.dumps(leak)}")
        print(f"[degree-audit] {json.dumps(audit)}")
    if not leak["clean"] and not cfg.leaky_split:
        raise RuntimeError(f"leakage check failed for a run that is not in diagnostic (leaky_split) mode: {leak}")
    if audit.get("max_deviation_from_chance", 0) > 0.10 and not cfg.leaky_split:
        print(f"[warning] a degree-only predictor reaches AUROC "
              f"{0.5 + audit['max_deviation_from_chance']:.3f} on this split; "
              f"the negative sampler, not the model, may be driving the result")

    x = apply_feature_ablation(bundle, cfg).to(device)
    n_nodes = bundle.num_nodes
    merged = cfg.mixing == "single"

    if cfg.arch == "v3":
        from .model_v3 import GLaDiGAtorV3

        prot_dim = bundle.prot_slice.stop - bundle.prot_slice.start
        text_dim = bundle.text_slice.stop - bundle.text_slice.start
        model = GLaDiGAtorV3(prot_dim, text_dim, bundle.is_gene,
                             bundle.prot_slice, bundle.text_slice, cfg).to(device)
        # Statistics come from the (split-independent) node features, and the
        # v3 layers carry an explicit self transform, so self-loops in the
        # adjacency would double-count the node's own state.
        model.fit_standardiser(x)
    elif cfg.arch == "sota":
        from .sota_baselines import BaselineModel
        model = BaselineModel(n_nodes, int(x.shape[1]), bundle.is_gene, bundle.prot_slice,
                              bundle.text_slice, cfg).to(device)
        model.fit_standardiser(x)
        if getattr(cfg, "baseline_input", "") == "node2vec":
            # features from the training gene-disease graph only (as the papers did with
            # their training network); held-out nodes have no walks and get zeros
            from .node2vec_features import node2vec_embeddings
            tr = splits.mp_edges["train"][:, splits.mp_rel["train"] == REL_GD].numpy()
            model.n2v.copy_(node2vec_embeddings(tr, n_nodes, device, seed=cfg.seed))
    else:
        model = GLaDiGAtor(int(x.shape[1]), cfg).to(device)
    mix_params = [p for n, p in model.named_parameters() if n.endswith("mix_logits")]
    other = [p for n, p in model.named_parameters() if not n.endswith("mix_logits")]
    opt = torch.optim.AdamW(
        [{"params": other, "lr": cfg.lr},
         {"params": mix_params, "lr": cfg.lr * cfg.mixing_lr_scale, "weight_decay": 0.0}],
        lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor([cfg.pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_pairs, train_labels = _pairs_and_labels(splits, "train")
    val_pairs, val_labels = _pairs_and_labels(splits, "val")
    test_pairs, test_labels = _pairs_and_labels(splits, "test")

    # ------------------------------------------------------------ adjacencies
    structural_mask = splits.mp_rel["train"] != REL_GD
    struct_edges = splits.mp_edges["train"][:, structural_mask]
    struct_rel = splits.mp_rel["train"][structural_mask]
    train_gd_edges = splits.mp_edges["train"][:, ~structural_mask]
    train_gd_rel = splits.mp_rel["train"][~structural_mask]

    adj_val = build_adjacencies(splits.mp_edges["val"].to(device), splits.mp_rel["val"].to(device),
                                n_nodes, merge=merged, add_self_loops=cfg.self_loops, device=device,
                                num_relations=_nrel(cfg))
    adj_test = build_adjacencies(splits.mp_edges["test"].to(device), splits.mp_rel["test"].to(device),
                                 n_nodes, merge=merged, add_self_loops=cfg.self_loops, device=device,
                                num_relations=_nrel(cfg))

    sampler = None
    if cfg.batch_size and cfg.batch_size > 0:
        sampler = NeighborSampler(splits.mp_edges["train"], splits.mp_rel["train"], n_nodes)
    rng = np.random.default_rng(cfg.seed + 1)

    best = {"score": -np.inf, "epoch": -1, "state": None}
    history: List[Dict[str, float]] = []
    patience_left = cfg.patience if cfg.patience else None
    start_epoch = 0

    # ------------------------------------------------------------ resume
    # The split is a deterministic function of the seed and the config, so a
    # resumed run continues on exactly the same data. Only the training state
    # needs restoring.
    if cfg.resume and cfg.checkpoint and os.path.exists(cfg.checkpoint):
        ck = torch.load(cfg.checkpoint, weights_only=False, map_location=device)
        if ck.get("config_tag") != cfg.tag():
            raise RuntimeError(f"checkpoint {cfg.checkpoint} belongs to run "
                               f"{ck.get('config_tag')!r}, not {cfg.tag()!r}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = int(ck["epoch"])
        history = ck.get("history", [])
        best = {"score": ck["best_score"], "epoch": ck["best_epoch"], "state": ck["best_state"]}
        rng = np.random.default_rng()
        rng.bit_generator.state = ck["rng_state"]
        if cfg.verbose:
            print(f"[resume] {cfg.checkpoint} at epoch {start_epoch}, "
                  f"best {cfg.model_selection} {best['score']:.4f} @ {best['epoch']}")

    def _save_checkpoint(epoch: int) -> None:
        if not cfg.checkpoint:
            return
        os.makedirs(os.path.dirname(cfg.checkpoint) or ".", exist_ok=True)
        torch.save({"config_tag": cfg.tag(), "epoch": epoch,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "best_score": best["score"], "best_epoch": best["epoch"],
                    "best_state": best["state"], "history": history,
                    "rng_state": rng.bit_generator.state}, cfg.checkpoint)

    stopped_early = False
    last_epoch = start_epoch
    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        last_epoch = epoch
        if cfg.max_seconds and (time.time() - t0) > cfg.max_seconds:
            stopped_early = True
            last_epoch = epoch - 1
            if cfg.verbose:
                print(f"[budget] {cfg.max_seconds:.0f}s reached at epoch {last_epoch}; "
                      f"saving and evaluating")
            break
        model.train()
        if sampler is None:
            loss_val = _full_batch_epoch(model, opt, criterion, x, splits, cfg, device,
                                         struct_edges, struct_rel, train_gd_edges,
                                         train_gd_rel, train_pairs, train_labels,
                                         n_nodes, merged, rng)
        else:
            loss_val = _mini_batch_epoch(model, opt, criterion, x, sampler, cfg, device,
                                         train_pairs, train_labels, n_nodes, merged, rng)

        if epoch % cfg.eval_every and epoch != cfg.epochs:
            continue

        model.eval()
        with torch.no_grad():
            z = model.encode(x, adj_val)
            logits = model.decode(z, val_pairs.to(device)).cpu().numpy()
        m = binary_metrics(val_labels.numpy(), logits)
        m["epoch"] = epoch
        m["loss"] = loss_val
        history.append(m)

        key = {"auroc": "auroc", "accuracy": "accuracy", "ap": "ap"}[cfg.model_selection]
        if m[key] > best["score"]:
            best = {"score": m[key], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            patience_left = cfg.patience if cfg.patience else None
        elif patience_left is not None:
            patience_left -= cfg.eval_every
            if patience_left <= 0:
                if cfg.verbose:
                    print(f"[train] early stop at epoch {epoch}")
                break

        if cfg.verbose and (epoch % max(1, cfg.epochs // 10) == 0 or epoch == 1):
            print(f"[train] epoch {epoch:4d}  loss {loss_val:.4f}  "
                  f"val AUROC {m['auroc']:.4f}  val AP {m['ap']:.4f}")

    _save_checkpoint(last_epoch)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()

    # --------------------------------------------------------------- testing
    # The operating point for threshold-dependent metrics is chosen on the
    # validation split and then applied unchanged to the test split.
    with torch.no_grad():
        z_val = model.encode(x, adj_val)
        val_logits = model.decode(z_val, val_pairs.to(device)).cpu().numpy()
    threshold = choose_threshold(val_labels.numpy(), val_logits, "f1")
    del z_val

    with torch.no_grad():
        z_test = model.encode(x, adj_test)

    def score_fn(pairs_np: np.ndarray, chunk: int = 20_000) -> np.ndarray:
        # The neighbour-attention term gathers K neighbour embeddings per pair,
        # so a six-figure pair list must be scored in pieces.
        out = []
        with torch.no_grad():
            for i in range(0, pairs_np.shape[1], chunk):
                p = torch.from_numpy(np.ascontiguousarray(pairs_np[:, i:i + chunk])).long().to(device)
                out.append(model.decode(z_test, p).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    test_logits = score_fn(test_pairs.numpy())

    # Endpoint order is an artefact of how a pair was stored, and in these
    # graphs it is correlated with the label (leakage_report quantifies it).
    # Any scorer that is not invariant to it is reading that correlation, so
    # invariance is asserted rather than assumed.
    _probe = test_pairs.numpy()[:, :2048]
    _order_delta = float(np.abs(score_fn(_probe) - score_fn(_probe[::-1].copy())).max()) \
        if _probe.shape[1] else 0.0
    if _order_delta > 1e-4:
        raise RuntimeError(
            f"scorer is not invariant to endpoint order (max |delta| = {_order_delta:.3e}); "
            f"endpoint order is correlated with the label in these graphs, so an "
            f"order-sensitive model is reading the label off the storage convention")
    results: Dict[str, object] = {
        "config": cfg.to_dict(),
        "split_stats": splits.stats,
        "leakage_report": leak,
        "degree_shortcut_audit": audit,
        "best_epoch": best["epoch"],
        "epochs_completed": last_epoch,
        "training_finished": bool(last_epoch >= cfg.epochs),
        "operating_threshold": threshold,
        "order_invariance_max_abs_diff": _order_delta,
        "relation_weights": model.relation_weights(),
        "test_balanced": binary_metrics(test_labels.numpy(), test_logits, threshold),
        "test_balanced_at_prob_half": binary_metrics(test_labels.numpy(), test_logits, 0.0),
        "val_at_threshold": binary_metrics(val_labels.numpy(), val_logits, threshold),
        "val_best": max(history, key=lambda h: h.get("auroc", 0)) if history else {},
        "history": history,
    }

    cl = getattr(model, "_cold_log", None)
    if cl:
        arr = np.array(cl)
        results["cold_sim_realised"] = {
            "frac_supervised_genes_masked": round(float(arr[:, 0].mean()), 4),
            "frac_supervised_diseases_masked": round(float(arr[:, 1].mean()), 4),
            "frac_supervised_pairs_doubly_cold": round(float(arr[:, 2].mean()), 4)}

    # ---- diagnostics for the cold-start question ---------------------------
    # (1) the semantic branch of a hybrid model, scored on its own. If this is
    #     below the standalone graph-free model, joint training has weakened it.
    if getattr(model, "fusion", None) in ("concat", "residual"):
        model.force_sem_only = True
        try:
            results["test_balanced_sem_branch_only"] = binary_metrics(
                test_labels.numpy(), score_fn(test_pairs.numpy()), threshold)
        finally:
            model.force_sem_only = False
    # (2) how different the structural input is between training and test:
    #     fraction of endpoints with no edge of each relation.
    is_gene_np = bundle.is_gene.numpy()
    tp = test_pairs.numpy()
    t_genes = np.unique(np.where(is_gene_np[tp[0]], tp[0], tp[1]))
    t_dis = np.unique(np.where(is_gene_np[tp[0]], tp[1], tp[0]))
    tr = train_pairs.numpy()
    tr_genes = np.unique(np.where(is_gene_np[tr[0]], tr[0], tr[1]))
    tr_dis = np.unique(np.where(is_gene_np[tr[0]], tr[1], tr[0]))
    results["structural_support"] = {
        "test_genes": _structural_support(splits.mp_edges["test"], splits.mp_rel["test"], t_genes, n_nodes),
        "test_diseases": _structural_support(splits.mp_edges["test"], splits.mp_rel["test"], t_dis, n_nodes),
        "train_genes": _structural_support(splits.mp_edges["train"], splits.mp_rel["train"], tr_genes, n_nodes),
        "train_diseases": _structural_support(splits.mp_edges["train"], splits.mp_rel["train"], tr_dis, n_nodes),
    }

    # (3) test AUROC split by whether the pair's disease has any DD edge in the
    #     test message-passing graph (ontology coverage, for dd_mode=ontology).
    try:
        from sklearn.metrics import roc_auc_score
        me, mr = splits.mp_edges["test"].numpy(), splits.mp_rel["test"].numpy()
        ddeg = np.zeros(n_nodes)
        sel = mr == REL_DD
        np.add.at(ddeg, me[0][sel], 1)
        np.add.at(ddeg, me[1][sel], 1)
        pd_node = np.where(is_gene_np[tp[0]], tp[1], tp[0])
        has = ddeg[pd_node] > 0
        y = test_labels.numpy()
        tl = np.asarray(test_logits)
        subres = {}
        for nm, m in (("with_dd", has), ("without_dd", ~has)):
            if m.sum() and len(np.unique(y[m])) == 2:
                subres[nm] = {"auroc": round(float(roc_auc_score(y[m], tl[m])), 4),
                              "n_pairs": int(m.sum()), "pos_frac": round(float(y[m].mean()), 4)}
        results["test_by_dd_support"] = subres
    except Exception as ex:                               # diagnostic only
        results["test_by_dd_support"] = {"error": repr(ex)}

    # (4) test AUROC by the endpoints' observed support in the test graph:
    #     gene / disease GD degree bins, and PPI degree for genes without GD edges.
    try:
        from sklearn.metrics import roc_auc_score
        me, mr = splits.mp_edges["test"].numpy(), splits.mp_rel["test"].numpy()
        def _deg(rel_id):
            dg = np.zeros(n_nodes)
            sel = mr == rel_id
            np.add.at(dg, me[0][sel], 1); np.add.at(dg, me[1][sel], 1)
            return dg
        gdd, ggd = _deg(REL_GD), _deg(0)
        tg = np.where(is_gene_np[tp[0]], tp[0], tp[1]); tdn = np.where(is_gene_np[tp[0]], tp[1], tp[0])
        y = test_labels.numpy(); tl = np.asarray(test_logits)
        bins = ((0, 0), (1, 2), (3, 10), (11, 10**9))
        def _auc(m):
            if m.sum() >= 20 and len(np.unique(y[m])) == 2:
                return {"auroc": round(float(roc_auc_score(y[m], tl[m])), 4), "n_pairs": int(m.sum())}
            return None
        res = {}
        for lo_, hi_ in bins:
            nm = f"{lo_}-{hi_}" if hi_ < 10**9 else f">={lo_}"
            res[f"gene_gd_{nm}"] = _auc((gdd[tg] >= lo_) & (gdd[tg] <= hi_))
            res[f"disease_gd_{nm}"] = _auc((gdd[tdn] >= lo_) & (gdd[tdn] <= hi_))
            res[f"gdcoldgene_ppi_{nm}"] = _auc((gdd[tg] == 0) & (ggd[tg] >= lo_) & (ggd[tg] <= hi_))
        results["test_by_degree"] = {k: v for k, v in res.items() if v is not None}
    except Exception as ex:
        results["test_by_degree"] = {"error": repr(ex)}

    # imbalanced regimes, reusing the same trained model
    pos_only = splits.pos["test"]
    pos_logits = score_fn(pos_only.numpy())
    neg_by_ratio = {ratio: score_fn(neg.numpy())
                    for ratio, neg in splits.eval_neg.get("test", {}).items() if neg.numel()}
    if neg_by_ratio:
        results["test_imbalanced"] = imbalanced_evaluation(pos_logits, neg_by_ratio,
                                                           threshold=threshold)

    # cold-start strata
    is_gene = bundle.is_gene.numpy()
    results["test_strata"] = cold_start_strata(
        test_labels.numpy(), test_logits, test_pairs.numpy(), is_gene, threshold,
        set(splits.gene_of_split["train"].tolist()),
        set(splits.disease_of_split["train"].tolist()))

    # per-disease ranking
    all_pos_keys: set = set()
    for nm in ("train", "val", "test"):
        all_pos_keys |= _canonical_keys(splits.pos[nm], n_nodes)
    gene_universe = splits.gene_of_split["test"]
    if len(gene_universe) > 1:
        results["test_ranking"] = ranking_evaluation(
            score_fn, splits.pos["test"].numpy(), is_gene, gene_universe,
            all_pos_keys, n_nodes, rng=np.random.default_rng(cfg.seed + 7))

    # parameter-free topological references on the same split and the same graph
    from .baselines import evaluate_baselines
    results["test_topological_baselines"] = evaluate_baselines(
        splits.mp_edges["test"], n_nodes, test_pairs, test_labels.numpy())

    if bool(getattr(cfg, "save_scores", False)):
        # per-pair test scores, for ensembles and post-hoc stratification
        _tp = test_pairs.numpy()
        _me, _mr = splits.mp_edges["test"].numpy(), splits.mp_rel["test"].numpy()
        _gd = np.zeros(n_nodes)
        _sel = _mr == REL_GD
        np.add.at(_gd, _me[0][_sel], 1); np.add.at(_gd, _me[1][_sel], 1)
        results["test_scores"] = {
            "pairs": _tp.tolist(), "labels": test_labels.numpy().astype(int).tolist(),
            "logits": [round(float(v), 5) for v in np.asarray(test_logits)],
            "gd_degree_a": _gd[_tp[0]].astype(int).tolist(), "gd_degree_b": _gd[_tp[1]].astype(int).tolist(),
            "threshold": float(threshold)}
    if getattr(cfg, "save_model_dir", ""):
        import os as _os
        _os.makedirs(cfg.save_model_dir, exist_ok=True)
        _fn = _os.path.join(cfg.save_model_dir, f"{cfg.name or 'run'}__{cfg.split_mode}__s{cfg.seed}.pt")
        torch.save({"model": model, "z": z_test.detach().cpu(), "threshold": float(threshold),
                    "known_pairs": torch.cat([splits.pos[k] for k in ("train", "val", "test")], dim=1)}, _fn)
        results["saved_model"] = _fn
    results["seconds"] = round(time.time() - t0, 1)

    os.makedirs(cfg.out_dir, exist_ok=True)
    tag = cfg.tag()
    with open(os.path.join(cfg.out_dir, f"{tag}.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    if cfg.save_predictions:
        _write_predictions(cfg, bundle, test_pairs, test_labels.numpy(), test_logits, tag)
    if cfg.save_checkpoint:
        torch.save(model.state_dict(), os.path.join(cfg.out_dir, f"{tag}.pt"))

    if cfg.verbose:
        tb = results["test_balanced"]
        print(f"[done] {tag}: test AUROC {tb['auroc']:.4f}  AP {tb['ap']:.4f}  "
              f"acc {tb['accuracy']:.4f}  ({results['seconds']}s)")
    return results


# --------------------------------------------------------------------------- #
# cold-start simulation
# --------------------------------------------------------------------------- #
def _nrel(cfg) -> int:
    return 4 if int(getattr(cfg, "knn_k", 0)) > 0 else 3


def _simulate_cold_start(edges: torch.Tensor, rels: torch.Tensor, is_gene: np.ndarray,
                         train_genes: np.ndarray, train_diseases: np.ndarray, cfg,
                         rng: np.random.Generator,
                         pairs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Make a random subset of training nodes look the way test nodes look.

    Without this, the model is trained only on nodes that have visible
    gene-disease edges and tested on nodes that have none, which is a
    distribution shift by construction:

    * a held-out gene in the unseen-gene split keeps its protein-protein
      interactions but has no disease edges, so masked genes lose their GD
      edges and keep their GG edges;
    * a held-out disease in the unseen-disease split has no gene edges, and its
      disease-disease edges (rebuilt from shared training genes) do not exist
      either, so masked diseases lose both GD and DD edges and are isolated.

    Masks are drawn per epoch, per node, independently of the labels, and the
    permuted negative sampler shares the gene and disease marginals of the
    positives, so a masked node is as likely to sit in a negative as in a
    positive: this adds no shortcut. Returns a boolean keep-mask over ``edges``.
    """
    keep = torch.ones(edges.shape[1], dtype=torch.bool)
    _simulate_cold_start.last_masks = None
    pg = float(getattr(cfg, "cold_sim_gene", 0.0))
    pd_ = float(getattr(cfg, "cold_sim_disease", 0.0))
    pp = float(getattr(cfg, "cold_sim_pair", 0.0))
    if (pg <= 0 and pd_ <= 0 and pp <= 0) or edges.numel() == 0:
        return keep
    n = is_gene.shape[0]
    g_mask = np.zeros(n, dtype=bool)
    d_mask = np.zeros(n, dtype=bool)
    if pg > 0 and len(train_genes):
        g_mask[rng.choice(train_genes, size=max(1, int(pg * len(train_genes))), replace=False)] = True
    if pd_ > 0 and len(train_diseases):
        d_mask[rng.choice(train_diseases, size=max(1, int(pd_ * len(train_diseases))), replace=False)] = True
    # Joint masking: with independent per-node masks both endpoints of a pair are
    # cold together only pg*pd of the time (9% at 0.3/0.3), whereas a test pair
    # in the doubly-unseen protocol is always in that state. Here a fraction pp
    # of this epoch's supervised pairs - positives and negatives mixed, chosen
    # without looking at the label - have BOTH endpoints masked.
    if pp > 0 and pairs is not None and pairs.numel():
        P = pairs.numpy()
        k = max(1, int(pp * P.shape[1]))
        sel = rng.choice(P.shape[1], size=k, replace=False)
        a, b = P[0, sel], P[1, sel]
        g_sel = np.where(is_gene[a], a, b)
        d_sel = np.where(is_gene[a], b, a)
        g_mask[g_sel] = True
        d_mask[d_sel] = True
    e = edges.numpy()
    r = rels.numpy()
    touch_g = g_mask[e[0]] | g_mask[e[1]]
    touch_d = d_mask[e[0]] | d_mask[e[1]]
    # Ontology DD edges are external knowledge that a held-out disease also has
    # at test time, so a simulated-cold disease keeps them; only DD edges derived
    # from gene overlap would be absent for a truly unseen disease.
    if getattr(cfg, "dd_mode", "") == "ontology":
        drop = (r == REL_GD) & (touch_g | touch_d)
    else:
        drop = ((r == REL_GD) & (touch_g | touch_d)) | ((r == REL_DD) & touch_d)
    _simulate_cold_start.last_masks = (g_mask, d_mask)
    return torch.from_numpy(~drop)


def _structural_support(edges: torch.Tensor, rels: torch.Tensor, nodes: np.ndarray,
                        num_nodes: int) -> Dict[str, float]:
    """Fraction of ``nodes`` with no edge of each relation in the given graph."""
    out: Dict[str, float] = {}
    if len(nodes) == 0:
        return out
    e = edges.numpy()
    r = rels.numpy()
    for name, rid in (("GG", 0), ("DD", 1), ("GD", 2)):
        deg = np.zeros(num_nodes)
        sel = r == rid
        np.add.at(deg, e[0][sel], 1)
        np.add.at(deg, e[1][sel], 1)
        out[f"frac_no_{name}"] = round(float((deg[nodes] == 0).mean()), 4)
    deg_all = np.zeros(num_nodes)
    np.add.at(deg_all, e[0], 1)
    np.add.at(deg_all, e[1], 1)
    out["frac_isolated"] = round(float((deg_all[nodes] == 0).mean()), 4)
    return out


# --------------------------------------------------------------------------- #
# epochs
# --------------------------------------------------------------------------- #
def _full_batch_epoch(model, opt, criterion, x, splits, cfg, device, struct_edges,
                      struct_rel, train_gd_edges, train_gd_rel, train_pairs,
                      train_labels, n_nodes, merged, rng) -> float:
    """One full-batch step.

    Training gene-disease edges are split each epoch into a message half and a
    supervision half, so no positive edge is ever used as evidence for itself.
    Over epochs every edge plays both roles.
    """
    n_gd = train_gd_edges.shape[1]
    if cfg.exclude_target_edges and not cfg.leaky_split and n_gd > 1:
        perm = rng.permutation(n_gd)
        n_msg = max(1, int(0.5 * n_gd))
        msg_idx = torch.from_numpy(perm[:n_msg])
        sup_idx = torch.from_numpy(perm[n_msg:])
        edges = torch.cat([struct_edges, train_gd_edges[:, msg_idx]], dim=1)
        rels = torch.cat([struct_rel, train_gd_rel[msg_idx]])

        pos_pairs = train_gd_edges[:, sup_idx]
        neg_all = splits.neg["train"]
        n_neg = min(pos_pairs.shape[1], neg_all.shape[1])
        neg_sel = torch.from_numpy(rng.choice(neg_all.shape[1], size=n_neg, replace=False))
        neg_pairs = neg_all[:, neg_sel]
        pairs = torch.cat([pos_pairs, neg_pairs], dim=1)
        labels = torch.cat([torch.ones(pos_pairs.shape[1]), torch.zeros(n_neg)])
    else:
        edges = torch.cat([struct_edges, train_gd_edges], dim=1)
        rels = torch.cat([struct_rel, train_gd_rel])
        pairs, labels = train_pairs, train_labels

    if hasattr(model, "is_gene"):
        keep = _simulate_cold_start(edges, rels, model.is_gene.cpu().numpy(),
                                    splits.gene_of_split["train"],
                                    splits.disease_of_split["train"], cfg, rng, pairs=pairs)
        edges, rels = edges[:, keep], rels[keep]

    adj = build_adjacencies(edges.to(device), rels.to(device), n_nodes, merge=merged,
                            add_self_loops=cfg.self_loops, device=device,
                                num_relations=_nrel(cfg))
    opt.zero_grad()
    z = model.encode(x, adj)
    labels_d = labels.to(device)
    out = model.decode(z, pairs.to(device))
    masks = getattr(_simulate_cold_start, "last_masks", None) if hasattr(model, "is_gene") else None
    w_cold = float(getattr(cfg, "cold_pair_loss_weight", 1.0))
    if masks is not None:
        g_mask, d_mask = masks
        ig = model.is_gene.cpu().numpy()
        P = pairs.numpy()
        g_end = np.where(ig[P[0]], P[0], P[1])
        d_end = np.where(ig[P[0]], P[1], P[0])
        both = g_mask[g_end] & d_mask[d_end]
        # what the simulation actually did this epoch, so a design that masks far
        # more than intended cannot pass unnoticed again
        log = getattr(model, "_cold_log", [])
        log.append((float(g_mask[np.unique(g_end)].mean()), float(d_mask[np.unique(d_end)].mean()),
                    float(both.mean())))
        model._cold_log = log
    if masks is not None and w_cold != 1.0:
        wts = torch.from_numpy(np.where(both, w_cold, 1.0).astype(np.float32)).to(device)
        per = nn.functional.binary_cross_entropy_with_logits(
            out, labels_d, pos_weight=criterion.pos_weight, reduction="none")
        loss = (per * wts).sum() / wts.sum()
    else:
        loss = criterion(out, labels_d)
    if hasattr(model, "aux_loss"):
        loss = loss + model.aux_loss()
    # Branch supervision: the semantic score is trained to be a full predictor
    # on its own, so the structural path cannot absorb the training signal and
    # leave the semantic path weak for the pairs where it is the only input.
    w = float(getattr(cfg, "v3_branch_weight", 0.0))
    sem = getattr(model, "_last_sem_logits", None)
    if w > 0 and sem is not None:
        loss = loss + w * criterion(sem, labels_d)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def _mini_batch_epoch(model, opt, criterion, x, sampler, cfg, device, train_pairs,
                      train_labels, n_nodes, merged, rng) -> float:
    order = rng.permutation(train_pairs.shape[1])
    total, seen = 0.0, 0
    for start in range(0, len(order), cfg.batch_size):
        idx = order[start:start + cfg.batch_size]
        pairs = train_pairs[:, torch.from_numpy(idx)]
        labels = train_labels[torch.from_numpy(idx)]
        seeds = np.unique(np.concatenate([pairs[0].numpy(), pairs[1].numpy()]))
        exclude = _canonical_keys(pairs[:, labels.bool()], n_nodes) if cfg.exclude_target_edges else None
        nodes, sub_edges, sub_rel, mapping = sampler.sample(seeds, cfg.fanouts, rng, exclude)
        adj = build_adjacencies(sub_edges.to(device), sub_rel.to(device), len(nodes),
                                merge=merged, add_self_loops=cfg.self_loops, device=device,
                                num_relations=_nrel(cfg))
        sub_x = x.index_select(0, torch.from_numpy(nodes).to(device))
        local = relabel_pairs(pairs, mapping).to(device)

        opt.zero_grad()
        z = model.encode(sub_x, adj)
        out = model.decode(z, local)
        loss = criterion(out, labels.to(device))
        if hasattr(model, "aux_loss"):
            loss = loss + model.aux_loss()
        loss.backward()
        opt.step()
        total += float(loss.detach().cpu()) * len(idx)
        seen += len(idx)
    return total / max(1, seen)


def _write_predictions(cfg, bundle, pairs, labels, logits, tag) -> None:
    import csv

    path = os.path.join(cfg.out_dir, f"{tag}_test_predictions.csv")
    prob = 1.0 / (1.0 + np.exp(-logits))
    is_gene = bundle.is_gene.numpy()
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene_id", "gene_symbol", "disease_id", "label", "probability"])
        a, b = pairs[0].numpy(), pairs[1].numpy()
        for i in range(len(labels)):
            g, d = (a[i], b[i]) if is_gene[a[i]] else (b[i], a[i])
            w.writerow([bundle.node_id[g], bundle.gene_symbol[g], bundle.node_id[d],
                        int(labels[i]), round(float(prob[i]), 6)])
