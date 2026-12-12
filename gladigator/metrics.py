"""Evaluation.

Reports, besides the standard metrics:

* performance under realistic class imbalance, not only the balanced 1:1 setting;
* retrieval-style ranking metrics, which is how a prioritisation tool is actually
  used;
* results broken down by whether the gene and the disease were seen in training.

Both PR-AUC conventions are reported: average precision (the standard estimator)
and the trapezoidal integral of the precision-recall curve.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, auc, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def choose_threshold(y_true: np.ndarray, logits: np.ndarray, objective: str = "f1") -> float:
    """Pick the operating point on validation data.

    Threshold-dependent metrics (accuracy, F1, precision, recall, specificity)
    are only meaningful at a stated operating point. The threshold is chosen on the validation split and then applied unchanged to the
    test split.
    """
    order = np.argsort(logits)
    cand = np.unique(logits[order])
    if cand.size > 512:
        cand = np.quantile(cand, np.linspace(0, 1, 512))
    best_t, best_v = 0.0, -np.inf
    for t in cand:
        pred = (logits >= t).astype(int)
        if objective == "youden":
            tp = ((pred == 1) & (y_true == 1)).sum()
            fn = ((pred == 0) & (y_true == 1)).sum()
            tn = ((pred == 0) & (y_true == 0)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            v = sens + spec - 1
        else:
            v = f1_score(y_true, pred, zero_division=0)
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return best_t


def binary_metrics(y_true: np.ndarray, logits: np.ndarray,
                   threshold: float = 0.0) -> Dict[str, float]:
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (logits >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "threshold": float(threshold),
    }
    neg = y_true == 0
    out["specificity"] = float((pred[neg] == 0).mean()) if neg.any() else float("nan")
    out["balanced_accuracy"] = 0.5 * (out["recall"] + out["specificity"]) if neg.any() else float("nan")
    from sklearn.metrics import matthews_corrcoef
    out["mcc"] = matthews_corrcoef(y_true, pred) if len(np.unique(y_true)) > 1 else float("nan")
    if len(np.unique(y_true)) > 1:
        out["auroc"] = roc_auc_score(y_true, prob)
        out["ap"] = average_precision_score(y_true, prob)
        pr, rc, _ = precision_recall_curve(y_true, prob)
        out["pr_auc_trapz"] = auc(rc, pr)
    else:
        out["auroc"] = out["ap"] = out["pr_auc_trapz"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def precision_at_k(y_true: np.ndarray, logits: np.ndarray, ks: Sequence[int]) -> Dict[str, float]:
    order = np.argsort(-logits)
    y = y_true[order]
    out = {}
    for k in ks:
        k = min(k, len(y))
        if k > 0:
            out[f"precision@{k}"] = float(y[:k].mean())
    return out


def imbalanced_evaluation(pos_logits: np.ndarray, neg_logits_by_ratio: Dict[int, np.ndarray],
                          ks: Sequence[int] = (10, 50, 100),
                          threshold: float = 0.0) -> Dict[str, Dict[str, float]]:
    """Score the same positives against progressively larger negative pools.

    Nothing is retrained: this reuses one trained model and only changes how many
    negatives it is asked to reject, which is the cheap way to show what the
    balanced numbers hide.
    """
    out: Dict[str, Dict[str, float]] = {}
    for ratio, neg in sorted(neg_logits_by_ratio.items()):
        y = np.concatenate([np.ones(len(pos_logits)), np.zeros(len(neg))])
        s = np.concatenate([pos_logits, neg])
        row = binary_metrics(y, s, threshold)
        row.update(precision_at_k(y, s, ks))
        row["n_negatives"] = float(len(neg))
        out[f"1:{ratio}"] = row
    return out


def ranking_evaluation(score_fn: Callable[[np.ndarray], np.ndarray],
                       positives: np.ndarray, is_gene: np.ndarray,
                       gene_universe: np.ndarray, known_positive_keys: set,
                       num_nodes: int, ks: Sequence[int] = (1, 3, 10, 50),
                       max_diseases: int = 1000, max_queries: int = 1500,
                       chunk: int = 20_000,
                       rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Per-disease retrieval: rank each held-out gene against the candidate pool.

    For every disease in the held-out set, all genes of that split's universe are
    scored; genes already known to be associated with the disease in any split
    (other than the target being ranked) are filtered out so they cannot occupy
    the top of the list.
    """
    rng = rng or np.random.default_rng(0)
    gene_ep = np.where(is_gene[positives[0]], positives[0], positives[1])
    dis_ep = np.where(is_gene[positives[0]], positives[1], positives[0])

    by_disease: Dict[int, List[int]] = {}
    for g, d in zip(gene_ep.tolist(), dis_ep.tolist()):
        by_disease.setdefault(d, []).append(g)

    diseases = list(by_disease)
    if len(diseases) > max_diseases:
        diseases = list(rng.choice(diseases, size=max_diseases, replace=False))

    hits = {k: 0 for k in ks}
    rr_sum = 0.0
    n_queries = 0
    for d in diseases:
        if n_queries >= max_queries:          # bound the cost on the large graphs
            break
        targets = by_disease[int(d)]
        cand = gene_universe
        lo = np.minimum(cand, d)
        hi = np.maximum(cand, d)
        keys = lo * num_nodes + hi
        known = np.fromiter(known_positive_keys, dtype=np.int64, count=len(known_positive_keys))
        blocked = np.isin(keys, known)
        for t in targets:
            t_lo, t_hi = min(t, d), max(t, d)
            allow = blocked.copy()
            allow[cand == t] = False                     # the target itself stays in the pool
            pool = cand[~allow]
            pairs = np.stack([np.full(pool.size, d, dtype=np.int64), pool])
            scores = np.concatenate([score_fn(pairs[:, i:i + chunk])
                                     for i in range(0, pool.size, chunk)]) if pool.size else np.zeros(0)
            if scores.size == 0:
                continue
            target_pos = int(np.where(pool == t)[0][0])
            rank = int((scores > scores[target_pos]).sum()) + 1
            rr_sum += 1.0 / rank
            for k in ks:
                if rank <= k:
                    hits[k] += 1
            n_queries += 1
    if n_queries == 0:
        return {}
    out = {f"hits@{k}": hits[k] / n_queries for k in ks}
    out["mrr"] = rr_sum / n_queries
    out["n_ranking_queries"] = float(n_queries)
    return out


def cold_start_strata(y_true: np.ndarray, logits: np.ndarray, pairs: np.ndarray,
                      is_gene: np.ndarray, threshold: float, train_genes: set,
                      train_diseases: set) -> Dict[str, Dict[str, float]]:
    """Split the test predictions by what the model had already seen."""
    gene_ep = np.where(is_gene[pairs[0]], pairs[0], pairs[1])
    dis_ep = np.where(is_gene[pairs[0]], pairs[1], pairs[0])
    seen_g = np.array([int(g) in train_genes for g in gene_ep])
    seen_d = np.array([int(d) in train_diseases for d in dis_ep])

    out: Dict[str, Dict[str, float]] = {}
    for name, mask in (
        ("seen_gene_seen_disease", seen_g & seen_d),
        ("unseen_gene_seen_disease", ~seen_g & seen_d),
        ("seen_gene_unseen_disease", seen_g & ~seen_d),
        ("unseen_gene_unseen_disease", ~seen_g & ~seen_d),
    ):
        if mask.sum() < 10 or len(np.unique(y_true[mask])) < 2:
            continue
        row = binary_metrics(y_true[mask], logits[mask], threshold)
        row["n"] = float(mask.sum())
        out[name] = row
    return out
