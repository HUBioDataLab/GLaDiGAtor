"""Command line entry point.

    python -m gladigator.run --graph graph-files/GLaDiGAtor_graph2.pt \
                             --uniref graph-files/GeneFeatures_Uniref50.csv \
                             --name Graph2 --split-mode gene --seed 0

The same entry point covers the DisGeNET graph variants, the SkipGNN benchmark
and the OGB benchmark; only --graph and --split-ratios change.
"""
from __future__ import annotations

import argparse
from typing import List, Optional, Sequence

from .config import RunConfig
from .train import run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GLaDiGAtor v2")
    p.add_argument("--graph", required=True)
    p.add_argument("--uniref", default="graph-files/GeneFeatures_Uniref50.csv")
    p.add_argument("--name", default="")
    p.add_argument("--out-dir", default="results")

    p.add_argument("--split-mode", default="gene",
                   choices=["gene", "gene_warm", "disease", "both", "random"])
    p.add_argument("--split-ratios", default="0.8,0.1,0.1")
    p.add_argument("--leaky-split", action="store_true",
                   help="diagnostic: draw the message-passing graph independently of the split (leakage analysis only)")
    p.add_argument("--keep-target-edges", action="store_true",
                   help="diagnostic: do not hide supervision edges from the encoder")

    p.add_argument("--neg-ratio", type=float, default=1.0)
    p.add_argument("--negatives", default="permuted", choices=["permuted", "degree", "uniform"],
                   help="permuted keeps the degree marginals of the positives (default)")
    p.add_argument("--global-negatives", action="store_true",
                   help="draw negatives from all genes rather than the split's own genes")
    p.add_argument("--eval-neg-ratios", default="1,10,50,100")
    p.add_argument("--dd-mode", default="recomputed", choices=["recomputed", "as_given", "none"],
                   help="disease-disease edges: rebuilt from training associations (default), "
                        "as shipped (leaks held-out associations), or dropped")
    p.add_argument("--dd-jaccard-min", type=float, default=0.1)

    p.add_argument("--arch", default="v2", choices=["v2", "v3"],
                   help="v3 is the GLaDiGAtor encoder; v2 is a simple multi-relation GCN reference")
    p.add_argument("--v3-hidden", type=int, default=256)
    p.add_argument("--v3-layers", type=int, default=3)
    p.add_argument("--v3-gate", default="node", choices=["node", "global", "uniform"])
    p.add_argument("--v3-no-jk", action="store_true")
    p.add_argument("--v3-fusion", default="concat",
                   choices=["concat", "residual", "gate", "struct", "sem", "mean"])
    p.add_argument("--v3-branch-weight", type=float, default=0.0)
    p.add_argument("--cold-sim-gene", type=float, default=0.0)
    p.add_argument("--cold-sim-disease", type=float, default=0.0)
    p.add_argument("--v3-decoder-hidden", type=int, default=256)
    p.add_argument("--v3-decoder-dropout", type=float, default=0.2)
    p.add_argument("--v3-align", default="cosine", choices=["cosine", "mse"])
    p.add_argument("--v3-align-weight", type=float, default=0.1)
    p.add_argument("--v3-input-dropout", type=float, default=0.1)
    p.add_argument("--v3-no-standardise", action="store_true")
    p.add_argument("--v3-no-neighbor-attention", action="store_true")
    p.add_argument("--v3-nbr-neighbors", type=int, default=16)

    p.add_argument("--hidden-dim", type=int, default=112)
    p.add_argument("--out-dim", type=int, default=28)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--no-final-activation", action="store_true")
    p.add_argument("--dropout-final", action="store_true")
    p.add_argument("--shared-weights", action="store_true",
                   help="one weight matrix shared by all relations")
    p.add_argument("--mixing", default="learned", choices=["learned", "uniform", "single"])
    p.add_argument("--decoder", default="bilinear", choices=["bilinear", "diagonal", "inner", "mlp"])

    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=0, help="0 = full batch")
    p.add_argument("--fanouts", default="25,10")
    p.add_argument("--pos-weight", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--model-selection", default="auroc", choices=["auroc", "accuracy", "ap"])
    p.add_argument("--checkpoint", default="", help="path to save/restore training state")
    p.add_argument("--resume", action="store_true", help="continue from --checkpoint if present")
    p.add_argument("--max-seconds", type=float, default=0.0,
                   help="stop training after this many seconds, save, and still evaluate")

    p.add_argument("--ablate-features", default="none",
                   choices=["none", "prott5", "biobert", "both"])
    p.add_argument("--feature-ablation-mode", default="zero", choices=["zero", "random"])
    p.add_argument("--ablate-relations", default="", help="comma separated: GG,DD")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--save-checkpoint", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def config_from_args(a: argparse.Namespace) -> RunConfig:
    ratios = tuple(float(v) for v in a.split_ratios.split(","))
    return RunConfig(
        graph=a.graph, uniref=a.uniref, name=a.name or "run", out_dir=a.out_dir,
        split_ratios=ratios, split_mode=a.split_mode, leaky_split=a.leaky_split,
        exclude_target_edges=not a.keep_target_edges,
        neg_ratio=a.neg_ratio, negative_mode=a.negatives,
        negatives_within_split=not a.global_negatives,
        eval_neg_ratios=tuple(int(v) for v in a.eval_neg_ratios.split(",") if v),
        dd_mode=a.dd_mode, dd_jaccard_min=a.dd_jaccard_min,
        arch=a.arch, v3_hidden=a.v3_hidden, v3_layers=a.v3_layers, v3_gate=a.v3_gate,
        v3_jk=not a.v3_no_jk, v3_fusion=a.v3_fusion, v3_align=a.v3_align,
        v3_decoder_hidden=a.v3_decoder_hidden, v3_decoder_dropout=a.v3_decoder_dropout,
        v3_branch_weight=a.v3_branch_weight, cold_sim_gene=a.cold_sim_gene,
        cold_sim_disease=a.cold_sim_disease,
        v3_align_weight=a.v3_align_weight, v3_input_dropout=a.v3_input_dropout,
        v3_standardise=not a.v3_no_standardise,
        v3_neighbor_attention=not a.v3_no_neighbor_attention,
        v3_nbr_neighbors=a.v3_nbr_neighbors,
        hidden_dim=a.hidden_dim, out_dim=a.out_dim, dropout=a.dropout,
        final_activation=not a.no_final_activation, dropout_final=a.dropout_final,
        relation_specific_weights=not a.shared_weights, mixing=a.mixing, decoder=a.decoder,
        epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size,
        fanouts=tuple(int(v) for v in a.fanouts.split(",") if v),
        pos_weight=a.pos_weight, eval_every=a.eval_every, patience=a.patience,
        model_selection=a.model_selection, checkpoint=a.checkpoint, resume=a.resume,
        max_seconds=a.max_seconds,
        ablate_features=a.ablate_features, feature_ablation_mode=a.feature_ablation_mode,
        ablate_relations=tuple(v.strip().upper() for v in a.ablate_relations.split(",") if v.strip()),
        seed=a.seed, device=a.device, save_checkpoint=a.save_checkpoint, verbose=not a.quiet,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run(config_from_args(args))


if __name__ == "__main__":
    main()
