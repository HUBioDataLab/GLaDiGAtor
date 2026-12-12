"""Run configuration.

Every experimental switch lives here, so a run is fully
described by a single serialisable object that is written next to its results.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class RunConfig:
    # ------------------------------------------------------------------ data
    graph: str = ""                       # path to a PyG .pt graph file
    uniref: str = ""                      # path to GeneFeatures_Uniref50.csv
    name: str = ""                        # label used for output files
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)

    split_mode: str = "gene"
    # gene      : UniRef50-cluster-disjoint on genes (test genes never seen in training)
    # gene_warm : per-gene edge split; every gene keeps at least one association in
    #             the training graph and the rest are held out
    # disease : disjoint on diseases (test diseases never seen in training)
    # both    : doubly cold start, test edges have an unseen gene AND an unseen disease
    # random  : edge-level random split (transductive; for the optimism comparison)

    # --------------------------------------------------------- message passing
    leaky_split: bool = False
    # Diagnostic only: the message-passing edge set is drawn by an independent
    # random permutation over all edges and therefore contains most of the
    # supervision edges. Never use it for reported results.

    exclude_target_edges: bool = True
    # Remove the current batch's own positive edges from the message-passing
    # graph during training.

    # ------------------------------------------------------- negative sampling
    neg_ratio: float = 1.0                # training/validation/test negatives per positive
    negative_mode: str = "permuted"
    # permuted : permute the disease endpoints of the split's own positives, so
    #            positives and negatives have identical gene and disease degree
    #            marginals. This is the only mode that removes the degree
    #            shortcut (see data._permuted_negatives); it is the default.
    # degree   : draw the disease endpoint proportional to its global GD degree.
    #            Looks degree-aware but the global degree counts held-out edges,
    #            which leaks the split back into the sampler.
    # uniform  : draw endpoints uniformly.
    negatives_within_split: bool = True   # a split's negatives use that split's genes only

    dd_mode: str = "recomputed"
    # as_given  : use the DisGeNET disease-disease edges shipped with the graph.
    #             They are Jaccard overlaps of the two diseases' gene sets, so they
    #             encode held-out associations: on Graph 4 under an unseen-disease
    #             split, Adamic-Adar scores 0.866 with them and 0.500 without.
    # recomputed: rebuild the same similarity from the training associations only
    #             (default). Keeps the relation, removes the leak.
    # none      : drop the relation entirely.
    dd_jaccard_min: float = 0.1
    # ontology  : replace the relation by the merged ontology disease-disease edges
    #             (MONDO / HPO / HPO annotations / MeSH simGIC, built without any
    #             gene-disease data by ontology/build_onto_dd_v2.py). External
    #             knowledge, so it is kept for cold diseases in cold-start simulation.
    onto_dd_path: str = ""
    baseline: str = ""          # arch="sota": skipgnn | hogcn | resmgcn
    baseline_input: str = "onehot"
    baseline_decoder: str = "relu"  # relu | published (linear-linear, additive)  # onehot (as published) | lm (ProtT5/BioBERT + GG/DD graph)
    v3_layer: str = "gcn"      # structural message function: gcn | gat | gin | sa3 | srma
    v3_heads: int = 4
    v3_experts: str = "mean,gat,pna"   # v3_layer="moo": operator bank per relation
    v3_router: str = "shared"          # shared | typed (separate router for genes and diseases)
    v3_mask_empty: bool = True         # route only over relations in which the node has edges
    onto_dd_min_sim: float = 0.0
    onto_dd_permute: bool = False         # control: relabel disease nodes at random (same topology, wrong diseases)
    onto_dd_max_sim: float = 1.0          # <1 drops identical-profile pairs (ablation)
    onto_dd_exclude_name: bool = False   # drop edges whose endpoint was name-matched
    eval_neg_ratios: Tuple[int, ...] = (1, 10, 50, 100)

    # ----------------------------------------------------------------- model
    arch: str = "v2"
    # v2 : multi-relation GCN with per-relation normalisation and one global
    #      convex mixing coefficient per relation per layer (simple reference encoder).
    # v3 : type-specific input projections, per-node relation gating, residual
    #      depth with a jumping-knowledge readout, and a graph-free semantic
    #      view fused by observed structural support. See model_v3.py.
    v3_hidden: int = 256          # width of the shared latent space after the typed projections
    v3_layers: int = 3            # a cold-start gene needs 2 hops to reach any disease; 2 leaves no slack
    v3_gate: str = "node"         # node | global | uniform  (global reproduces v2's single alpha_r)
    v3_jk: bool = True            # concatenate every layer's output, including the 0-hop projection
    v3_fusion: str = "concat"     # concat | residual | gate | struct | sem | mean
    v3_branch_weight: float = 0.0 # weight of the standalone semantic-score loss (residual fusion)
    save_scores: bool = False       # write per-pair test scores into the result JSON
    save_model_dir: str = ""        # if set, pickle the trained model + test-graph embeddings here
    knn_k: int = 0                  # >0: add semantic-backfill relation (k-NN in LM space, rel 3)
    temporal_years_gd: str = ""     # TSV gene_idx, disease_idx, year_initial (split_mode='temporal')
    temporal_years_gg: str = ""     # TSV gene_a, gene_b, first publication year (PPI filter)
    temporal_train_end: int = 2014
    temporal_val_end: int = 2016
    temporal_undated: str = "drop"  # 'drop' | 'train'
    cold_sim_gene: float = 0.0    # fraction of training genes made to look cold each epoch
    cold_sim_disease: float = 0.0 # fraction of training diseases made to look cold each epoch
    cold_sim_pair: float = 0.0    # fraction of supervised pairs with BOTH endpoints made cold each epoch
    v3_ppi_evidence: bool = False  # explicit protein-interaction disease evidence
    cold_pair_loss_weight: float = 1.0  # loss weight on supervised pairs whose both endpoints are masked
    v3_decoder_hidden: int = 256  # width of the MLP decoder
    v3_decoder_dropout: float = 0.2
    v3_align: str = "cosine"      # cosine | mse
    v3_align_weight: float = 0.1  # 0 disables cross-view distillation
    v3_input_dropout: float = 0.1
    v3_neighbor_attention: bool = True   # query-conditioned retrieval over observed partners
    v3_nbr_neighbors: int = 16           # padded neighbour cap per node
    v3_nbr_dim: int = 32                 # attention key/query width
    v3_nbr_out: int = 32                 # attention value width
    v3_nbr_shuffle: bool = False         # control: give each node another node's partners
    v3_standardise: bool = True   # per-modality feature standardisation

    hidden_dim: int = 112
    out_dim: int = 28
    dropout: float = 0.5
    dropout_final: bool = False
    final_activation: bool = True         # ReLU on the second layer, as Eq. (3) states
    relation_specific_weights: bool = True
    mixing: str = "learned"               # learned | uniform | single
    self_loops: bool = True
    decoder: str = "bilinear"             # bilinear | diagonal | inner | mlp
    symmetric_decoder: bool = True

    # -------------------------------------------------------------- training
    epochs: int = 500
    lr: float = 1e-3
    mixing_lr_scale: float = 10.0         # the three mixing logits need a larger step than 1792x112 weights
    weight_decay: float = 0.0
    batch_size: int = 0                   # 0 = full batch
    fanouts: Tuple[int, ...] = (25, 10)   # per-hop neighbour cap when batching
    pos_weight: float = 1.0               # w1 / w0 of Eq. (7)
    eval_every: int = 1
    patience: int = 0                     # 0 disables early stopping
    model_selection: str = "auroc"        # auroc | accuracy | ap
    checkpoint: str = ""                  # path; training state is saved here
    resume: bool = False                  # continue from the checkpoint if it exists
    max_seconds: float = 0.0              # stop training after this long and save (0 = no limit)

    # ------------------------------------------------------------- ablations
    ablate_features: str = "none"         # none | prott5 | biobert | both
    feature_ablation_mode: str = "zero"   # zero | random
    ablate_relations: Tuple[str, ...] = ()  # any of GG, DD

    # ------------------------------------------------------------ bookkeeping
    seed: int = 0
    device: str = "auto"
    out_dir: str = "results"
    save_checkpoint: bool = False
    save_predictions: bool = True
    verbose: bool = True

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:                                    # pragma: no cover
            return "cpu"

    def tag(self) -> str:
        bits = [self.name or "run", self.split_mode]
        if self.arch == "sota":
            bits += [self.baseline, self.baseline_input, self.baseline_decoder]
        if self.arch != "v2":
            bits.append(self.arch)
            if self.v3_fusion != "concat":
                bits.append(f"fus-{self.v3_fusion}")
            if self.cold_sim_gene or self.cold_sim_disease:
                bits.append(f"cold{self.cold_sim_gene:g}-{self.cold_sim_disease:g}")
            if self.cold_sim_pair:
                bits.append(f"pair{self.cold_sim_pair:g}")
            if self.v3_ppi_evidence:
                bits.append("ppi")
            if self.cold_pair_loss_weight != 1.0:
                bits.append(f"cw{self.cold_pair_loss_weight:g}")
            if self.v3_branch_weight:
                bits.append(f"br{self.v3_branch_weight:g}")
            if self.v3_gate != "node":
                bits.append(f"gate-{self.v3_gate}")
            if self.v3_align_weight == 0:
                bits.append("noalign")
            if not self.v3_jk:
                bits.append("nojk")
            if self.v3_layers != 3:
                bits.append(f"L{self.v3_layers}")
        if self.leaky_split:
            bits.append("LEAKY")
        if self.ablate_features != "none":
            bits.append(f"noLM-{self.ablate_features}")
        if self.ablate_relations:
            bits.append("no" + "".join(self.ablate_relations))
        if self.decoder != "bilinear":
            bits.append(f"dec-{self.decoder}")
        if self.mixing != "learned":
            bits.append(f"mix-{self.mixing}")
        if not self.relation_specific_weights:
            bits.append("sharedW")
        if self.negative_mode != "permuted":
            bits.append(f"neg-{self.negative_mode}")
        if self.dd_mode != "recomputed":
            bits.append(f"dd-{self.dd_mode}")
        if getattr(self, "v3_layer", "gcn") != "gcn":
            bits.append(f"L{self.v3_layer}")
            if self.v3_layer == "moo":
                bits.append(f"E{self.v3_experts.replace(',', '+')}-{self.v3_router}{'' if self.v3_mask_empty else '-nomask'}")
            if self.dd_mode == "ontology" and self.onto_dd_exclude_name:
                bits.append("noname")
            if self.dd_mode == "ontology" and self.onto_dd_permute:
                bits.append("operm")
            if self.dd_mode == "ontology" and self.onto_dd_max_sim < 1:
                bits.append(f"omax{self.onto_dd_max_sim:g}")
            if self.dd_mode == "ontology" and self.onto_dd_min_sim > 0:
                bits.append(f"os{self.onto_dd_min_sim:g}")
        bits.append(f"s{self.seed}")
        return "_".join(bits)

    def to_dict(self) -> dict:
        return asdict(self)
