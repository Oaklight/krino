#!/usr/bin/env python3
"""Multi-task training of decision heads across multiple benchmarks.

Trains type-balanced decision heads on 19+ benchmarks with per-source
weighting, capping, and detailed per-type/per-source evaluation.

Usage:
    # From YAML config:
    python model/scripts/train_multitask.py --config model/configs/multitask_ettin150m.yaml

    # With CLI overrides:
    python model/scripts/train_multitask.py \
        --config model/configs/multitask_ettin150m.yaml \
        --epochs 5 --lr 0.0005 --device cuda:1

    # Eval-only (skip training, just evaluate with loaded heads):
    python model/scripts/train_multitask.py \
        --config model/configs/multitask_ettin150m.yaml \
        --eval-only --load-heads model/experiments/best_heads.pt

    # GPU memory overrides:
    python model/scripts/train_multitask.py \
        --config model/configs/multitask_ettin150m.yaml \
        --no-flash-attention --bf16 --max-length 4096
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from _vendor import yaml  # zerodep YAML; no PyYAML dependency

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.format import TypedQuestion
from data.pool_report import print_pool_report
from data.sampler import SamplerConfig, sampling_type
from data.score_form import convert_training_items
from data.sources import (
    collect_synthetic_sources,
    load_source_items,
    missing_sources,
)
from model.evaluation.breakdown import format_detailed_eval
from model.settings import describe_effective_length, format_settings, resolve_setting
from model.src.gpu_config import GPUConfig, estimate_model_billions, print_gpu_info
from model.training.distributed import (
    gather_eval_stats,
    init_process_group,
    is_main_process,
    shard,
    shutdown,
    world_info,
)
from model.training.observability import (
    DEFAULT_TRACE_NAME,
    add_wandb_arguments,
    RunLogger,
    build_run_meta,
    dataset_fingerprint,
    items_fingerprint,
)
from model.training.readout_guard import schedule_warning
from model.training.supervised import eval_epoch_detailed, train_multitask


def load_config(path: Path) -> dict:
    """Load YAML config file."""
    with open(path) as f:
        return yaml.load(f)


def parse_layer_pair(
    value: str | tuple[int, int] | list[int] | None,
) -> tuple[int, int] | None:
    """Parse a two-layer readout selection from a CLI string or config list.

    Args:
        value: ``"16,32"``, a two-element list/tuple, or None.

    Returns:
        The pair as ``(first, second)``, or None when unset.

    Raises:
        ValueError: If the value does not contain exactly two integers.
    """
    if value is None:
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parts = list(value)
    if len(parts) != 2:
        raise ValueError(f"expected two layer indices, got {value!r}")
    return int(parts[0]), int(parts[1])


def build_sampler_config(cfg: dict, sources_cfg: dict) -> SamplerConfig:
    """Build SamplerConfig from the config dict.

    Merges top-level sampling config with per-source weights and caps.
    """
    sampling = cfg.get("sampling", {})

    type_ratios = sampling.get(
        "type_ratios", {"noul": 1.0, "choice": 1.0, "score": 1.0}
    )
    difficulty_weights = sampling.get("difficulty_weights")
    epoch_size = sampling.get("epoch_size")
    sampling_temperature = sampling.get("sampling_temperature")
    accumulation_steps = cfg.get("accumulation_steps", 8)

    source_weights: dict[str, float] = {}
    for source_name, source_cfg in sources_cfg.items():
        weight = source_cfg.get("weight", 1.0)
        if weight > 0:
            source_weights[source_name] = weight

    # Synthetic replay ratio
    synthetic_ratio = sampling.get("synthetic_ratio")
    synthetic_sources = collect_synthetic_sources(
        sources_cfg, sampling.get("synthetic_sources")
    )

    # No source_caps — capping already done in load_source_items
    return SamplerConfig(
        type_ratios=type_ratios,
        difficulty_weights=difficulty_weights,
        source_weights=source_weights,
        source_caps={},
        epoch_size=epoch_size,
        accumulation_steps=accumulation_steps,
        sampling_temperature=sampling_temperature,
        synthetic_sources=synthetic_sources,
        synthetic_ratio=synthetic_ratio,
    )


def print_data_summary(
    train_items: list[TypedQuestion],
    eval_items: list[TypedQuestion],
    sampling: dict | None = None,
) -> None:
    """Print a summary of loaded data by source and type.

    Args:
        train_items: Training items after any source caps and score-form
            conversion.
        eval_items: Evaluation items.
        sampling: The config's ``sampling`` section. When it carries
            ``epoch_size`` and type weights, the per-type pool is compared
            against the slots the sampler gives that type per epoch.
    """
    train_by_source: Counter[str] = Counter()
    train_by_type: Counter[str] = Counter()
    eval_by_source: Counter[str] = Counter()

    for item in train_items:
        train_by_source[item.source] += 1
        # The type the sampler actually pools on, not the declared one: score
        # form rewrites `type` to "score" and keeps the original in
        # `score_form.source_type`.  Reporting the declared field would print
        # `{'score': 182262}` for a run whose sampler is still balancing the
        # original three types, which reads as a collapsed mix.
        train_by_type[sampling_type(item)] += 1
    for item in eval_items:
        eval_by_source[item.source] += 1

    print("\n  Data summary:", flush=True)
    print(f"  {'Source':<20} {'Train':>8} {'Eval':>8}", flush=True)
    print(f"  {'-' * 20} {'-' * 8} {'-' * 8}", flush=True)
    all_sources = sorted(
        set(list(train_by_source.keys()) + list(eval_by_source.keys()))
    )
    for source in all_sources:
        t = train_by_source.get(source, 0)
        e = eval_by_source.get(source, 0)
        print(f"  {source:<20} {t:>8,} {e:>8,}", flush=True)
    print(f"  {'TOTAL':<20} {len(train_items):>8,} {len(eval_items):>8,}", flush=True)

    print(f"\n  Type distribution (train, as sampled): {dict(train_by_type)}", flush=True)

    n_converted = sum(
        1 for item in train_items
        if isinstance(item.question.get("score_form"), dict)
    )
    if n_converted:
        print(
            f"  {n_converted:,} items are in score form: their declared type is "
            f"'score', but they are pooled by the original type above, so "
            f"type_ratios still apply",
            flush=True,
        )

    if sampling:
        print_pool_report(train_by_type, sampling)


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-task decision head training")
    parser.add_argument("--config", type=Path, required=True, help="YAML config file")
    parser.add_argument("--model", default=None, help="Override backbone model")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", default=None, help="Override device")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=None, help="Checkpoint directory"
    )
    parser.add_argument("--output", type=Path, default=None, help="Output results JSON")
    parser.add_argument(
        "--metrics-jsonl",
        type=Path,
        default=None,
        help="Canonical training trace (default: <checkpoint-dir>/metrics.jsonl "
        "when a checkpoint dir is set)",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=None,
        help="Optional TensorBoard scalar log directory (requires tensorboard)",
    )
    add_wandb_arguments(parser)
    parser.add_argument(
        "--eval-only", action="store_true", help="Skip training, just evaluate"
    )
    parser.add_argument(
        "--load-heads", type=Path, default=None, help="Load heads from checkpoint"
    )
    parser.add_argument("--rank", type=int, default=None, help="Override attention rank")
    parser.add_argument("--mlp-layers", type=int, default=None, help="Override MLP projector layers")
    parser.add_argument("--noul-rank", type=int, default=None, help="Override NoulHead MLP rank")
    parser.add_argument("--max-length", type=int, default=None, help="Override max sequence length")
    parser.add_argument("--mlp-lr", type=float, default=None, help="Separate LR for MLP projector")
    parser.add_argument("--noul-lr", type=float, default=None, help="Separate LR for noul head")
    parser.add_argument("--choice-lr", type=float, default=None, help="Separate LR for choice head")
    parser.add_argument("--score-lr", type=float, default=None, help="Separate LR for score head")
    parser.add_argument("--uncertainty-weighting", action="store_true", default=None, help="Enable uncertainty-based loss weighting (Kendall et al. 2018)")
    parser.add_argument("--sampling-temperature", type=float, default=None, help="Temperature for size-based source weighting (mT5/PaLM style, typical 0.3-0.7)")
    parser.add_argument("--difficulty-weights", type=str, default=None, help="JSON string of per-type difficulty weights, e.g. '{\"noul\": 0.5, \"choice\": 1.0, \"score\": 2.0}'")
    parser.add_argument("--save-every-epoch", action="store_true", default=None, help="Save checkpoint at every eval epoch")
    parser.add_argument("--eval-every", type=int, default=None, help="Override eval frequency")
    parser.add_argument("--shared-attention", action="store_true", default=None, help="Share AttentionHead weights between choice and score heads")
    parser.add_argument("--unified-head", action="store_true", default=None, help="Use single unified attention head for all types (noul via true/false options)")
    parser.add_argument("--readout", choices=["last", "mean_last_n", "weighted", "layer", "fuse_pair"], default=None, help="Which backbone layers feed the heads (default: weighted)")
    parser.add_argument("--choice-mode", choices=["tower", "cross_encoder"], default=None, help="How choice options are scored: 'tower' encodes the state and each option separately and scores with cross-attention; 'cross_encoder' puts the state into every option's prompt and reads out a linear score (the shape the backbone's own reranker uses, ~3x training cost) (default: tower)")
    parser.add_argument("--readout-n", type=int, default=None, help="Layer window for --readout mean_last_n (default: 4)")
    parser.add_argument("--readout-layer", type=int, default=None, help="Single layer index for --readout layer (0 = embedding output)")
    parser.add_argument("--readout-layers", type=str, default=None, help="Two comma-separated layer indices for --readout fuse_pair, e.g. 16,32")
    parser.add_argument("--readout-fusion", choices=["concat", "sum"], default=None, help="How --readout fuse_pair combines the two layers (default: concat)")
    parser.add_argument("--second-model", default=None, help="Second backbone to concatenate with the primary one (e.g. Qwen/Qwen3-0.6B)")
    parser.add_argument("--second-readout", choices=["last", "mean_last_n", "weighted", "layer", "fuse_pair"], default=None, help="Readout for the second backbone (default: last)")
    parser.add_argument("--second-readout-n", type=int, default=None, help="Layer window for the second backbone's mean_last_n readout")
    parser.add_argument("--second-readout-layer", type=int, default=None, help="Single layer index for the second backbone")
    parser.add_argument("--second-readout-layers", type=str, default=None, help="Two comma-separated layer indices for the second backbone")
    parser.add_argument("--second-readout-fusion", choices=["concat", "sum"], default=None, help="How the second backbone's fuse_pair combines layers (default: concat)")
    parser.add_argument("--second-lora-layers", type=int, default=None, help="LoRA scope on the second backbone: -1 = all, N = last N, 0 = off")
    parser.add_argument("--fusion", choices=["concat", "sum"], default=None, help="How the two backbones are fused (default: concat)")
    parser.add_argument("--mlp-dim", type=int, default=None, help="Hidden width of the MLP projector (default: backbone width)")
    parser.add_argument("--lora-layers", type=int, default=None, help="LoRA scope: -1 = all blocks, N = last N blocks, 0 = off (default: off)")
    parser.add_argument("--lora-rank", type=int, default=None, help="LoRA bottleneck rank (default: 16)")
    parser.add_argument("--lora-alpha", type=int, default=None, help="LoRA scaling numerator (default: 32)")
    parser.add_argument("--lora-dropout", type=float, default=None, help="Dropout on the LoRA input (default: 0.0)")
    parser.add_argument("--lora-targets", type=str, default=None, help="Comma-separated linear-layer suffixes to adapt (default: q_proj,v_proj)")
    parser.add_argument("--lora-lr", type=float, default=None, help="Separate LR for LoRA adapters (default: the heads' lr)")
    parser.add_argument("--score-form", choices=["off", "single", "candidates"], default=None, help="Convert training items to score form; evaluation keeps the original types. 'candidates' expands each choice question into one score question per option, so the in-memory list grows by the option count (epoch_size still bounds the steps) (default: off)")
    parser.add_argument("--score-loss", choices=["ce", "rps"], default=None, help="Training loss for score questions: 'ce' treats levels as unordered classes, 'rps' uses the ranked probability score, which respects the level order (default: ce)")
    parser.add_argument("--k-augment-fraction", type=float, default=None, help="Share of choice items to pad with extra distractor options each epoch (0 disables, default: 0). Option count is drawn log-uniformly in [--k-augment-min-k, --k-augment-max-k].")
    parser.add_argument("--k-augment-min-k", type=int, default=None, help="Smallest padded option count (default: 8)")
    parser.add_argument("--k-augment-max-k", type=int, default=None, help="Largest padded option count (default: 80, the widest evaluation item)")
    parser.add_argument("--k-augment-control", action="store_true", default=None, help="Baseline arm for a K-augmentation A/B: select the same items and drop teacher_probs on them, but do not pad. Pair with the same --k-augment-fraction and seed.")
    parser.add_argument("--synthetic-ratio", type=float, default=None, help="Target proportion of synthetic data (0.0 to 1.0)")
    parser.add_argument("--option-marker", action="store_true", default=None, help="Score choice/score options at a marker token after each option in the context sequence (Laya-style readout) instead of pooling each option separately")
    parser.add_argument("--option-chunk-size", type=int, default=None, help="Options per marker-readout chunk (default: 32); controls how many suffix forwards a question costs")
    parser.add_argument("--option-max-tokens", type=int, default=None, help="Token cap per option in the marker readout (default: 64)")

    # GPU memory optimization flags
    flash_group = parser.add_mutually_exclusive_group()
    flash_group.add_argument(
        "--flash-attention", action="store_true", default=None,
        help="Enable Flash Attention 2 (override auto-detection)",
    )
    flash_group.add_argument(
        "--no-flash-attention", action="store_true", default=None,
        help="Disable Flash Attention 2",
    )

    bf16_group = parser.add_mutually_exclusive_group()
    bf16_group.add_argument(
        "--bf16", action="store_true", default=None,
        help="Enable bf16 autocast for backbone (override auto-detection)",
    )
    bf16_group.add_argument(
        "--no-bf16", action="store_true", default=None,
        help="Disable bf16 autocast for backbone",
    )

    gc_group = parser.add_mutually_exclusive_group()
    gc_group.add_argument(
        "--gradient-checkpointing", action="store_true", default=None,
        help="Enable gradient checkpointing on backbone (override auto-detection)",
    )
    gc_group.add_argument(
        "--no-gradient-checkpointing", action="store_true", default=None,
        help="Disable gradient checkpointing",
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    # Resolve values with CLI overrides
    model_name = args.model or cfg.get("model", "Qwen/Qwen3-0.6B")
    use_encoder = cfg.get("encoder", False)
    qwen35_base = cfg.get("qwen35_base", False)
    rank, rank_src = resolve_setting(args.rank, cfg, "rank", 64)
    epochs, epochs_src = resolve_setting(args.epochs, cfg, "epochs", 20)
    lr, lr_src = resolve_setting(args.lr, cfg, "lr", 1e-3)
    seed, seed_src = resolve_setting(args.seed, cfg, "seed", 42)
    device = args.device or cfg.get("device")

    # Distributed launch: torchrun sets RANK/WORLD_SIZE/LOCAL_RANK.  Each rank
    # is pinned to its own GPU and the group must be initialised before any
    # CUDA work so the NCCL communicator binds to the right device.
    world_rank, world_size, local_rank = world_info()
    if world_size > 1:
        world_rank, world_size = init_process_group(local_rank)
        if torch.cuda.is_available():
            device = f"cuda:{local_rank}"
        if world_rank == 0:
            print(
                f"Distributed: {world_size} ranks, backend="
                f"{'nccl' if torch.cuda.is_available() else 'gloo'}",
                flush=True,
            )
        else:
            # Ranks write to one merged log, so only rank 0 keeps stdout. Errors
            # still reach stderr, which is where a crashed rank shows up.
            sys.stdout = open(os.devnull, "w")
    accumulation_steps, accumulation_steps_src = resolve_setting(
        None, cfg, "accumulation_steps", 8
    )
    batch_backbone = cfg.get("batch_backbone", 16)
    save_every_epoch = args.save_every_epoch if args.save_every_epoch is not None else cfg.get("save_every_epoch", False)
    eval_every = args.eval_every if args.eval_every is not None else cfg.get("eval_every", 2)
    rival_aware = cfg.get("rival_aware", False)
    mlp_layers, mlp_layers_src = resolve_setting(args.mlp_layers, cfg, "mlp_layers", 0)
    mlp_dim = args.mlp_dim if args.mlp_dim is not None else cfg.get("mlp_dim", None)
    noul_rank = args.noul_rank if args.noul_rank is not None else cfg.get("noul_rank", None)
    max_length, max_length_src = resolve_setting(args.max_length, cfg, "max_length", None)
    mlp_lr, mlp_lr_src = resolve_setting(args.mlp_lr, cfg, "mlp_lr", None)
    noul_lr, noul_lr_src = resolve_setting(args.noul_lr, cfg, "noul_lr", None)
    choice_lr, choice_lr_src = resolve_setting(args.choice_lr, cfg, "choice_lr", None)
    score_lr, score_lr_src = resolve_setting(args.score_lr, cfg, "score_lr", None)
    uncertainty_weighting = args.uncertainty_weighting if args.uncertainty_weighting is not None else cfg.get("uncertainty_weighting", False)
    shared_attention = args.shared_attention if args.shared_attention is not None else cfg.get("shared_attention", False)
    unified_head_flag = args.unified_head if args.unified_head is not None else cfg.get("unified_head", False)
    readout = args.readout if args.readout is not None else cfg.get("readout", "weighted")
    warning = schedule_warning(readout, epochs, model_name)
    if warning:
        print(warning, flush=True)
    choice_mode = (
        args.choice_mode if args.choice_mode is not None else cfg.get("choice_mode", "tower")
    )
    if choice_mode == "cross_encoder" and (unified_head_flag or shared_attention):
        # Both of those settings describe the attention head this mode
        # replaces, and both configs set shared_attention, so this is a note
        # rather than an error: the cross-encoder branch in DecisionModel wins.
        print(
            "  Note: --choice-mode cross_encoder replaces the attention head, "
            "so unified_head/shared_attention are ignored for choice.",
            flush=True,
        )
    readout_n = args.readout_n if args.readout_n is not None else cfg.get("readout_n", 4)
    readout_layer = (
        args.readout_layer
        if args.readout_layer is not None
        else cfg.get("readout_layer")
    )
    readout_pair = parse_layer_pair(
        args.readout_layers
        if args.readout_layers is not None
        else cfg.get("readout_layers")
    )
    readout_fusion = (
        args.readout_fusion
        if args.readout_fusion is not None
        else cfg.get("readout_fusion", "concat")
    )
    second_model_name = (
        args.second_model
        if args.second_model is not None
        else cfg.get("second_model")
    )
    second_readout = (
        args.second_readout
        if args.second_readout is not None
        else cfg.get("second_readout", "last")
    )
    second_readout_n = (
        args.second_readout_n
        if args.second_readout_n is not None
        else cfg.get("second_readout_n", 4)
    )
    second_readout_layer = (
        args.second_readout_layer
        if args.second_readout_layer is not None
        else cfg.get("second_readout_layer")
    )
    second_readout_pair = parse_layer_pair(
        args.second_readout_layers
        if args.second_readout_layers is not None
        else cfg.get("second_readout_layers")
    )
    second_readout_fusion = (
        args.second_readout_fusion
        if args.second_readout_fusion is not None
        else cfg.get("second_readout_fusion", "concat")
    )
    second_lora_layers, second_lora_layers_src = resolve_setting(
        args.second_lora_layers, cfg, "second_lora_layers", None
    )
    if second_lora_layers == 0:
        second_lora_layers = None
    fusion = args.fusion if args.fusion is not None else cfg.get("fusion", "concat")
    lora_layers, lora_layers_src = resolve_setting(
        args.lora_layers, cfg, "lora_layers", None
    )
    if lora_layers == 0:
        lora_layers = None
    lora_rank = args.lora_rank if args.lora_rank is not None else cfg.get("lora_rank", 16)
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else cfg.get("lora_alpha", 32)
    lora_dropout = (
        args.lora_dropout if args.lora_dropout is not None else cfg.get("lora_dropout", 0.0)
    )
    lora_targets_cfg = (
        args.lora_targets if args.lora_targets is not None else cfg.get("lora_targets", "q_proj,v_proj")
    )
    lora_targets = tuple(
        part.strip()
        for part in (
            lora_targets_cfg.split(",") if isinstance(lora_targets_cfg, str) else lora_targets_cfg
        )
        if part.strip()
    )
    lora_lr, lora_lr_src = resolve_setting(args.lora_lr, cfg, "lora_lr", None)
    score_form, score_form_src = resolve_setting(
        args.score_form, cfg, "score_form", "off"
    )
    score_loss, score_loss_src = resolve_setting(
        args.score_loss, cfg, "score_loss", "ce"
    )
    k_augment_fraction, k_augment_src = resolve_setting(
        args.k_augment_fraction, cfg, "k_augment_fraction", 0.0
    )
    k_augment_min_k, k_augment_min_src = resolve_setting(
        args.k_augment_min_k, cfg, "k_augment_min_k", 8
    )
    k_augment_max_k, k_augment_max_src = resolve_setting(
        args.k_augment_max_k, cfg, "k_augment_max_k", 80
    )
    k_augment_control, k_augment_control_src = resolve_setting(
        args.k_augment_control, cfg, "k_augment_control", False
    )
    if k_augment_fraction and k_augment_fraction > 0 and score_form != "off":
        # convert_training_items rewrites every choice item to score before the
        # sampler runs, so the augmentation would silently do nothing.
        print(
            "Error: --k-augment-fraction cannot be combined with "
            f"--score-form {score_form}: score-form conversion removes the choice "
            "items the augmentation pads.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    k_augment_cfg = None
    if k_augment_fraction and k_augment_fraction > 0:
        from data.k_augment import KAugmentConfig

        k_augment_cfg = KAugmentConfig(
            fraction=float(k_augment_fraction),
            min_k=int(k_augment_min_k),
            max_k=int(k_augment_max_k),
            seed=int(seed),
            control=bool(k_augment_control),
        )
    option_marker = (
        args.option_marker
        if args.option_marker is not None
        else cfg.get("option_marker", False)
    )
    option_chunk_size = (
        args.option_chunk_size
        if args.option_chunk_size is not None
        else cfg.get("option_chunk_size", 32)
    )
    option_max_tokens = (
        args.option_max_tokens
        if args.option_max_tokens is not None
        else cfg.get("option_max_tokens", 64)
    )

    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None and cfg.get("checkpoint_dir"):
        checkpoint_dir = Path(cfg["checkpoint_dir"])

    output = args.output
    if output is None and cfg.get("output"):
        output = Path(cfg["output"])

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("=== Multi-task training ===", flush=True)
    if qwen35_base:
        arch_label = "qwen35-base (GDN hybrid)"
    elif use_encoder:
        arch_label = "encoder"
    else:
        arch_label = "causal"
    print(f"Backbone: {model_name} ({arch_label})", flush=True)
    print(f"Config: {args.config}", flush=True)

    # Auto-detect GPU config, then apply CLI overrides.  A second backbone
    # adds its parameters to the size estimate so the default sequence
    # length is chosen for the combined model, not just the primary one.
    model_billions = estimate_model_billions(model_name)
    if second_model_name:
        model_billions += estimate_model_billions(second_model_name)
    gpu_config = GPUConfig.auto_detect(model_billions)

    # Resolve CLI boolean flags (mutually exclusive groups)
    flash_override: bool | None = None
    if args.flash_attention:
        flash_override = True
    elif args.no_flash_attention:
        flash_override = False

    bf16_override: bool | None = None
    if args.bf16:
        bf16_override = True
    elif args.no_bf16:
        bf16_override = False

    gc_override: bool | None = None
    if args.gradient_checkpointing:
        gc_override = True
    elif args.no_gradient_checkpointing:
        gc_override = False

    gpu_config = gpu_config.apply_overrides(
        flash_attention=flash_override,
        bf16=bf16_override,
        gradient_checkpointing=gc_override,
        max_length=max_length,
    )

    print(f"\nGPU optimization config (model ~{model_billions:.1f}B params):", flush=True)
    print_gpu_info(gpu_config)

    # Load data from all sources
    sources_cfg = cfg.get("sources", {})
    if not sources_cfg:
        print("Error: no sources defined in config", file=sys.stderr, flush=True)
        return 1

    rng = random.Random(seed)
    all_train: list[TypedQuestion] = []
    all_eval: list[TypedQuestion] = []
    loaded: dict[str, tuple[int, int]] = {}

    for source_name, source_cfg in sources_cfg.items():
        if source_cfg is None:
            source_cfg = {}
        train_items, eval_items = load_source_items(source_name, source_cfg, rng)
        all_train.extend(train_items)
        all_eval.extend(eval_items)
        n_train = len(train_items)
        n_eval = len(eval_items)
        loaded[source_name] = (n_train, n_eval)
        if n_train > 0 or n_eval > 0:
            print(f"  {source_name}: {n_train} train, {n_eval} eval", flush=True)

    empty = missing_sources(loaded, sources_cfg)
    if empty:
        print(
            f"\nError: {len(empty)} configured source(s) produced no items: "
            f"{', '.join(empty)}",
            file=sys.stderr,
            flush=True,
        )
        print(
            "The run would train on a different mixture than the config "
            "describes, and its numbers would not be comparable with the rest "
            "of the project. Prepare the data or set `allow_missing: true` on "
            "the source if the gap is intended.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(
        f"\n  {len(all_train):,} train / {len(all_eval):,} eval items "
        f"from {len(sources_cfg)} configured sources",
        flush=True,
    )

    if score_form != "off":
        # Training only: evaluation keeps the original types so accuracy stays
        # comparable with a run that trains on them directly.
        before = len(all_train)
        all_train = convert_training_items(all_train, score_form)
        # max_train bounds source questions, not converted rows: `candidates`
        # turns each choice question into one per option, so the in-memory list
        # grows by the option count.  epoch_size still bounds the steps; this
        # line is where the allocation becomes visible.
        print(
            f"  Score form: {score_form} — {before:,} train items became "
            f"{len(all_train):,} score questions "
            f"({len(all_train) / max(before, 1):.1f}x; eval unchanged)",
            flush=True,
        )

    print_data_summary(all_train, all_eval, cfg.get("sampling") or {})

    # Load backbone and build model
    print(f"\nLoading backbone: {model_name}", flush=True)
    flash_att = gpu_config.flash_attention
    if qwen35_base:
        backbone, tokenizer = load_qwen35_base(
            model_name, device=device, freeze=True, flash_attention=flash_att,
        )
    elif use_encoder:
        backbone, tokenizer = load_encoder(
            model_name, device=device, freeze=True, flash_attention=flash_att,
        )
    else:
        backbone, tokenizer = load_causal_lm(
            model_name, device=device, freeze=True, flash_attention=flash_att,
        )

    second_backbone = None
    if second_model_name:
        print(f"\nLoading second backbone: {second_model_name}", flush=True)
        second_backbone, second_tokenizer = load_causal_lm(
            second_model_name, device=device, freeze=True,
            flash_attention=flash_att,
        )
        # Both backbones consume the same token ids; a vocabulary mismatch
        # would silently score different inputs against each representation.
        if tokenizer.get_vocab() != second_tokenizer.get_vocab():
            raise ValueError(
                "primary and second backbone must share a tokenizer; "
                f"{model_name} and {second_model_name} differ"
            )
        print(
            f"  Second backbone loaded: {second_model_name} "
            f"(hidden={second_backbone.config.hidden_size})",
            flush=True,
        )

    model = DecisionModel(
        backbone=backbone,
        tokenizer=tokenizer,
        rank=rank,
        rival_aware=rival_aware,
        mlp_layers=mlp_layers,
        mlp_dim=mlp_dim,
        noul_rank=noul_rank,
        max_length=max_length,
        shared_attention=shared_attention,
        unified_head=unified_head_flag,
        readout=readout,
        readout_n=readout_n,
        readout_layer=readout_layer,
        readout_pair=readout_pair,
        readout_fusion=readout_fusion,
        lora_layers=lora_layers,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_targets=lora_targets,
        second_backbone=second_backbone,
        second_readout=second_readout,
        second_readout_n=second_readout_n,
        second_readout_layer=second_readout_layer,
        second_readout_pair=second_readout_pair,
        second_readout_fusion=second_readout_fusion,
        second_lora_layers=second_lora_layers,
        fusion=fusion,
        option_marker=option_marker,
        option_chunk_size=option_chunk_size,
        option_max_tokens=option_max_tokens,
        choice_mode=choice_mode,
    )

    print(f"Trainable: {model.trainable_parameters():,} params", flush=True)
    print(f"Frozen:    {model.frozen_parameters():,} params", flush=True)

    # Printed after the model exists so max_length is the value training will
    # actually use: DecisionModel clamps the request to the GPU's safe length
    # and the backbone's native maximum.  Recording the *requested* length
    # here would have missed exactly the case that OOMed (research/05).
    max_length_source = describe_effective_length(
        max_length, model.max_length, max_length_src
    )
    print(
        format_settings(
            [
                ("lr", lr, lr_src),
                ("noul_lr", noul_lr, noul_lr_src),
                ("choice_lr", choice_lr, choice_lr_src),
                ("score_lr", score_lr, score_lr_src),
                ("mlp_lr", mlp_lr, mlp_lr_src),
                ("mlp_layers", mlp_layers, mlp_layers_src),
                ("lora_layers", lora_layers, lora_layers_src),
                ("lora_lr", lora_lr, lora_lr_src),
                ("score_form", score_form, score_form_src),
                ("score_loss", score_loss, score_loss_src),
                ("choice_mode", choice_mode, "cli/config"),
                ("k_augment_fraction", k_augment_fraction, k_augment_src),
                (
                    "k_augment_k_range",
                    f"{k_augment_min_k}..{k_augment_max_k}",
                    f"{k_augment_min_src}/{k_augment_max_src}",
                ),
                ("k_augment_control", bool(k_augment_control), k_augment_control_src),
                ("option_marker", option_marker, "config"),
                ("option_chunk_size", option_chunk_size, "config"),
                ("option_max_tokens", option_max_tokens, "config"),
                ("max_length", model.max_length, max_length_source),
                ("epochs", epochs, epochs_src),
                ("rank", rank, rank_src),
                ("batch_backbone", batch_backbone, "config"),
                ("accumulation_steps", accumulation_steps, accumulation_steps_src),
                ("seed", seed, seed_src),
            ]
        ),
        flush=True,
    )
    readout_detail = {
        "layer": f"[layer={readout_layer}]",
        "fuse_pair": f"[layers={readout_pair},{readout_fusion}]",
        "mean_last_n": f"[n={readout_n}]",
    }.get(readout, "")
    print(
        f"  Architecture: readout={readout}{readout_detail}  "
        f"mlp_dim={mlp_dim}  "
        f"second_model={second_model_name or '-'}  "
        f"second_readout={second_readout if second_model_name else '-'}  "
        f"fusion={fusion if second_model_name else '-'}",
        flush=True,
    )

    # Load heads if specified
    if args.load_heads:
        print(f"Loading heads from {args.load_heads}", flush=True)
        model.load_heads(args.load_heads)

    # Eval-only mode
    if args.eval_only:
        print("\n=== Eval-only mode ===", flush=True)
        eval_stats = gather_eval_stats(
            eval_epoch_detailed(
                model, shard(all_eval, world_rank, world_size)
            ),
            world_size=world_size,
        )
        _print_detailed_eval(eval_stats)

        if output:
            output = Path(output)
            if is_main_process():
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(eval_stats, indent=2, default=str))
                print(f"\nResults saved to {output}", flush=True)
        shutdown()
        return 0

    # Apply CLI sampling_temperature override
    if args.sampling_temperature is not None:
        sampling_section = cfg.setdefault("sampling", {})
        sampling_section["sampling_temperature"] = args.sampling_temperature
    # Apply CLI difficulty_weights override to sampling config
    if args.difficulty_weights is not None:
        sampling_section = cfg.setdefault("sampling", {})
        sampling_section["difficulty_weights"] = json.loads(args.difficulty_weights)

    # Build sampler config
    # Build sampler config (apply CLI override for synthetic_ratio)
    synthetic_ratio = args.synthetic_ratio
    if synthetic_ratio is not None:
        cfg.setdefault("sampling", {})["synthetic_ratio"] = synthetic_ratio
    sampler_cfg = build_sampler_config(cfg, sources_cfg)

    if checkpoint_dir:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Observability trace: one JSONL line per optimizer step and per epoch,
    # plus a metadata header pinning config, data, code and hyper-parameters.
    metrics_path = args.metrics_jsonl
    if metrics_path is None and checkpoint_dir:
        metrics_path = Path(checkpoint_dir) / DEFAULT_TRACE_NAME
    logger = None
    if metrics_path is not None and world_rank == 0:
        train_fp = items_fingerprint(all_train)
        eval_fp = items_fingerprint(all_eval)
        source_files = {}
        for source_name, source_cfg in sources_cfg.items():
            if isinstance(source_cfg, dict) and source_cfg.get("path"):
                raw_path = Path(source_cfg["path"])
                candidate = raw_path if raw_path.is_absolute() else ROOT / raw_path
                source_files[source_name] = candidate
        file_fp = dataset_fingerprint(source_files) if source_files else None
        # Rows consumed per optimizer step: train_epoch finishes a step when
        # the accumulated position count reaches accumulation_steps; the
        # batched path adds whole batch_backbone windows.
        if batch_backbone > 0:
            rows_per_step = (
                (accumulation_steps + batch_backbone - 1) // batch_backbone
            ) * batch_backbone
        else:
            rows_per_step = accumulation_steps
        effective_rows = rows_per_step * world_size
        dataset_digest = hashlib.sha256(
            "|".join([
                train_fp["digest"],
                eval_fp["digest"],
                str((file_fp or {}).get("digest")),
            ]).encode()
        ).hexdigest()
        model_gpu = getattr(model, "gpu_config", gpu_config)
        meta = build_run_meta(
            name=Path(checkpoint_dir).name if checkpoint_dir else None,
            trainer="model/scripts/train_multitask.py",
            config=cfg,
            config_path=args.config,
            dataset={
                "digest": dataset_digest,
                "train": train_fp,
                "eval": eval_fp,
                "files": file_fp,
            },
            seed=int(seed),
            torch_seed=int(seed),
            precision={
                "backbone": "bf16" if getattr(model_gpu, "bf16_compute", False) else "fp32",
                "heads": "fp32",
            },
            optimizer={
                "name": "AdamW",
                "lr": lr,
                "weight_decay": 1e-4,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "param_groups": {
                    "lr": lr,
                    "noul_lr": noul_lr,
                    "choice_lr": choice_lr,
                    "score_lr": score_lr,
                    "mlp_lr": mlp_lr,
                    "lora_lr": lora_lr,
                    "uncertainty_weighting": bool(uncertainty_weighting),
                },
            },
            scheduler={
                "name": "linear_warmup+cosine",
                "warmup_epochs": max(1, int(epochs) // 10),
                "total_epochs": int(epochs),
                "steps_per_epoch_schedule": True,
            },
            max_grad_norm=1.0,
            batch={
                "per_rank_rows": rows_per_step,
                "accumulation_steps": accumulation_steps,
                "batch_backbone": batch_backbone,
                "world_size": world_size,
                "effective_batch_rows": effective_rows,
                "epoch_size": sampler_cfg.epoch_size,
            },
            world_size=world_size,
            rank=world_rank,
            extra={
                "max_length": getattr(model, "max_length", max_length),
                "readout": readout,
                "choice_mode": choice_mode,
                "lora_layers": lora_layers,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "score_loss": score_loss,
                "k_augment": {
                    "fraction": k_augment_fraction,
                    "min_k": k_augment_min_k,
                    "max_k": k_augment_max_k,
                    "control": bool(k_augment_control),
                },
                "observability_notes": [
                    "effective_batch_rows follows train_epoch's position-count "
                    "step rule; when batch_backbone exceeds accumulation_steps "
                    "one window still forms one optimizer step",
                ],
            },
        )
        resume = bool(args.load_heads) or (
            Path(metrics_path).exists() and Path(metrics_path).stat().st_size > 0
        )
        logger = RunLogger(
            metrics_path,
            meta=meta,
            resume=resume,
            loaded_checkpoint=args.load_heads,
            optimizer_state="fresh" if args.load_heads is not None else "unknown",
            tensorboard_dir=args.tensorboard_dir,
            wandb_mode=args.wandb_mode,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_dir=args.wandb_dir,
            wandb_tags=args.wandb_tags,
            wandb_base_url=args.wandb_base_url,
        )

    # Train
    results = train_multitask(
        model=model,
        train_items=all_train,
        eval_items=all_eval,
        sampler_config=sampler_cfg,
        epochs=epochs,
        lr=lr,
        checkpoint_dir=checkpoint_dir,
        eval_every=eval_every,
        accumulation_steps=accumulation_steps,
        seed=seed,
        batch_backbone=batch_backbone,
        rank=world_rank,
        world_size=world_size,
        save_every_epoch=save_every_epoch,
        mlp_lr=mlp_lr,
        noul_lr=noul_lr,
        choice_lr=choice_lr,
        score_lr=score_lr,
        lora_lr=lora_lr,
        uncertainty_weighting=uncertainty_weighting,
        score_loss=score_loss,
        k_augment=k_augment_cfg,
        # A `candidates` run converts every choice item into score questions, so
        # the choice head is never trained; the epoch eval has to read choice
        # accuracy out of the score head or it reports chance.
        choice_from_score=score_form == "candidates",
        logger=logger,
    )
    if logger is not None:
        logger.log_end(
            "completed",
            epochs=int(epochs),
            best_eval_loss=results.get("best_eval_loss"),
        )
        logger.close()

    # Print final eval summary
    last_eval = None
    for entry in reversed(results["history"]):
        if "eval" in entry:
            last_eval = entry["eval"]
            break

    if last_eval:
        print("\n=== Final eval ===", flush=True)
        _print_detailed_eval(last_eval)

    # Save results
    if output:
        output = Path(output)
        if is_main_process():
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(results, indent=2, default=str))
            print(f"\nResults saved to {output}", flush=True)

    shutdown()
    return 0


def _print_detailed_eval(eval_stats: dict) -> None:
    """Print formatted detailed eval results.

    The rendering lives in :mod:`model.evaluation.breakdown` so it can be tested
    without torch; this is the CLI's thin wrapper.
    """
    print(format_detailed_eval(eval_stats), end="")


if __name__ == "__main__":
    raise SystemExit(main())
