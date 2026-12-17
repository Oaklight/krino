"""Train a zero-gated residual head on top of the base reranker.

`logits = log(p_base) + alpha_type * head_logits`, with every `alpha_type`
initialised to 0, so step 0 reproduces the base distribution exactly.  The
loss is a KL anchor to `p_base` plus a small CE term; if CE dominates, the
residual relearns the task and loses the base.

An ``answerable=false`` row keeps its source label for provenance and must not
drive the option CE or the KL anchor.  The mask is on the loss: the row stays
in the batch and the option head still runs, so its gradient from that row is
exactly zero.  Training is per row (one backward and one step per item), so
the task gradients are identical whether such a row is masked or dropped.
Only two things differ: a dropped row does not run the abstain-head update,
and a masked row must leave the task-loss display denominator.  The two arms
are therefore comparable on task metrics and not comparable on abstain
metrics.  Do not implement abstention by dropping rows if the arm trains an
answerable head.  ``--exclude-ids`` is leakage control, not this mask.

``KRINO_DISABLE_ANSWERABLE_MASK`` turns the mask off for the mutation test in
``tests/conftest.py``; it is not a production option.

Base probabilities come from `precompute_base_probs.py` so training never runs
the 4B scorer.

Usage:
    python model/scripts/train_residual.py \
        --items data/benchmarks/residual_train_5000.jsonl \
        --base-probs data/benchmarks/base_probs_5000.jsonl \
        --output model/experiments/residual_b1 \
        --epochs 4 --patience 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data.pipeline import load_jsonl
from model.src.backbone import load_causal_lm
from model.src.decision_model import DecisionModel
from model.src.feature_flags import feature_disabled
from model.src.gpu_config import GPUConfig
from model.src.marker import checkpoint_config, resolve_training_marker
from model.training.epoch_metrics import summarize_legacy_train
from model.training.group_split import cluster_for, load_cluster_manifest
from model.training.observability import (
    RunLogger,
    build_run_meta,
    file_fingerprint,
    items_fingerprint,
    normalize_epoch_event,
)

TYPES = ("noul", "choice", "score")
ANSWERABLE_MASK_SWITCH = "KRINO_DISABLE_ANSWERABLE_MASK"


def parse_lora_targets(value: str) -> tuple[str, ...]:
    """Parse a comma-separated LoRA target list from the CLI."""
    targets = tuple(part.strip() for part in value.split(",") if part.strip())
    if not targets:
        raise argparse.ArgumentTypeError("expected at least one target name")
    return targets


def _options(question: dict) -> list[str]:
    q_type = question["type"]
    if q_type == "noul":
        return ["no", "yes"]
    criteria = question["criteria"]
    if q_type == "choice":
        return [value or key for key, value in criteria.items()]
    return [str(level) for level in criteria]


def _label_index(item) -> int:
    q = item.question
    if q["type"] == "noul":
        # String labels from JSON are truthy, so "false" would become 1.
        if isinstance(item.label, str):
            return 1 if item.label.strip().lower() == "true" else 0
        return 1 if bool(item.label) else 0
    if q["type"] == "choice":
        keys = list(q["criteria"])
        return keys.index(item.label) if item.label in keys else -1
    return int(round(float(item.label)))


def _hard_label_valid(item) -> bool:
    """Whether ``item.label`` is well formed for its question type."""
    q = item.question
    label = item.label
    if q["type"] == "noul":
        if isinstance(label, bool):
            return True
        return isinstance(label, str) and label.strip().lower() in {"true", "false"}
    if q["type"] == "choice":
        criteria = q.get("criteria") or {}
        return isinstance(label, str) and label in criteria
    if q["type"] == "score":
        if isinstance(label, bool):
            return False
        try:
            value = float(label)
        except (TypeError, ValueError):
            return False
        levels = len(q.get("criteria") or [])
        return 0.0 <= value <= levels - 1
    return False


def hard_label_eligible(item) -> bool:
    """Whether the gold label may drive a hard-label loss.

    The canonical hard-label rule: abstention rows and teacher-tier rows are
    excluded, and the label must validate as encoded.  An invalid label still
    has an id and a state, so it stays in the batch for any soft target and for
    the answerable head; it just contributes no hard CE.
    """
    if getattr(item, "answerable", None) is False:
        # The kill switch exists for the mutation test; production never sets it.
        if not feature_disabled(ANSWERABLE_MASK_SWITCH):
            return False
    if getattr(item, "provenance", None) == "teacher":
        return False
    return _hard_label_valid(item)


def _stratum(item) -> tuple[str, int]:
    n = len(_options(item.question))
    return (item.question["type"], min(n, 8))


def answerable_target(item) -> bool | None:
    """Label for the answerable head; ``None`` means no target.

    An explicit ``answerable`` field wins.  Otherwise an item with a valid gold
    label is answerable by construction.  Teacher-tier rows and rows whose
    label fails validation get no target: a malformed label means the row
    cannot be scored, not that the answer is absent, so it must not teach the
    head to abstain.
    """
    value = getattr(item, "answerable", None)
    if value is not None:
        return bool(value)
    if getattr(item, "provenance", None) == "teacher":
        return None
    if not _hard_label_valid(item):
        return None
    return True


def split_items(
    items: list,
    val_fraction: float,
    seed: int,
    clusters: dict[str, str] | None = None,
) -> tuple[list, list]:
    """Stratified split by (type, K bucket) over whole groups.

    An item's group is the union of its near-duplicate cluster, its exact
    normalized state and its own ``group`` key, so cluster mates never land on
    both sides.  ``clusters`` maps item id to cluster key; ids absent from it
    fall back to the other two relations.
    """
    from model.training.group_split import split_items_by_group

    clusters = clusters or {}
    train, val, _ = split_items_by_group(
        list(items),
        val_fraction,
        seed,
        id_of=lambda item: item.id,
        state_of=lambda item: item.state,
        group_of=lambda item: getattr(item, "group", None),
        cluster_of=lambda item: cluster_for(clusters, item.id, item.state),
        stratum_of=_stratum,
    )
    return train, val


def _question_digest(item) -> str:
    """Stable digest of the question dict, for the (id, question) identity."""
    payload = json.dumps(item.question, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    """The content digest recorded beside a run's recipe."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recipe_config(args) -> dict:
    """The training recipe, for the config hash printed before the run.

    The output path is deliberately excluded: the six marker arms must hash
    identically except for ``marker_token``.
    """
    return {
        "arm": "marker-token ablation",
        "items": str(args.items),
        "items_sha256": file_sha256(args.items),
        "base_probs": str(args.base_probs),
        "base_probs_sha256": file_sha256(args.base_probs),
        "model": args.model,
        "option_marker": bool(args.option_marker),
        "noul_marker": bool(args.noul_marker),
        "marker_token": args.marker_token,
        "rank": args.rank,
        "max_length": args.max_length,
        "option_chunk_size": args.option_chunk_size,
        "option_max_tokens": args.option_max_tokens,
        "option_batch": args.option_batch,
        "train_safe_buckets": bool(args.train_safe_buckets),
        "lora_layers": args.lora_layers,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "alpha_lr": args.alpha_lr,
        "kl_weight": args.kl_weight,
        "ce_weight": args.ce_weight,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
    }


def config_hash(config: dict) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()


def dedup_by_id(
    items: list, seen: set[tuple[str, str]] | None = None
) -> tuple[list, int]:
    """Keep the first row per ``(id, question)``; return the kept list and drops.

    Id alone is not the identity: RACE carries 498 distinct questions over 144
    passage ids, and the canonical builder keys them on ``(id, question)``.
    Deduping by id alone silently deletes 354 of them.
    """
    seen = set() if seen is None else seen
    kept = []
    dropped = 0
    for item in items:
        key = (item.id, _question_digest(item))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(item)
    return kept, dropped


def head_logits(
    model: DecisionModel, item, question: dict | None = None
) -> torch.Tensor:
    """Head logits for an item, optionally over a substituted question.

    The K-sweep swaps in a question with fewer options, so the head must score
    the same option list the base distribution covers; otherwise the fused
    logits have mismatched lengths.
    """
    q = question or item.question
    instructions = q.get("instructions", "")
    if q["type"] == "noul":
        logit = model.forward_noul(item.state, instructions, q.get("criteria")).reshape(
            1
        )
        return torch.stack([torch.zeros_like(logit), logit], dim=-1)
    if q["type"] == "choice":
        return model.forward_choice(item.state, instructions, _options(q))
    return model.forward_score(item.state, instructions, _options(q))


def _active_teacher(probs: dict, name: str | None) -> dict | None:
    """Pick one teacher from the multi-teacher mapping.

    ``TypedQuestion.teacher_probs`` is namespaced by teacher
    (``{"jev": {...}, "gpt": {...}}``).  Older caches stored a flat
    ``{option: prob}`` dict, so both shapes must work; a namespaced dict read
    as flat would silently fail the option-key check and drop every label.
    """
    if not probs:
        return None
    if all(isinstance(value, dict) for value in probs.values()):
        for candidate in (name, "jev"):
            if candidate and candidate in probs:
                return probs[candidate]
        return next(iter(probs.values()))
    if any(isinstance(value, dict) for value in probs.values()):
        return None
    return probs


def soft_target(item, n_options: int) -> torch.Tensor | None:
    """Teacher distribution over options, when the item carries one.

    Returns ``None`` when the item has no teacher_probs or when the labels do
    not line up with the option keys, so the caller falls back to a hard label.
    """
    probs = _active_teacher(
        getattr(item, "teacher_probs", None) or {},
        getattr(item, "teacher_name", None),
    )
    if not probs or len(probs) != n_options:
        return None
    q = item.question
    if q["type"] == "choice":
        keys = [str(key) for key in q["criteria"]]
    elif q["type"] == "score":
        keys = [str(i) for i in range(len(q["criteria"]))]
    else:
        keys = ["false", "true"]
    if any(key not in probs for key in keys):
        return None
    values = torch.tensor([float(probs[key]) for key in keys], dtype=torch.float32)
    total = float(values.sum())
    if total <= 0:
        return None
    return values / total


def fusion_logits(
    base: torch.Tensor, head: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    return torch.log(base.clamp_min(1e-6)) + alpha * head


def item_loss(
    model: DecisionModel,
    item,
    base_probs: torch.Tensor,
    alphas: dict[str, torch.Tensor],
    kl_weight: float,
    ce_weight: float,
    answerable_weight: float = 0.0,
    answerable_pos_weight: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    q_type = item.question["type"]
    head = head_logits(model, item).reshape(-1)
    base = base_probs.to(head.device)
    logits = fusion_logits(base, head, alphas[q_type])
    mask_on = not feature_disabled(ANSWERABLE_MASK_SWITCH)
    answerable_false = getattr(item, "answerable", None) is False and mask_on
    is_teacher = getattr(item, "provenance", None) == "teacher"
    if answerable_false:
        # An abstention row trains the abstain target only.  Its label is kept
        # for provenance, so the task terms are zeroed at the loss: the option
        # head still runs (mask on the loss, not on the input) and its
        # gradient from this row is exactly zero.  The KL graph is not built:
        # it would be discarded, and the option forward is the expensive part.
        kl = torch.zeros((), device=logits.device)
        ce = torch.zeros((), device=logits.device)
    else:
        log_p = F.log_softmax(logits, dim=-1)
        kl = torch.sum(base * (torch.log(base.clamp_min(1e-6)) - log_p))
        # CE is already zero for an answerable=false row through this rule.
        # The KL zeroing above is the load-bearing guard for those rows.
        target = _label_index(item) if hard_label_eligible(item) else -1
        soft = soft_target(item, logits.numel())
        if soft is not None:
            # Teacher targets keep the label domain; the hard label only reports.
            ce = torch.sum(
                soft.to(logits.device)
                * (torch.log(soft.clamp_min(1e-6).to(logits.device)) - log_p)
            )
        elif target >= 0:
            ce = F.cross_entropy(
                logits.unsqueeze(0), torch.tensor([target], device=logits.device)
            )
        else:
            ce = torch.zeros((), device=logits.device)
    answerable_loss = torch.zeros((), device=logits.device)
    ans_target = answerable_target(item)
    if (
        answerable_weight
        and not is_teacher
        and ans_target is not None
        and getattr(model, "answerable_head", None) is not None
    ):
        logit = model.forward_answerable(
            item.state, item.question.get("instructions", "")
        ).reshape(())
        ans_label = torch.tensor(float(ans_target), device=logit.device)
        pos_weight = torch.tensor(
            answerable_pos_weight, device=logit.device, dtype=logit.dtype
        )
        answerable_loss = answerable_weight * F.binary_cross_entropy_with_logits(
            logit, ans_label, pos_weight=pos_weight
        )
    return (
        kl_weight * kl + ce_weight * ce + answerable_loss,
        float(kl.detach()),
        float(ce.detach()),
    )


@torch.no_grad()
def evaluate(
    model: DecisionModel,
    items: list,
    base_probs: dict[str, torch.Tensor],
    alphas: dict[str, torch.Tensor],
) -> dict[str, float]:
    model.eval()
    correct = 0.0
    corrected = 0.0
    n = 0
    per_type: dict[str, list[float]] = defaultdict(list)
    for item in items:
        base = base_probs.get(item.id)
        if base is None:
            continue
        head = head_logits(model, item).reshape(-1)
        logits = fusion_logits(
            base.to(head.device), head, alphas[item.question["type"]]
        )
        pred = int(torch.argmax(logits).item())
        if getattr(item, "answerable", None) is False or not _hard_label_valid(item):
            # Abstention rows keep a provenance label, not a gold answer, and
            # an invalid label has no target to score against.
            continue
        target = _label_index(item)
        if target < 0:
            continue
        k = logits.numel()
        chance = 1.0 / k
        hit = 1.0 if pred == target else 0.0
        correct += hit
        corrected += (hit - chance) / (1.0 - chance)
        per_type[item.question["type"]].append((hit - chance) / (1.0 - chance))
        n += 1
    model.train()
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "corrected": corrected / n if n else 0.0,
        "by_type": {t: sum(v) / len(v) for t, v in per_type.items() if v},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--base-probs", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--option-marker",
        action="store_true",
        help="Score options at a marker token (chunk=1 is the only exact setting)",
    )
    parser.add_argument(
        "--marker-token",
        type=int,
        default=None,
        help="Token id used as the option marker; default is the tokenizer's "
        "eos (the marker-token ablation varies only this)",
    )
    parser.add_argument(
        "--print-config-hash",
        action="store_true",
        help="Print the recipe config hash and exit before loading anything",
    )
    parser.add_argument(
        "--noul-marker",
        action="store_true",
        help="Score noul through the shared marker readout as a two-option "
        "question instead of the pooled binary head",
    )
    parser.add_argument("--option-chunk-size", type=int, default=1)
    parser.add_argument("--option-max-tokens", type=int, default=64)
    parser.add_argument(
        "--option-batch",
        type=int,
        default=1,
        help="Score this many options per forward along the batch dimension "
        "(1 = one suffix forward per option, the sequential path)",
    )
    parser.add_argument(
        "--train-safe-buckets",
        action="store_true",
        help="Pad the option block to a multiple of 8 and the row count to a "
        "power-of-two bucket; identical tokens, smaller padded shapes",
    )
    parser.add_argument(
        "--lora-layers",
        type=int,
        default=None,
        help="Inject LoRA into the last N blocks (negative = every block)",
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha-lr", type=float, default=1e-2)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.2)
    parser.add_argument(
        "--answerable-head",
        action="store_true",
        help="Add the Bernoulli answerable head (abstention); needs --answerable-items",
    )
    parser.add_argument("--answerable-weight", type=float, default=1.0)
    parser.add_argument(
        "--answerable-pos-weight",
        type=float,
        default=None,
        help="BCE positive weight; None balances by the training counts",
    )
    parser.add_argument(
        "--answerable-items",
        type=Path,
        nargs="*",
        default=None,
        help="Abstention JSONL files; appended to train only, never to val",
    )
    parser.add_argument(
        "--exclude-ids",
        type=Path,
        default=None,
        help="Leakage control, not the abstention mask: ids to drop from the "
        "main items and answerable items (abstention eval base ids, so the "
        "eval never appears in training).  answerable=false rows are kept in "
        "the training batch and masked in the loss",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-clusters",
        type=Path,
        default=None,
        help="JSON id->cluster manifest for the group-aware split",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = recipe_config(args)
    run_hash = config_hash(config)
    config["config_hash"] = run_hash
    print(f"config_hash {run_hash}", flush=True)
    print(json.dumps(config, sort_keys=True), flush=True)
    if args.print_config_hash:
        return 0

    items = load_jsonl(args.items)
    items, duplicate_rows = dedup_by_id(items)
    if duplicate_rows:
        print(
            f"  dropped {duplicate_rows} duplicate (id, question) row(s) from --items",
            flush=True,
        )
    base_records = [
        json.loads(line)
        for line in args.base_probs.read_text().splitlines()
        if line.strip()
    ]
    base_probs = {
        rec["id"]: torch.tensor(rec["probs"], dtype=torch.float32)
        for rec in base_records
    }
    items = [item for item in items if item.id in base_probs]
    exclude_ids: set[str] = set()
    if args.exclude_ids:
        exclude_ids = {
            line.strip()
            for line in args.exclude_ids.read_text().splitlines()
            if line.strip()
        }
    if exclude_ids:
        items = [item for item in items if item.id not in exclude_ids]
    if args.limit:
        items = items[: args.limit]
    train_items, val_items = split_items(
        items,
        args.val_fraction,
        args.seed,
        load_cluster_manifest(args.split_clusters) if args.split_clusters else None,
    )
    answerable_items = []
    for path in args.answerable_items or []:
        answerable_items.extend(load_jsonl(path))
    answerable_items = [
        item
        for item in answerable_items
        if item.id in base_probs
        and item.id not in exclude_ids
        and getattr(item, "answerable", None) is not None
    ]
    # An original that is already in the base corpus must not be counted twice
    # (and must not leak from val into train); dedup the negatives by id too.
    base_ids = {item.id for item in items}
    n_before = len(answerable_items)
    answerable_items = dedup_by_id(
        [item for item in answerable_items if item.id not in base_ids]
    )[0]
    duplicate_originals = n_before - len(answerable_items)
    if duplicate_originals:
        print(
            f"  dropped {duplicate_originals} answerable id(s) already in the base "
            "corpus or repeated",
            flush=True,
        )
    if args.answerable_head and not answerable_items:
        print(
            "  WARNING: --answerable-head is on but --answerable-items added no "
            "labeled items; the head will not train",
            flush=True,
        )
    if answerable_items:
        # Abstention sets are synthetic supervision, so they never enter val.
        train_items.extend(answerable_items)
    answerable_pos_weight = args.answerable_pos_weight
    if answerable_pos_weight is None:
        # Only rows that actually carry an answerable target set the balance:
        # teacher rows and invalid-label rows never enter the BCE.
        targets = [
            answerable_target(item)
            for item in train_items
            if getattr(item, "provenance", None) != "teacher"
        ]
        n_pos = sum(1 for target in targets if target is True)
        n_neg = sum(1 for target in targets if target is False)
        answerable_pos_weight = n_neg / max(n_pos, 1)
    print(
        f"train {len(train_items)} val {len(val_items)} "
        f"answerable {len(answerable_items)} pos_weight {answerable_pos_weight:.3f} "
        f"types { {t: sum(1 for i in items if i.question['type'] == t) for t in TYPES} }",
        flush=True,
    )

    backbone, tokenizer = load_causal_lm(
        args.model, device=args.device, freeze=True, flash_attention=False
    )
    gpu = GPUConfig(
        flash_attention=False,
        bf16_compute=True,
        max_length=args.max_length,
        gradient_checkpointing=False,
    )
    model = DecisionModel(
        backbone=backbone,
        tokenizer=tokenizer,
        rank=args.rank,
        mlp_layers=0,
        gpu_config=gpu,
        max_length=args.max_length,
        option_marker=args.option_marker,
        noul_marker=args.noul_marker,
        marker_token_id=args.marker_token,
        option_chunk_size=args.option_chunk_size,
        option_max_tokens=args.option_max_tokens,
        option_batch=args.option_batch,
        train_safe_buckets=args.train_safe_buckets,
        lora_layers=args.lora_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        answerable_head=args.answerable_head,
    )
    alphas = {t: torch.nn.Parameter(torch.zeros((), device=args.device)) for t in TYPES}
    head_params = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr},
            {"params": list(alphas.values()), "lr": args.alpha_lr},
        ]
    )
    print(f"trainable heads {sum(p.numel() for p in head_params):,}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(
        args.output / "metrics.jsonl",
        meta=build_run_meta(
            name=args.output.name,
            trainer="model/scripts/train_residual.py",
            config=config,
            dataset={
                "digest": config.get("config_hash"),
                "items": file_fingerprint(args.items),
                "base_probs": file_fingerprint(args.base_probs),
                "train": items_fingerprint(train_items),
                "val": items_fingerprint(val_items),
            },
            seed=args.seed,
            precision={"backbone": "bf16", "heads": "fp32"},
            optimizer={
                "name": "AdamW", "lr": args.lr, "alpha_lr": args.alpha_lr,
                "weight_decay": 0.01,
                "note": "weight_decay omitted from the AdamW call; torch default 0.01 applies",
            },
            scheduler="constant",
            max_grad_norm=1.0,
            batch={
                "per_rank_rows": 1, "accumulation_steps": 1,
                "world_size": 1, "effective_batch_rows": 1,
            },
            extra={
                "config_hash": run_hash,
                "answerable_pos_weight": answerable_pos_weight,
                "answerable_rows": len(answerable_items),
                "lora_layers": args.lora_layers,
                "backbone": args.model,
            },
        ),
    )
    best = None
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(train_items)
        random.Random(args.seed + epoch).shuffle(order)
        total = 0.0
        kl_total = 0.0
        ce_total = 0.0
        task_rows = 0
        objective_rows = 0
        masked_rows = 0
        task_loss_total = 0.0
        started = time.time()
        for index, item in enumerate(order, 1):
            loss, kl_value, ce_value = item_loss(
                model,
                item,
                base_probs[item.id],
                alphas,
                args.kl_weight,
                args.ce_weight,
                args.answerable_weight,
                answerable_pos_weight,
            )
            if getattr(item, "answerable", None) is False:
                masked_rows += 1
            else:
                # Keep the means comparable with runs before the mask: only
                # rows that entered the task terms enter the averages.  The KL
                # term is nonzero on teacher and invalid-label rows too, so
                # they belong here even when their CE is zero.
                task_rows += 1
                kl_total += kl_value
                ce_total += ce_value
                task_loss_total += float(loss.detach())
            optimizer.zero_grad(set_to_none=True)
            if loss.requires_grad:
                # A masked row has no graph when the answerable head is off:
                # the loss is exactly zero.  Skipping the backward is the same
                # as a zero-gradient step, and AdamW would skip it anyway.
                objective_rows += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_params + list(alphas.values()), 1.0)
                optimizer.step()
            total += float(loss.detach())
            if index % 200 == 0:
                rate = index / (time.time() - started)
                print(
                    f"  epoch {epoch} {index}/{len(order)} loss={total / index:.4f} "
                    f"{rate:.2f} items/s",
                    flush=True,
                )
        metrics = evaluate(model, val_items, base_probs, alphas)
        metrics["epoch"] = epoch
        metrics.update(summarize_legacy_train(
            total,
            kl_total,
            ce_total,
            loss_denominator=objective_rows,
            task_denominator=task_rows,
        ))
        metrics["train_loss_task"] = task_loss_total / max(1, task_rows)
        metrics["objective_rows"] = objective_rows
        metrics["task_rows"] = task_rows
        metrics["masked_rows"] = masked_rows
        metrics["kl_ce_ratio"] = (
            metrics["kl_mean"] / metrics["ce_mean"] if metrics["ce_mean"] else 0.0
        )
        metrics["alpha"] = {t: float(a.detach()) for t, a in alphas.items()}
        history.append(metrics)
        epoch_elapsed = time.time() - started
        normalized = normalize_epoch_event(metrics, "residual_listwise_paiwise")
        logger.log_epoch(
            epoch,
            train=normalized["train"],
            eval=normalized["eval"],
            lr=args.lr,
            elapsed_s=epoch_elapsed,
            samples=task_rows,
            samples_per_s=(
                task_rows / epoch_elapsed if epoch_elapsed > 0 else None
            ),
            extra=normalized.get("extra"),
        )
        print(f"  val {json.dumps(metrics)}", flush=True)
        if best is None or metrics["corrected"] > best:
            best = metrics["corrected"]
            stale = 0
            best_state = {
                # Head-only for a frozen backbone; LoRA adapters sit under
                # ``backbone.`` and stay because they are trainable.
                "heads": {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                    if "backbone" not in k or k in trainable_names
                },
                "alpha": {t: float(a.detach()) for t, a in alphas.items()},
            }
        else:
            stale += 1
            if stale > args.patience:
                print(f"  early stop at epoch {epoch} (best cc {best:.4f})", flush=True)
                break

    torch.save(
        {
            "heads": best_state["heads"],
            "alpha": best_state["alpha"],
            "config": checkpoint_config(
                args,
                answerable_pos_weight,
                resolve_training_marker(args, tokenizer),
            ),
            "history": history,
        },
        args.output / "residual.pt",
    )
    (args.output / "history.json").write_text(json.dumps(history, indent=1))
    logger.log_checkpoint(args.output / "residual.pt", extra={"role": "best_heads"})
    logger.log_end("completed", best_corrected=best, epochs_run=len(history))
    logger.close()
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"max_memory_allocated {peak:.1f} GiB", flush=True)
    print(f"saved {args.output / 'residual.pt'} best_cc={best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
