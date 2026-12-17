"""Train a listwise set head on top of a frozen backbone.

The head scores a whole option set in one sequence (see
``model.src.listwise``), and is fused with the base distribution exactly like
the per-option marker arm::

    logits = log(p_base) + alpha_type * listwise_log_probs

so the listwise and two-stage arms differ only in how the head reads the
options, not in the fusion, the data or the split.  The head contributes
log-probabilities, the same scale evaluation uses after averaging shifts.

Training samples a shuffled, gold-containing subset of size 2..K per item, so
the same head can rank a stage-1 shortlist.  At evaluation, choice items
average four cyclic shifts of the option order; score items keep the natural
order because rubric levels are ordered.

``KRINO_DISABLE_LISTWISE_ANSWERABLE_EXCLUSION`` turns the unanswerable-row
exclusion off for the mutation test in ``tests/conftest.py``; it is not a
production option.

Usage:
    python model/scripts/train_listwise.py \
        --items data/benchmarks/residual_train_20000_jev.jsonl \
        --base-probs data/benchmarks/base_probs_20000_qwen35.jsonl \
        --output model/experiments/listwise_b1 --epochs 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data.pipeline import load_jsonl
from model.scripts.train_residual import (
    TYPES,
    _label_index,
    _options,
    parse_lora_targets,
    split_items,
    soft_target,
)
from model.src.backbone import load_causal_lm
from model.src.decision_model import DecisionModel
from model.src.feature_flags import feature_disabled
from model.src.gpu_config import GPUConfig
from model.src.listwise import ListwiseMarkerReadout
from model.training.group_split import load_cluster_manifest
from model.training.observability import (
    RunLogger,
    build_run_meta,
    file_fingerprint,
    items_fingerprint,
    normalize_epoch_event,
)

TRAINED_TYPES = ("noul", "choice", "score")
LISTWISE_ANSWERABLE_SWITCH = "KRINO_DISABLE_LISTWISE_ANSWERABLE_EXCLUSION"


def unanswerable_excluded(item) -> bool:
    """Whether an unanswerable row is excluded from the listwise loss.

    The path has no abstain head, so an ``answerable=false`` row has nothing
    to teach.  It must not reach the CE: the paired corpus keeps the option set
    and the original label, so ``gold >= 0`` and the CE would train the head on
    a question with no answer.

    ``KRINO_DISABLE_LISTWISE_ANSWERABLE_EXCLUSION`` turns the exclusion off for
    the mutation test.
    """
    return getattr(item, "answerable", None) is False and not feature_disabled(
        LISTWISE_ANSWERABLE_SWITCH
    )


def training_set(items: list) -> tuple[list, list]:
    """Split items into ``(trained, abstention-excluded)``.

    Trained rows are the ``TRAINED_TYPES`` rows whose ``answerable`` is not
    explicitly False.  Key on the flag, not on ``_label_index < 0``: an
    ordinary item whose label sits outside the option keys must surface as an
    error, not vanish as if it were an abstention row.  The filter uses
    :func:`unanswerable_excluded`, so the env switch that disables the
    per-item guard also disables this one and the mutation test still bites.
    """
    typed = [item for item in items if item.question["type"] in TRAINED_TYPES]
    abstention = [item for item in typed if unanswerable_excluded(item)]
    kept = [item for item in typed if not unanswerable_excluded(item)]
    return kept, abstention


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def selection_sha256(items: list) -> str:
    """Stable hash of a training selection: sorted ``(id, type, label)`` rows.

    Two runs train on the same selection iff this matches.  The file hash is
    not the same thing: a rebuild can add a field without changing a single
    row this function sees.
    """
    rows = sorted(
        f"{item.id}\t{item.question['type']}\t{item.label!r}" for item in items
    )
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def run_provenance(args) -> dict:
    """Pin the code and inputs before the first training step.

    The branch name is not identity: it is rebased after the run.  Pass
    ``--code-commit`` on a host without git; the script, corpus, base-probs
    and held-out list are hashed from the files actually used.
    """
    provenance = {
        "code_commit": args.code_commit or _git_commit(),
        "script_sha256": _file_sha256(Path(__file__)),
        "corpus_sha256": args.corpus_sha256 or _file_sha256(args.items),
        "base_probs_sha256": _file_sha256(args.base_probs),
    }
    holdout = getattr(args, "holdout_ids", None)
    if holdout:
        provenance["holdout_ids_sha256"] = _file_sha256(holdout)
    return provenance


def _subset_probs(base: torch.Tensor, subset: list[int]) -> torch.Tensor:
    """Base distribution restricted to a subset and renormalised."""
    picked = base[torch.tensor(subset, device=base.device)].clamp_min(1e-6)
    return picked / picked.sum()


def fused_logits(
    base: torch.Tensor, head: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """``log(p_base) + alpha * head`` over the same subset."""
    return torch.log(base.clamp_min(1e-6)) + alpha * head


def item_loss(
    readout: ListwiseMarkerReadout,
    item,
    base: torch.Tensor,
    alpha: torch.Tensor,
    rng: random.Random,
    kl_weight: float,
    ce_weight: float,
    min_subset: int,
    shuffle_score: bool,
    max_subset: int | None = None,
    lora_kl_weight: float = 0.0,
    base_conditioned: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Listwise loss on one item over a sampled subset.

    ``lora_kl_weight`` anchors the readout distribution (before fusion) to the
    frozen base distribution.  The fused KL above already constrains the
    output; this term constrains the backbone readout the adapter changes, and
    it stays off by default so a frozen run is unchanged.
    """
    if unanswerable_excluded(item):
        zero = torch.zeros((), device=base.device)
        return zero, 0.0, 0.0
    q = item.question
    options = _options(q)
    gold = _label_index(item)
    if gold < 0:
        zero = torch.zeros((), device=base.device)
        return zero, 0.0, 0.0
    if q["type"] == "choice":
        subset = ListwiseMarkerReadout.sample_subset(
            len(options), gold, rng, min_size=min_subset, max_size=max_subset
        )
    elif shuffle_score:
        subset = ListwiseMarkerReadout.sample_subset(
            len(options), gold, rng, min_size=min_subset, max_size=max_subset
        )
    else:
        # Rubric levels are ordered; shuffling them breaks the scale.
        subset = list(range(len(options)))
    # The head contributes log-probabilities, the same scale evaluation uses
    # after averaging shifts, so one alpha means the same thing in both.  With
    # base conditioning the head also sees the frozen base distribution for
    # the same subset; without it the call is the pre-change one.
    subset_base = _subset_probs(base, subset)
    extra = {"base_probs": subset_base} if base_conditioned else {}
    head = torch.log_softmax(
        readout.score(
            item.state,
            q.get("instructions", ""),
            [options[index] for index in subset],
            **extra,
        ).reshape(-1),
        dim=-1,
    )
    subset_base = subset_base.to(head.device)
    logits = fused_logits(subset_base, head, alpha)
    log_p = F.log_softmax(logits, dim=-1)
    kl = torch.sum(subset_base * (torch.log(subset_base) - log_p))
    target = subset.index(gold)
    teacher = soft_target(item, len(options))
    if teacher is not None:
        teacher = teacher[torch.tensor(subset)].to(logits.device)
        teacher = teacher / teacher.sum().clamp_min(1e-6)
        ce = torch.sum(teacher * (torch.log(teacher.clamp_min(1e-6)) - log_p))
    else:
        ce = F.cross_entropy(
            logits.unsqueeze(0),
            torch.tensor([target], device=logits.device),
        )
    loss = kl_weight * kl + ce_weight * ce
    if lora_kl_weight:
        # ``head`` is log q over the same subset, so this is KL(base || q).
        anchor = torch.sum(subset_base * (torch.log(subset_base) - head))
        loss = loss + lora_kl_weight * anchor
    return loss, float(kl.detach()), float(ce.detach())


@torch.no_grad()
def evaluate(
    readout: ListwiseMarkerReadout,
    items: list,
    base_probs: dict[str, torch.Tensor],
    alphas: dict[str, torch.Tensor],
    shifts: int,
    max_set: int = 20,
    base_conditioned: bool = False,
) -> dict[str, float]:
    """Full-set evaluation.

    Every type is scored through the readout, so a type the trainer is
    training is a type the validation can see.  Noul and score keep the
    natural option order; choice averages ``shifts`` cyclic shifts of it.
    """
    model = readout.model
    model.eval()
    correct = 0.0
    corrected = 0.0
    n = 0
    capped = 0
    per_type: dict[str, list[float]] = defaultdict(list)
    for item in items:
        base = base_probs.get(item.id)
        if base is None:
            continue
        target = _label_index(item)
        if target < 0:
            continue
        q_type = item.question["type"]
        options = _options(item.question)
        scored_options = options
        if not readout.fits(options):
            # One sequence cannot hold the whole set; score a gold-anchored
            # subset so the item still counts, and report how many did.
            capped += 1
            others = [i for i in range(len(options)) if i != target]
            keep = sorted([target] + others[: max_set - 1])
            scored_options = [options[i] for i in keep]
            base = _subset_probs(base, keep)
            target = keep.index(target)
        # Noul is binary and unordered, so it takes the natural order like
        # score; only choice averages cyclic shifts.
        item_shifts = shifts if q_type == "choice" else 1
        extra = {"base_probs": base} if base_conditioned else {}
        probs = readout.score_shifted(
            item.state,
            item.question.get("instructions", ""),
            scored_options,
            shifts=item_shifts,
            **extra,
        ).reshape(-1)
        probs = torch.softmax(
            fused_logits(base.to(probs.device), torch.log(probs), alphas[q_type]),
            dim=-1,
        )
        pred = int(torch.argmax(probs).item())
        k = probs.numel()
        chance = 1.0 / k
        hit = 1.0 if pred == target else 0.0
        correct += hit
        corrected += (hit - chance) / (1.0 - chance)
        per_type[q_type].append((hit - chance) / (1.0 - chance))
        n += 1
    model.train()
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "corrected": corrected / n if n else 0.0,
        "by_type": {t: sum(v) / len(v) for t, v in per_type.items() if v},
        "capped_sets": capped,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--base-probs", type=Path, required=True)
    parser.add_argument(
        "--base-conditioned",
        action="store_true",
        help="Give the marker head the frozen base distribution as two "
        "per-option features (log p_base, is_base_argmax)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--option-max-tokens", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha-lr", type=float, default=1e-2)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.2)
    parser.add_argument(
        "--lora-layers",
        type=int,
        default=None,
        help="Inject LoRA into the last N blocks (negative = every block); "
        "omitted leaves the backbone frozen",
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--lora-targets",
        type=parse_lora_targets,
        default=("q_proj", "v_proj"),
        help="Comma-separated linear-layer suffixes that receive adapters",
    )
    parser.add_argument(
        "--lora-kl-weight",
        type=float,
        default=0.0,
        help="KL from the frozen base distribution to the pre-fusion readout; "
        "0 leaves the loss unchanged",
    )
    parser.add_argument(
        "--min-subset",
        type=int,
        default=2,
        help="Smallest gold-containing subset sampled during training",
    )
    parser.add_argument(
        "--max-subset",
        type=int,
        default=20,
        help="Largest option subset one sequence scores; also the eval "
        "fallback for sets that do not fit max_length",
    )
    parser.add_argument(
        "--shuffle-score",
        action="store_true",
        help="Also shuffle score items; off because rubric levels are ordered",
    )
    parser.add_argument(
        "--eval-shifts",
        type=int,
        default=4,
        help="Cyclic shifts averaged at evaluation",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-clusters",
        type=Path,
        default=None,
        help="JSON id->cluster manifest for the group-aware split",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed for the train/val split.  Keep it at 42 to match D20K "
        "when --seed varies the training run, or the seeds stop being "
        "replications of one recipe.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-seed",
        type=int,
        default=None,
        help="Seed torch's global RNG for reproducible model initialisation; "
        "omitted leaves the ambient RNG state",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load the items and print the post-filter split, then exit before "
        "loading the backbone; used to check corpus/base-prob coverage",
    )
    parser.add_argument(
        "--holdout-ids",
        type=Path,
        default=None,
        help="JSON id list (or {'ids': [...]}) excluded before the internal "
        "split; the frozen held-out gate evaluates these ids separately",
    )
    parser.add_argument(
        "--code-commit",
        default=None,
        help="Commit SHA recorded in provenance.json; inferred from git when "
        "omitted, and required on a host without git",
    )
    parser.add_argument(
        "--corpus-sha256",
        default=None,
        help="Override the corpus hash when the items file is not readable "
        "from the training host",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.torch_seed is not None:
        # Seed the global RNG before any model or data object is built.  The
        # flag is recorded in the checkpoint config, so a run that accepted it
        # without applying it would describe an initialisation it did not use.
        torch.manual_seed(args.torch_seed)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = run_provenance(args)
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=1) + "\n"
    )
    print(f"provenance {json.dumps(provenance)}", flush=True)

    items = load_jsonl(args.items)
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
    if args.holdout_ids:
        payload = json.loads(args.holdout_ids.read_text())
        holdout_ids = set(payload["ids"] if isinstance(payload, dict) else payload)
        items = [item for item in items if item.id not in holdout_ids]
        print(
            f"excluded {len(holdout_ids)} held-out ids; {len(items)} items remain",
            flush=True,
        )
    if args.limit:
        items = items[: args.limit]
    # The same call as train_residual, so the val split matches D20K.  The
    # split seed is separate from the training seed: a replication seed must
    # vary init and item order, not which items are held out.
    train_items, val_items = split_items(
        items,
        args.val_fraction,
        args.split_seed,
        load_cluster_manifest(args.split_clusters) if args.split_clusters else None,
    )
    train_items, abstention = training_set(train_items)
    if abstention:
        print(
            f"excluded {len(abstention)} abstention rows (answerable=False)",
            flush=True,
        )
    unlabeled = [item for item in train_items if _label_index(item) < 0]
    if unlabeled:
        shown = ", ".join(item.id for item in unlabeled[:10])
        raise RuntimeError(
            f"{len(unlabeled)} answerable train items have no label among the "
            f"options: {shown}"
        )
    fractional = [
        item
        for item in train_items
        if item.question["type"] == "score"
        and float(item.label) != int(round(float(item.label)))
    ]
    if fractional:
        print(
            f"{len(fractional)} score train items have a fractional label; "
            "the trainer rounds them to the nearest level",
            flush=True,
        )
    # The file hash alone cannot say the two arms train on the same rows: the
    # corpus was rebuilt with an added field.  The selection hashes can.
    provenance.update(
        {
            "corpus_note": (
                "8eb3b2a4 and 07600293 differ only by the added label_kind "
                "field; ids, states, labels and option sets are identical, "
                "and the training selection is unchanged."
            ),
            "split_selection_sha256": selection_sha256(items),
            "shared_train_selection_sha256": selection_sha256(
                [
                    item
                    for item in train_items
                    if item.question["type"] in ("choice", "score")
                ]
            ),
            "trained_selection_sha256": selection_sha256(train_items),
            "train_rows": len(train_items),
            "train_rows_by_type": {
                q_type: sum(
                    1 for item in train_items if item.question["type"] == q_type
                )
                for q_type in TYPES
            },
            "val_rows": len(val_items),
            "abstention_excluded_rows": len(abstention),
        }
    )
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=1) + "\n"
    )
    print(
        f"train {len(train_items)} val {len(val_items)} "
        f"types { {t: sum(1 for i in items if i.question['type'] == t) for t in TYPES} }",
        flush=True,
    )
    if args.dry_run:
        print(
            f"dry run: {len(items)} items after the base-probs and held-out filters "
            f"(train {len(train_items)} trained-type, val {len(val_items)})",
            flush=True,
        )
        return 0

    backbone, tokenizer = load_causal_lm(
        args.model, device=args.device, freeze=True, flash_attention=False
    )
    # Record the model that actually loaded, not only the requested name: a
    # default or a wrapper can substitute a different checkpoint.
    provenance["backbone_loaded"] = (
        getattr(getattr(backbone, "config", None), "_name_or_path", None) or args.model
    )
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=1) + "\n"
    )
    print(f"backbone loaded {provenance['backbone_loaded']}", flush=True)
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
        option_marker=True,
        option_chunk_size=1,
        option_max_tokens=args.option_max_tokens,
        lora_layers=args.lora_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_targets=args.lora_targets,
    )
    readout = ListwiseMarkerReadout(model)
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
            trainer="model/scripts/train_listwise.py",
            config={
                "backbone": args.model, "readout": "listwise",
                "rank": args.rank, "max_length": args.max_length,
                "kl_weight": args.kl_weight, "ce_weight": args.ce_weight,
                "seed": args.seed, "split_seed": args.split_seed,
                "min_subset": args.min_subset, "max_subset": args.max_subset,
                "shuffle_score": args.shuffle_score,
                "lora_layers": args.lora_layers, "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_targets": list(args.lora_targets),
                "lora_kl_weight": args.lora_kl_weight,
                "base_conditioned": args.base_conditioned,
            },
            dataset={
                "digest": provenance.get("trained_selection_sha256"),
                "items": file_fingerprint(args.items),
                "base_probs": file_fingerprint(args.base_probs),
                "train": items_fingerprint(train_items),
                "val": items_fingerprint(val_items),
                "provenance": provenance,
            },
            seed=args.seed,
            torch_seed=args.torch_seed,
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
            git={
                "commit": provenance.get("code_commit"),
                "branch": None, "dirty": None,
            },
            extra={
                "backbone_loaded": provenance.get("backbone_loaded"),
                "provenance": provenance,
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
        rng = random.Random(args.seed + epoch)
        rng.shuffle(order)
        total = kl_total = ce_total = 0.0
        task_rows = 0
        masked_rows = 0
        started = time.time()
        for index, item in enumerate(order, 1):
            if unanswerable_excluded(item):
                # No abstain head here, and item_loss returns a zero with no
                # graph, so the row must not reach backward().
                masked_rows += 1
                continue
            loss, kl_value, ce_value = item_loss(
                readout,
                item,
                base_probs[item.id],
                alphas[item.question["type"]],
                rng,
                args.kl_weight,
                args.ce_weight,
                args.min_subset,
                args.shuffle_score,
                args.max_subset,
                args.lora_kl_weight,
                args.base_conditioned,
            )
            task_rows += 1
            if not loss.requires_grad:
                # item_loss returns a constant zero only for a label with no
                # index.  The filter above leaves no such answerable item, so
                # this is a data or code error and must not pass silently.
                raise RuntimeError(f"item {item.id} produced a loss with no gradient")
            kl_total += kl_value
            ce_total += ce_value
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + list(alphas.values()), 1.0)
            optimizer.step()
            total += float(loss.detach())
            if index % 200 == 0:
                rate = index / (time.time() - started)
                print(
                    f"  epoch {epoch} {index}/{len(order)} "
                    f"loss={total / max(1, task_rows):.4f} "
                    f"{rate:.2f} items/s",
                    flush=True,
                )
        metrics = evaluate(
            readout,
            val_items,
            base_probs,
            alphas,
            args.eval_shifts,
            args.max_subset,
            args.base_conditioned,
        )
        metrics["epoch"] = epoch
        metrics["train_loss"] = total / max(1, task_rows)
        metrics["kl_mean"] = kl_total / max(1, task_rows)
        metrics["ce_mean"] = ce_total / max(1, task_rows)
        metrics["task_rows"] = task_rows
        metrics["masked_rows"] = masked_rows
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
            "config": {
                "backbone": args.model,
                "readout": "listwise",
                "rank": args.rank,
                "max_length": args.max_length,
                "kl_weight": args.kl_weight,
                "ce_weight": args.ce_weight,
                "seed": args.seed,
                "split_seed": args.split_seed,
                "option_marker": True,
                "option_chunk_size": 1,
                "option_max_tokens": args.option_max_tokens,
                "min_subset": args.min_subset,
                "max_subset": args.max_subset,
                "shuffle_score": args.shuffle_score,
                "eval_shifts": args.eval_shifts,
                "eval_shifts_types": ["choice"],
                "lr": args.lr,
                "alpha_lr": args.alpha_lr,
                "lora_layers": args.lora_layers,
                "lora_rank": args.lora_rank if args.lora_layers is not None else None,
                "lora_alpha": args.lora_alpha if args.lora_layers is not None else None,
                "lora_targets": (
                    list(args.lora_targets) if args.lora_layers is not None else None
                ),
                "lora_kl_weight": args.lora_kl_weight,
                "base_conditioned": args.base_conditioned,
                "holdout_ids": str(args.holdout_ids) if args.holdout_ids else None,
                "torch_seed": args.torch_seed,
                "provenance": provenance,
            },
            "history": history,
        },
        args.output / "listwise.pt",
    )
    (args.output / "history.json").write_text(json.dumps(history, indent=1))
    logger.log_checkpoint(args.output / "listwise.pt", extra={"role": "best_heads"})
    logger.log_end("completed", best_corrected=best, epochs_run=len(history))
    logger.close()
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"max_memory_allocated {peak:.1f} GiB", flush=True)
    print(f"saved {args.output / 'listwise.pt'} best_cc={best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
