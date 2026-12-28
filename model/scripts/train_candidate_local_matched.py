#!/usr/bin/env python3
"""Matched candidate-local scalar-head training on Qwen3-0.6B.

The three arms share one scalar head, data schedule, orders, seeds and token
accounting.  They differ only in backbone adaptation:

``frozen``
    Train the scalar head; every backbone parameter is frozen.
``lora``
    Train the same head and last-block q/k/v/o LoRA factors.
``full``
    Train the same head and every decoder-backbone parameter with fp32 master
    weights.  The unused causal-LM output embeddings stay frozen and are
    recorded explicitly.

Two candidate-local representations share one head, data schedule, orders and
seeds:

``dense``
    Each candidate is encoded independently as ``head + candidate`` with a
    causal mask; candidate positions continue after the head.  The head is
    recomputed for every candidate.  This is the dense matched control.
``shared_prefix``
    The head is encoded once with a KV cache, then every candidate runs as one
    suffix row over that cache.  Candidate rows stay isolated, positions start
    at the head length, and the cache keeps its autograd graph so gradients
    flow through the shared prefix.  Training and evaluation use this same
    function.  No bitwise equivalence to the dense path is required or gated;
    a ``control`` command measures the difference.

The native shared-prefix representation is intended for Qwen3 full attention.
A separate functional-GDN representation supports Qwen3.5 hybrid backbones by
forking an out-of-place cache for every candidate group.  It currently supports
per-item execution only; cross-item batched execution is refused rather than
silently falling back to the stock in-place cache.  The V100 kernels are
inference-only forward kernels (page table plus sequence lengths, no autograd);
they are not used for training.

The train command accepts only a train role and a model-selection role.  It
never accepts an eval plan.  Checkpoint selection uses model-selection macro
NLL only.  A separate eval command requires all three exact role plans, checks
their disjointness and binds the checkpoint to the same train/selection hashes.

Scope: the pinned R5 train role passes leakage/provenance gates, but production
training-corpus admission remains unaccepted.  Outputs are exploratory and are
not a clean-data, licence, calibration, or acceptance claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml
from model.evaluation import output_semantics as osem
from model.evaluation import position_bias as pb
from model.evaluation.candidate_encoding import encode_candidate_texts
from model.scripts import lmhead_pilot as lp
from model.scripts.rq2_contract_eval import summarize_evaluation
from model.scripts.train_panel2_lora import build_rows
from model.src import lora
from model.src.backbone import load_causal_lm
from model.src.isolated_scalar_head import ScalarHead
from model.training import recipe as recipe_lib
from model.training.precision import FP32MasterAdamW, preflight_master_memory

ARMS = ("frozen", "lora", "full")
DENSE_REPRESENTATION = "candidate_local_independent_causal_v2"
SHARED_PREFIX_REPRESENTATION = "candidate_local_shared_prefix_native_v1"
FUNCTIONAL_GDN_REPRESENTATION = "candidate_local_shared_prefix_functional_gdn_v1"
#: Backwards-compatible default and the name older checkpoints carry.
REPRESENTATION = DENSE_REPRESENTATION
REPRESENTATIONS = (
    DENSE_REPRESENTATION,
    SHARED_PREFIX_REPRESENTATION,
    FUNCTIONAL_GDN_REPRESENTATION,
)
SHARED_PREFIX_REPRESENTATIONS = (
    SHARED_PREFIX_REPRESENTATION,
    FUNCTIONAL_GDN_REPRESENTATION,
)
FUNCTIONAL_GDN_LINEAR_LORA_TARGETS = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
ATTENTION_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
FUNCTIONAL_GDN_LORA_TARGETS = (
    FUNCTIONAL_GDN_LINEAR_LORA_TARGETS + ATTENTION_LORA_TARGETS
)
EXECUTIONS = ("item", "batched")
CHECKPOINT_SCHEMA = "krino.candidate_local_checkpoint/v9"
SCOPE = (
    "Registered R5 train-role leakage/provenance PASS; production training-corpus "
    "admission unaccepted; exploratory only"
)
R5_PLAN_PINS = {
    "train": {
        "sha256": "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139",
        "rows": 27896,
        "records": 69495,
    },
    "model_selection": {
        "sha256": "149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b",
        "rows": 6985,
        "records": 17904,
    },
    "eval": {
        "sha256": "25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2",
        "rows": 11229,
        "records": 23043,
    },
    "calibration": {
        "sha256": "a6d82521473071e4e9618078fffcaec8f45edc5c53f525c767a1fdc405962d8d",
        "rows": 11434,
        "records": 23498,
    },
}
ROLE_OPTION_EXEMPT = frozenset({"no", "yes", "true", "false"})
HEX64 = frozenset("0123456789abcdef")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


IMPLEMENTATION_SHA256 = sha256_file(Path(__file__).resolve())


def canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256_bytes(raw)


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _check_sha256(value: str, label: str) -> str:
    wanted = value.strip().lower()
    if len(wanted) != 64 or any(c not in HEX64 for c in wanted):
        raise ValueError(f"{label} must be a full lowercase SHA-256, got {value!r}")
    return wanted


def _norm_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def select_per_type(
    items: Sequence[dict[str, Any]], per_type: int | None, seed: int
) -> list[dict[str, Any]]:
    """Deterministically cap each task without letting one task fill the run."""
    if per_type is None:
        return list(items)
    if per_type < 1:
        raise ValueError("per-type limit must be positive")
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_type[str(item["q_type"])].append(item)
    keep: set[str] = set()
    for q_type, group in sorted(by_type.items()):
        ordered = sorted(group, key=lambda item: str(item["id"]))
        random.Random(f"candidate-local:subset:{seed}:{q_type}").shuffle(ordered)
        keep.update(str(item["id"]) for item in ordered[:per_type])
    return [item for item in items if str(item["id"]) in keep]


def load_plan(
    path: Path,
    expected_sha256: str,
    role: str,
    *,
    per_type: int | None = None,
    subset_seed: int = 42,
    q_types: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hash and parse the same bytes, enforcing the registered R5 artifact."""
    wanted = _check_sha256(expected_sha256, f"{role} plan SHA-256")
    if role not in R5_PLAN_PINS:
        raise ValueError(f"role {role!r} is not a registered R5 plan role")
    pin = R5_PLAN_PINS[role]
    if wanted != pin["sha256"]:
        raise ValueError(
            f"{role} plan is not the registered R5 artifact: expected {pin['sha256']}, "
            f"got caller pin {wanted}"
        )
    data = path.read_bytes()
    actual = sha256_bytes(data)
    if actual != pin["sha256"]:
        raise ValueError(f"{role} plan SHA-256 mismatch: expected {pin['sha256']}, got {actual}")
    rows, split_field, masked = build_rows(data, noul_gold="role")
    metadata: dict[str, dict[str, Any]] = {}
    record_counts = Counter()
    record_roles = Counter()
    for line in data.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row_id = str(record["row_id"])
        record_role = record.get("internal_split", record.get("split"))
        record_roles[str(record_role)] += 1
        if record_role != role:
            raise ValueError(
                f"{path}: record {row_id!r} has role {record_role!r}, expected {role!r}"
            )
        record_counts[str(record.get("q_type"))] += 1
        metadata.setdefault(row_id, record)
    items = [
        {
            "id": row.row_id,
            "state": row.state,
            "instr": row.instructions,
            "texts": list(row.texts),
            "gold": int(row.gold),
            "q_type": row.q_type,
            "source": row.source,
            "split": row.split,
            "group": metadata.get(row.row_id, {}).get("group"),
            "state_key": metadata.get(row.row_id, {}).get("state_key"),
        }
        for row in rows
    ]
    record_total = int(sum(record_counts.values()))
    if len(items) != int(pin["rows"]) or record_total != int(pin["records"]):
        raise ValueError(
            f"{role} registered plan count mismatch: rows {len(items)} != {pin['rows']} "
            f"or records {record_total} != {pin['records']}"
        )
    if q_types is not None:
        allowed = {str(value) for value in q_types}
        unknown = allowed - {"noul", "choice", "score"}
        if unknown:
            raise ValueError(f"unknown question types: {sorted(unknown)}")
        items = [item for item in items if str(item["q_type"]) in allowed]
    if not items:
        raise ValueError(f"{role} plan has no scoreable rows after task filtering")
    wrong_roles = sorted({str(item["split"]) for item in items} - {role})
    if wrong_roles:
        raise ValueError(f"parsed rows carry unexpected roles: {wrong_roles}")
    report = {
        "path": str(path),
        "sha256": actual,
        "role": role,
        "split_field": split_field,
        "records": record_total,
        "registered_r5_artifact": True,
        "record_roles": dict(sorted(record_roles.items())),
        "record_q_type": dict(sorted(record_counts.items())),
        "rows": len(items),
        "row_q_type": dict(sorted(Counter(str(x["q_type"]) for x in items).items())),
        "masked_answerable_false": int(masked),
        "groups": len({str(x.get("group")) for x in items}),
    }
    selected = select_per_type(items, per_type, subset_seed)
    report["selected_rows"] = len(selected)
    report["selected_q_type"] = dict(
        sorted(Counter(str(x["q_type"]) for x in selected).items())
    )
    report["q_types"] = list(q_types) if q_types is not None else "all"
    report["subset_per_type"] = per_type
    report["subset_seed"] = subset_seed
    report["selected_row_ids_sha256"] = canonical_digest(sorted(str(item["id"]) for item in selected))
    return selected, report


def audit_role_disjoint(plan_items: dict[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    """Refuse any cross-role item, group, or normalized-state identity overlap."""
    names = sorted(plan_items)
    overlaps: dict[str, Any] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            a = plan_items[left]
            b = plan_items[right]
            result = {}
            for field in ("id", "group", "state_key"):
                av = {str(x.get(field)) for x in a if x.get(field) is not None}
                bv = {str(x.get(field)) for x in b if x.get(field) is not None}
                common = sorted(av & bv)
                result[field] = {"n": len(common), "examples": common[:5]}
            a_states = {_norm_text(x["state"]) for x in a}
            b_states = {_norm_text(x["state"]) for x in b}
            common_states = sorted(a_states & b_states)
            result["normalized_state"] = {
                "n": len(common_states),
                "sha256_examples": [sha256_bytes(x.encode())[:16] for x in common_states[:5]],
            }
            overlaps[f"{left}:{right}"] = result
            if any(result[field]["n"] for field in ("id", "group", "state_key", "normalized_state")):
                raise ValueError(f"protected role overlap {left}/{right}: {result}")
    return {"pairs": overlaps, "all_disjoint": True}


def audit_option_disjoint(
    reference_items: Sequence[dict[str, Any]],
    candidate_items: Sequence[dict[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    """Refuse non-role option text imported as new distractors.

    Native eval options are the instrument, not an import.  Only entries marked
    ``source_indices == -1`` are newly constructed distractors and therefore
    subject to the cross-role option-text prohibition.
    """
    reference = {
        _norm_text(text)
        for item in reference_items
        if item.get("q_type") in ("choice", "noul")
        for text in item["texts"]
        if _norm_text(text) not in ROLE_OPTION_EXEMPT
    }
    imported = sorted(
        {
            _norm_text(text)
            for item in candidate_items
            if item.get("q_type") in ("choice", "noul")
            for text, source in zip(
                item["texts"], item.get("source_indices", [-2] * len(item["texts"]))
            )
            if source == -1
            and _norm_text(text) in reference
            and _norm_text(text) not in ROLE_OPTION_EXEMPT
        }
    )
    report = {
        "label": label,
        "reference_non_role_options": len(reference),
        "imported_non_role_options": len(imported),
        "examples_sha256": [sha256_bytes(text.encode())[:16] for text in imported[:5]],
        "role_option_exemptions": sorted(ROLE_OPTION_EXEMPT),
        "scope": "new distractors only (source_indices == -1)",
    }
    if imported:
        raise ValueError(f"protected non-role option-text overlap {label}: {report}")
    return report


def choice_option_pool(items: Iterable[dict[str, Any]]) -> list[str]:
    """Return a deterministic, normalized-unique pool from Choice train rows only."""
    values: dict[str, str] = {}
    for item in items:
        if item.get("q_type") != "choice":
            continue
        for text in item["texts"]:
            if str(text).strip():
                values.setdefault(_norm_text(text), str(text))
    return [values[key] for key in sorted(values)]


def _place_candidates(
    texts: Sequence[str],
    source_indices: Sequence[int],
    gold_source_position: int,
    rng: random.Random,
    construction: str,
) -> tuple[list[str], list[int], int, str]:
    """Randomly deal candidates while preserving text and source identity."""
    k = len(texts)
    order = list(range(k))
    rng.shuffle(order)
    placed_texts = [texts[index] for index in order]
    placed_sources = [source_indices[index] for index in order]
    placed_gold = order.index(gold_source_position)
    return placed_texts, placed_sources, placed_gold, construction + "_random_gold_slot"


def resize_choice_item(
    item: dict[str, Any],
    target_k: int,
    pool: Sequence[str],
    rng: random.Random,
    distractors: str,
    *,
    randomize_gold_slot: bool = False,
) -> dict[str, Any]:
    """Resize Choice while preserving gold and optionally balancing its slot."""
    if item.get("q_type") != "choice":
        raise ValueError("only Choice rows may be resized")
    if target_k < 2:
        raise ValueError("target K must be at least two")
    if distractors not in ("random", "placeholder_lexicographic"):
        raise ValueError(f"unknown distractor mode {distractors!r}")
    out = dict(item)
    texts = list(item["texts"])
    gold = int(item["gold"])
    natural = len(texts)
    if not 0 <= gold < natural:
        raise ValueError(f"gold out of range for {item['id']}")
    if target_k < natural:
        others = [index for index in range(natural) if index != gold]
        kept = sorted([gold, *rng.sample(others, target_k - 1)])
        selected_texts = [texts[index] for index in kept]
        selected_sources = kept
        selected_gold = kept.index(gold)
        construction = "gold_preserving_shrink"
        mode = "native_subset"
    else:
        banned = {_norm_text(text) for text in texts}
        unique_pool: dict[str, str] = {}
        for text in pool:
            key = _norm_text(text)
            if key and key not in banned:
                unique_pool.setdefault(key, str(text))
        candidates = [unique_pool[key] for key in sorted(unique_pool)]
        needed = target_k - natural
        if len(candidates) < needed:
            raise ValueError(
                f"distractor pool has {len(candidates)} unique options, need {needed} "
                f"for {item['id']} at K={target_k}"
            )
        if distractors == "placeholder_lexicographic":
            added = candidates[:needed]
        else:
            added = rng.sample(candidates, needed)
        selected_texts = texts + list(added)
        selected_sources = list(range(natural)) + [-1] * needed
        selected_gold = gold
        construction = "native" if needed == 0 else f"{distractors}_distractor_growth"
        mode = "native" if needed == 0 else distractors
    if randomize_gold_slot:
        selected_texts, selected_sources, selected_gold, construction = _place_candidates(
            selected_texts, selected_sources, selected_gold, rng, construction
        )
    out.update(
        texts=list(selected_texts),
        gold=int(selected_gold),
        natural_k=natural,
        eval_k=target_k,
        construction=construction,
        source_indices=list(selected_sources),
        distractor_mode=mode,
    )
    if len({_norm_text(text) for text in out["texts"]}) != target_k:
        raise ValueError(f"constructed duplicate options for {item['id']}")
    if out["texts"][out["gold"]] != texts[gold]:
        raise ValueError(f"gold changed during resize for {item['id']}")
    return out


def _parse_ks(value: str | Sequence[int] | None, *, allow_native: bool) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if allow_native and parts == ["native"]:
            return None
        values = tuple(int(part) for part in parts)
    else:
        values = tuple(int(part) for part in value)
    if not values or len(set(values)) != len(values) or any(k < 2 for k in values):
        raise ValueError(f"invalid K list {value!r}")
    return values


def build_training_schedule(
    items: Sequence[dict[str, Any]],
    *,
    steps: int,
    batch_rows: int,
    n_perm: int,
    seed: int,
    choice_ks: tuple[int, ...] | None,
    distractors: str = "alternate",
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Build one arm-independent schedule, including orders and actual K."""
    if steps < 1 or batch_rows < 1 or n_perm < 1:
        raise ValueError("steps, batch_rows and n_perm must be positive")
    if distractors not in ("random", "placeholder_lexicographic", "alternate"):
        raise ValueError("train distractors must be random, placeholder_lexicographic, or alternate")
    ordered = sorted((dict(item) for item in items), key=lambda item: str(item["id"]))
    if not ordered:
        raise ValueError("empty training items")
    pool = choice_option_pool(ordered)
    rng = random.Random(f"candidate-local:schedule:{seed}")
    epoch: list[dict[str, Any]] = []
    schedule: list[list[dict[str, Any]]] = []
    public_steps: list[list[dict[str, Any]]] = []
    for step in range(steps):
        examples = []
        public_examples = []
        for j in range(batch_rows):
            index = step * batch_rows + j
            if index % len(ordered) == 0:
                epoch = list(ordered)
                rng.shuffle(epoch)
            source = epoch[index % len(epoch)]
            example_rng = random.Random(f"candidate-local:example:{seed}:{index}:{source['id']}")
            item = dict(source)
            if item["q_type"] == "choice" and choice_ks is not None:
                target_k = choice_ks[index % len(choice_ks)]
                mode = ("random" if index % 2 == 0 else "placeholder_lexicographic") if distractors == "alternate" else distractors
                item = resize_choice_item(item, target_k, pool, example_rng, mode)
            else:
                item = resize_choice_item(item, len(item["texts"]), pool, example_rng, "random") if item["q_type"] == "choice" else dict(item)
                item.update(
                    natural_k=len(item["texts"]),
                    eval_k=len(item["texts"]),
                    construction="native",
                    source_indices=list(range(len(item["texts"]))),
                    distractor_mode="native",
                )
            k = len(item["texts"])
            slot = index % k
            orders = pb.training_orders(k, int(item["gold"]), slot, n_perm, f"{seed}:{index}:{item['id']}")
            available_orders = math.factorial(k)
            if n_perm > available_orders:
                raise ValueError(
                    f"requested n_perm={n_perm} at K={k}, but only {available_orders} distinct orders exist"
                )
            if len(orders) != n_perm:
                raise ValueError(
                    f"requested n_perm={n_perm} at K={k}, but generator returned {len(orders)} distinct orders"
                )
            if len({tuple(order) for order in orders}) != len(orders):
                raise ValueError("training orders are not distinct")
            item["orders"] = orders
            item["requested_n_perm"] = n_perm
            item["actual_n_perm"] = len(orders)
            item["schedule_index"] = index
            examples.append(item)
            public_examples.append(
                {
                    "schedule_index": index,
                    "id": item["id"],
                    "q_type": item["q_type"],
                    "gold": int(item["gold"]),
                    "natural_k": int(item["natural_k"]),
                    "k": k,
                    "construction": item["construction"],
                    "distractor_mode": item["distractor_mode"],
                    "requested_n_perm": item["requested_n_perm"],
                    "actual_n_perm": item["actual_n_perm"],
                    "orders": orders,
                }
            )
        schedule.append(examples)
        public_steps.append(public_examples)
    public = {
        "schema": "krino.candidate_local_schedule/v1",
        "seed": seed,
        "steps": steps,
        "batch_rows": batch_rows,
        "n_perm": n_perm,
        "choice_ks": list(choice_ks) if choice_ks is not None else "native",
        "distractors": distractors,
        "source_rows": len(ordered),
        "pool_choice_options": len(pool),
        "steps_detail": public_steps,
    }
    # Bind the content too, but never write states, instructions, or option text
    # into the public schedule artifact.
    content = [
        [
            {
                "id": item["id"],
                "state": item["state"],
                "instr": item["instr"],
                "texts": item["texts"],
                "gold": item["gold"],
                "q_type": item["q_type"],
                "orders": item["orders"],
            }
            for item in step
        ]
        for step in schedule
    ]
    report = {
        "manifest": public,
        "manifest_sha256": canonical_digest(public),
        "content_sha256": canonical_digest(content),
        "pool_sha256": canonical_digest(pool),
    }
    return schedule, report


def synthetic_distractor_pool(target_k: int) -> list[str]:
    """Return content-free placeholders outside every registered data role."""
    if target_k < 2:
        raise ValueError("target K must be at least two")
    return [f"__synthetic_distractor_{index:04d}__" for index in range(target_k)]


def assign_roster_gold_slots(
    cells: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Deal gold slots as evenly as possible within each K-specific roster.

    This balances slot frequencies across items; it does not create samples for
    slots that cannot be covered when roster size is smaller than K.
    """
    by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        if cell.get("q_type") == "choice":
            by_k[int(len(cell["texts"]))].append(cell)
    report = {}
    for k, group in sorted(by_k.items()):
        ordered = sorted(group, key=lambda cell: str(cell["id"]))
        n = len(ordered)
        base, remainder = divmod(n, k)
        slots = [slot for slot in range(k) for _ in range(base)]
        slots += list(range(remainder))
        # Deterministic roster-level permutation, independent of arm.
        random.Random(f"candidate-local:roster-gold:{k}:{n}").shuffle(slots)
        if len(slots) != n:
            raise RuntimeError("roster gold slot assignment length mismatch")
        counts = [0] * k
        for cell, slot in zip(ordered, slots):
            gold_text = cell["texts"][int(cell["gold"])]
            source_position = int(cell["gold"])
            order = list(range(k))
            order.remove(source_position)
            order.insert(int(slot), source_position)
            cell["texts"] = [cell["texts"][index] for index in order]
            cell["source_indices"] = [cell["source_indices"][index] for index in order]
            cell["gold"] = int(slot)
            if cell["texts"][int(slot)] != gold_text:
                raise RuntimeError("roster gold reassignment changed gold text")
            cell["construction"] = str(cell["construction"]) + "_roster_balanced_gold_slot"
            counts[int(slot)] += 1
        report[str(k)] = {
            "rows": n,
            "slot_counts": counts,
            "min_slot_count": min(counts),
            "max_slot_count": max(counts),
            "empty_slots": sum(count == 0 for count in counts),
            "balanced_max_difference": max(counts) - min(counts),
            "note": "Frequencies differ by at most one; empty slots are unavoidable when rows < K.",
        }
    return report


def build_eval_cells(
    items: Sequence[dict[str, Any]],
    *,
    pool: Sequence[str],
    choice_ks: tuple[int, ...],
    seed: int,
    distractors: str,
    pool_provenance: str = "synthetic_content_free",
) -> list[dict[str, Any]]:
    """Construct independent eval cells; Noul/Score remain native-K only."""
    if pool_provenance != "synthetic_content_free":
        raise ValueError(f"unknown eval distractor pool provenance {pool_provenance!r}")
    cells: list[dict[str, Any]] = []
    for source in sorted(items, key=lambda item: str(item["id"])):
        if source["q_type"] == "choice":
            targets = choice_ks
        else:
            targets = (len(source["texts"]),)
        for target_k in targets:
            rng = random.Random(f"candidate-local:eval:{seed}:{source['id']}:{target_k}")
            if source["q_type"] == "choice":
                item = resize_choice_item(
                    source, target_k, pool, rng, distractors, randomize_gold_slot=False
                )
                cell = f"choice_K{target_k}_{item['distractor_mode']}"
            else:
                item = dict(source)
                item.update(
                    natural_k=len(item["texts"]),
                    eval_k=len(item["texts"]),
                    construction="native",
                    source_indices=list(range(len(item["texts"]))),
                    distractor_mode="native",
                )
                cell = f"{source['q_type']}_native"
            item["source_id"] = str(source["id"])
            item["id"] = f"{cell}:{source['id']}"
            item["cell"] = cell
            item["distractor_pool_provenance"] = pool_provenance
            cells.append(item)
    roster_report = assign_roster_gold_slots(cells)
    for cell in cells:
        cell["roster_gold_assignment"] = roster_report
    return cells


def model_file_manifest(snapshot: Path) -> dict[str, Any]:
    """Hash every regular file in the exact model snapshot, following links."""
    files = []
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(snapshot).as_posix()
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not files:
        raise ValueError(f"model snapshot has no files: {snapshot}")
    weight_files = [
        item for item in files if item["path"].endswith((".safetensors", ".bin", ".pt", ".pth"))
    ]
    if not weight_files:
        raise ValueError(f"model snapshot has no weight files: {snapshot}")
    return {
        "files": files,
        "manifest_sha256": canonical_digest(files),
        "weight_files": weight_files,
        "weight_manifest_sha256": canonical_digest(weight_files),
    }


def resolve_model_snapshot(model_id: str) -> tuple[Path, str]:
    """Resolve offline and return the exact snapshot path and revision."""
    candidate = Path(model_id).expanduser()
    if candidate.exists():
        snapshot = candidate.resolve()
    else:
        snapshot = Path(snapshot_download(model_id, local_files_only=True)).resolve()
    revision = snapshot.name
    refs = snapshot / "refs"
    if refs.exists():
        ref_files = sorted(path for path in refs.rglob("*") if path.is_file())
        if ref_files:
            revision = ref_files[0].read_text().strip()
    return snapshot, revision


def _pad_token_id(tok: Any) -> int:
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None) or 0
    return int(pad_id)


def dense_independent_states(
    backbone: Any,
    head_tokens: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    order: Sequence[int],
    *,
    candidate_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[Any, dict[str, Any]]:
    """Encode every candidate as one causal ``head + suffix`` row.

    This is the dense matched control: the prefix is recomputed for every
    candidate.  States are returned in display order.
    """
    import torch

    k = len(suffixes)
    if sorted(int(x) for x in order) != list(range(k)):
        raise ValueError("order is not a permutation of the candidates")
    encoded = [list(head_tokens) + list(suffixes[int(natural)]) for natural in order]
    if max(map(len, encoded)) > max_ctx:
        raise ValueError(
            f"candidate needs {max(map(len, encoded))} tokens, limit {max_ctx}; refusing truncation"
        )
    pieces: list[Any] = []
    forwards = 0
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for start in range(0, k, candidate_batch):
            group = encoded[start : start + candidate_batch]
            lengths = torch.tensor([len(tokens) for tokens in group], device=device)
            width = int(lengths.max())
            batch = len(group)
            input_ids = torch.full(
                (batch, width), pad_id, dtype=torch.long, device=device
            )
            attention = torch.zeros((batch, width), dtype=torch.long, device=device)
            positions = torch.zeros((batch, width), dtype=torch.long, device=device)
            for row, tokens in enumerate(group):
                n = len(tokens)
                input_ids[row, :n] = torch.tensor(tokens, device=device)
                attention[row, :n] = 1
                positions[row, :n] = torch.arange(n, device=device)
            output = backbone(
                input_ids=input_ids,
                attention_mask=attention,
                position_ids=positions,
            )
            hidden = output.last_hidden_state
            pieces.append(hidden[torch.arange(batch, device=device), lengths - 1])
            forwards += 1
        states = torch.cat(pieces, dim=0)
    prefix_tokens = int(len(head_tokens)) * k
    candidate_tokens = int(sum(len(suffixes[n]) for n in order))
    attention_pairs = int(
        sum(
            (len(head_tokens) + len(suffixes[n]))
            * (len(head_tokens) + len(suffixes[n]) + 1)
            // 2
            for n in order
        )
    )
    return states, {
        "representation": DENSE_REPRESENTATION,
        "prefix_tokens": prefix_tokens,
        "candidate_tokens": candidate_tokens,
        "prefix_forwards": k,
        "candidate_forwards": int(forwards),
        "suffix_forwards": 0,
        "processed_tokens": prefix_tokens + candidate_tokens,
        "tokens": prefix_tokens + candidate_tokens,
        "attention_pairs": attention_pairs,
        "candidates": k,
        "max_sequence_tokens": int(max(map(len, encoded))),
    }


def begin_shared_prefix(
    backbone: Any,
    head_tokens: Sequence[int],
    *,
    device: Any,
    grad: bool,
) -> tuple[Any, int]:
    """Encode the head once and return a cache that keeps its autograd graph."""
    import torch

    context = torch.enable_grad() if grad else torch.no_grad()
    prefix_len = len(head_tokens)
    with context:
        ids = torch.tensor([list(head_tokens)], dtype=torch.long, device=device)
        attention = torch.ones((1, prefix_len), dtype=torch.long, device=device)
        positions = torch.arange(prefix_len, device=device).unsqueeze(0)
        output = backbone(
            input_ids=ids,
            attention_mask=attention,
            position_ids=positions,
            use_cache=True,
        )
    cache = output.past_key_values
    if cache is None:
        raise RuntimeError(
            "backbone did not return a KV cache; shared-prefix training needs use_cache=True"
        )
    return cache, prefix_len


def shared_prefix_states_from_cache(
    backbone: Any,
    cache: Any,
    suffixes: Sequence[Sequence[int]],
    order: Sequence[int],
    prefix_len: int,
    *,
    candidate_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
    cache_scaled: bool,
) -> tuple[Any, bool, dict[str, Any]]:
    """Run candidate suffix rows over a prefix cache.

    Every row attends to the shared head and to itself only, with positions
    starting at ``prefix_len``.  The cache is repeated across rows before the
    first use and cropped back to the prefix after every group, so a second
    order can reuse the same prefix graph.  Returns states in display order,
    the updated ``cache_scaled`` flag, and the resource record.
    """
    import torch

    k = len(suffixes)
    if sorted(int(x) for x in order) != list(range(k)):
        raise ValueError("order is not a permutation of the candidates")
    rows = min(max(1, int(candidate_batch)), k)
    width = max(len(suffixes[int(natural)]) for natural in order)
    if prefix_len + width > max_ctx:
        raise ValueError(
            f"prefix {prefix_len} + suffix {width} exceeds limit {max_ctx}; refusing truncation"
        )
    if rows > 1 and not cache_scaled:
        if not hasattr(cache, "batch_repeat_interleave"):
            raise RuntimeError("prefix cache cannot be shared across candidate rows")
        cache.batch_repeat_interleave(rows)
        cache_scaled = True
    pieces: list[Any] = []
    forwards = 0
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for start in range(0, k, rows):
            group = [list(suffixes[int(natural)]) for natural in order[start : start + rows]]
            count = len(group)
            batch = group + [group[-1]] * (rows - count)
            input_ids = torch.full(
                (rows, width), pad_id, dtype=torch.long, device=device
            )
            mask = torch.zeros(
                (rows, prefix_len + width), dtype=torch.long, device=device
            )
            mask[:, :prefix_len] = 1
            positions = torch.zeros((rows, width), dtype=torch.long, device=device)
            last = torch.zeros(count, dtype=torch.long, device=device)
            for row, tokens in enumerate(batch):
                n = len(tokens)
                input_ids[row, :n] = torch.tensor(tokens, device=device)
                mask[row, prefix_len : prefix_len + n] = 1
                positions[row, :n] = torch.arange(
                    prefix_len, prefix_len + n, device=device
                )
                if row < count:
                    last[row] = n - 1
            output = backbone(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
            )
            hidden = output.last_hidden_state
            pieces.append(hidden[torch.arange(count, device=device), last])
            forwards += 1
            cache.crop(-width)
        states = torch.cat(pieces, dim=0)
    candidate_tokens = int(sum(len(suffixes[n]) for n in order))
    prefix_pairs = prefix_len * (prefix_len + 1) // 2
    suffix_pairs = int(
        sum(
            (prefix_len + len(suffixes[n])) * (prefix_len + len(suffixes[n]) + 1) // 2
            - prefix_pairs
            for n in order
        )
    )
    return states, cache_scaled, {
        "representation": SHARED_PREFIX_REPRESENTATION,
        "prefix_tokens": int(prefix_len),
        "candidate_tokens": candidate_tokens,
        "prefix_forwards": 1,
        "candidate_forwards": 0,
        "suffix_forwards": int(forwards),
        "processed_tokens": int(prefix_len) + candidate_tokens,
        "tokens": int(prefix_len) + candidate_tokens,
        "attention_pairs": int(prefix_pairs + suffix_pairs),
        "candidates": k,
        "max_sequence_tokens": int(prefix_len + width),
    }


def begin_functional_gdn_prefix(
    backbone: Any,
    head_tokens: Sequence[int],
    *,
    device: Any,
    grad: bool,
) -> tuple[Any, int]:
    """Encode one head with the out-of-place hybrid cache used for training."""
    from model.src.functional_hybrid_cache import functional_hybrid_cache

    context = torch.enable_grad() if grad else torch.no_grad()
    prefix_len = len(head_tokens)
    if prefix_len < 1:
        raise ValueError("functional-GDN prefix needs at least one token")
    cache = functional_hybrid_cache(backbone.config)
    with context:
        output = backbone(
            input_ids=torch.tensor(
                [list(head_tokens)], dtype=torch.long, device=device
            ),
            attention_mask=torch.ones(
                (1, prefix_len), dtype=torch.long, device=device
            ),
            position_ids=torch.arange(prefix_len, device=device).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
        )
    if output.past_key_values is not cache:
        raise RuntimeError("functional-GDN backbone replaced the supplied cache")
    return cache, prefix_len


def functional_gdn_states_from_cache(
    backbone: Any,
    cache: Any,
    suffixes: Sequence[Sequence[int]],
    order: Sequence[int],
    prefix_len: int,
    *,
    candidate_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[Any, dict[str, Any]]:
    """Run display-order suffix groups over fresh forks of one prefix cache.

    Unlike the native full-attention path, a fork is never cropped and reused:
    its linear-attention state has already advanced through the suffix.  Every
    group therefore starts from the untouched prefix, including later groups
    and later orders.  Padding rows are not added; the final group may be
    narrower, matching the dense control's actual batch shape.
    """
    from model.src.hybrid_cache import fork_prefix_cache

    k = len(suffixes)
    if sorted(int(x) for x in order) != list(range(k)):
        raise ValueError("order is not a permutation of the candidates")
    rows = min(max(1, int(candidate_batch)), k)
    groups = [
        [list(suffixes[int(natural)]) for natural in order[start : start + rows]]
        for start in range(0, k, rows)
    ]
    if any(max(map(len, group)) == 1 for group in groups):
        raise ValueError(
            "functional-GDN matched training refuses one-token suffix groups: "
            "transformers cached decode uses a separate in-place fused update; "
            "that known kernel issue is not fixed by this representation"
        )
    max_width = max(len(suffixes[int(natural)]) for natural in order)
    if prefix_len + max_width > max_ctx:
        raise ValueError(
            f"prefix {prefix_len} + suffix {max_width} exceeds limit {max_ctx}; refusing truncation"
        )
    pieces: list[Any] = []
    forwards = 0
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for group in groups:
            count = len(group)
            width = max(map(len, group))
            input_ids = torch.full(
                (count, width), pad_id, dtype=torch.long, device=device
            )
            mask = torch.zeros(
                (count, prefix_len + width), dtype=torch.long, device=device
            )
            mask[:, :prefix_len] = 1
            positions = torch.zeros(
                (count, width), dtype=torch.long, device=device
            )
            last = torch.zeros(count, dtype=torch.long, device=device)
            for row, tokens in enumerate(group):
                n = len(tokens)
                input_ids[row, :n] = torch.tensor(tokens, device=device)
                mask[row, prefix_len : prefix_len + n] = 1
                positions[row, :n] = torch.arange(
                    prefix_len, prefix_len + n, device=device
                )
                last[row] = n - 1
            output = backbone(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=fork_prefix_cache(cache, count),
                use_cache=False,
            )
            hidden = output.last_hidden_state
            pieces.append(hidden[torch.arange(count, device=device), last])
            forwards += 1
        states = torch.cat(pieces, dim=0)
    candidate_tokens = int(sum(len(suffixes[n]) for n in order))
    prefix_pairs = prefix_len * (prefix_len + 1) // 2
    suffix_pairs = int(
        sum(
            (prefix_len + len(suffixes[n]))
            * (prefix_len + len(suffixes[n]) + 1)
            // 2
            - prefix_pairs
            for n in order
        )
    )
    return states, {
        "representation": FUNCTIONAL_GDN_REPRESENTATION,
        "execution": "item",
        "prefix_tokens": int(prefix_len),
        "candidate_tokens": candidate_tokens,
        "prefix_forwards": 1,
        "candidate_forwards": 0,
        "suffix_forwards": int(forwards),
        "processed_tokens": int(prefix_len) + candidate_tokens,
        "tokens": int(prefix_len) + candidate_tokens,
        "attention_pairs": int(prefix_pairs + suffix_pairs),
        "candidates": k,
        "max_sequence_tokens": int(prefix_len + max_width),
        "cache": "functional_out_of_place_fresh_fork_per_group",
    }


def functional_gdn_order_states(
    backbone: Any,
    head_tokens: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any]]:
    """Reuse one functional prefix graph across orders with fresh group forks."""
    if not orders:
        raise ValueError("functional-GDN scoring needs at least one order")
    cache, prefix_len = begin_functional_gdn_prefix(
        backbone, head_tokens, device=device, grad=grad
    )
    states: list[Any] = []
    resources: list[dict[str, Any]] = []
    for order in orders:
        result, resource = functional_gdn_states_from_cache(
            backbone,
            cache,
            suffixes,
            order,
            prefix_len,
            candidate_batch=candidate_batch,
            pad_id=pad_id,
            max_ctx=max_ctx,
            device=device,
            grad=grad,
        )
        states.append(result)
        resources.append(resource)
    for index in range(1, len(resources)):
        resources[index] = dict(resources[index])
        resources[index]["prefix_tokens"] = 0
        resources[index]["prefix_forwards"] = 0
        resources[index]["processed_tokens"] = resources[index]["candidate_tokens"]
        resources[index]["tokens"] = resources[index]["candidate_tokens"]
    combined = {
        "representation": FUNCTIONAL_GDN_REPRESENTATION,
        "execution": "item",
        "prefix_tokens": int(prefix_len),
        "candidate_tokens": int(sum(r["candidate_tokens"] for r in resources)),
        "prefix_forwards": 1,
        "candidate_forwards": 0,
        "suffix_forwards": int(sum(r["suffix_forwards"] for r in resources)),
        "processed_tokens": int(prefix_len)
        + sum(int(r["candidate_tokens"]) for r in resources),
        "tokens": int(prefix_len)
        + sum(int(r["candidate_tokens"]) for r in resources),
        "attention_pairs": int(
            sum(int(r["attention_pairs"]) for r in resources)
            - (len(resources) - 1) * (prefix_len * (prefix_len + 1) // 2)
        ),
        "orders": len(resources),
        "cache": "functional_out_of_place_fresh_fork_per_group",
    }
    return states, resources, combined


def shared_prefix_order_states(
    backbone: Any,
    head_tokens: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any]]:
    """One prefix pass, then every order's suffix rows over the same cache."""
    if not orders:
        raise ValueError("shared-prefix scoring needs at least one order")
    cache, prefix_len = begin_shared_prefix(
        backbone, head_tokens, device=device, grad=grad
    )
    states: list[Any] = []
    resources: list[dict[str, Any]] = []
    cache_scaled = False
    for order in orders:
        result, cache_scaled, resource = shared_prefix_states_from_cache(
            backbone,
            cache,
            suffixes,
            order,
            prefix_len,
            candidate_batch=candidate_batch,
            pad_id=pad_id,
            max_ctx=max_ctx,
            device=device,
            grad=grad,
            cache_scaled=cache_scaled,
        )
        states.append(result)
        resources.append(resource)
    # Attribute the single prefix pass to the first order; later orders reuse it.
    for index in range(1, len(resources)):
        resources[index] = dict(resources[index])
        resources[index]["prefix_tokens"] = 0
        resources[index]["prefix_forwards"] = 0
        resources[index]["processed_tokens"] = resources[index]["candidate_tokens"]
        resources[index]["tokens"] = resources[index]["candidate_tokens"]
    combined = {
        "representation": SHARED_PREFIX_REPRESENTATION,
        "prefix_tokens": int(prefix_len),
        "candidate_tokens": int(sum(r["candidate_tokens"] for r in resources)),
        "prefix_forwards": 1,
        "candidate_forwards": 0,
        "suffix_forwards": int(sum(r["suffix_forwards"] for r in resources)),
        "processed_tokens": int(prefix_len)
        + sum(int(r["candidate_tokens"]) for r in resources),
        "attention_pairs": int(
            prefix_len * (prefix_len + 1) // 2
            + sum(int(r["attention_pairs"]) for r in resources)
            - len(resources) * (prefix_len * (prefix_len + 1) // 2)
        ),
        "orders": len(resources),
    }
    return states, resources, combined


def begin_shared_prefix_batch(
    backbone: Any,
    heads: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: Any,
    grad: bool,
) -> tuple[Any, list[tuple[Any, Any]], list[int], int]:
    """Encode several independent item heads in one prefill forward.

    Each row carries its own head tokens, right-padded to the longest head and
    masked out beyond its real length.  The returned snapshot holds the
    prefill K/V tensors for every row so later rounds can select the rows they
    need without losing the autograd graph.
    """
    import torch

    if not heads:
        raise ValueError("batched shared prefix needs at least one head")
    lengths = [len(head) for head in heads]
    if any(length < 1 for length in lengths):
        raise ValueError("every item head needs at least one token")
    width = max(lengths)
    rows = len(heads)
    input_ids = torch.full((rows, width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros((rows, width), dtype=torch.long, device=device)
    positions = torch.zeros((rows, width), dtype=torch.long, device=device)
    for row, head in enumerate(heads):
        count = len(head)
        input_ids[row, :count] = torch.tensor(list(head), dtype=torch.long, device=device)
        attention[row, :count] = 1
        positions[row, :count] = torch.arange(count, device=device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        output = backbone(
            input_ids=input_ids,
            attention_mask=attention,
            position_ids=positions,
            use_cache=True,
        )
    cache = output.past_key_values
    if cache is None:
        raise RuntimeError(
            "backbone did not return a KV cache; shared-prefix training needs use_cache=True"
        )
    snapshot: list[tuple[Any, Any]] = []
    for layer in getattr(cache, "layers", []):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None:
            raise RuntimeError("shared-prefix batch needs initialized cache layers")
        snapshot.append((keys, values))
    if not snapshot:
        raise RuntimeError("shared-prefix batch found no cache layers")
    if int(snapshot[0][0].shape[0]) != rows:
        raise RuntimeError("prefix cache batch size does not match the batched heads")
    return cache, snapshot, lengths, width


def _select_prefix_rows(
    cache: Any,
    snapshot: Sequence[tuple[Any, Any]],
    indices: Sequence[int],
    *,
    device: Any,
) -> None:
    """Rebind the cache to selected prefill rows, keeping their autograd graph."""
    import torch

    index = torch.tensor(list(indices), dtype=torch.long, device=device)
    layers = getattr(cache, "layers", [])
    if len(layers) != len(snapshot):
        raise RuntimeError("prefix cache layer count changed between rounds")
    for layer, (keys, values) in zip(layers, snapshot):
        layer.keys = keys.index_select(0, index)
        layer.values = values.index_select(0, index)


def _shared_resource(
    prefix_len: int,
    order: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    *,
    first_order: bool,
    suffix_forwards: int,
    execution: str,
) -> dict[str, Any]:
    """Per-item logical resource record for one order."""
    candidate_tokens = int(sum(len(suffixes[int(natural)]) for natural in order))
    prefix_pairs = prefix_len * (prefix_len + 1) // 2
    suffix_pairs = int(
        sum(
            (prefix_len + len(suffixes[int(natural)]))
            * (prefix_len + len(suffixes[int(natural)]) + 1)
            // 2
            - prefix_pairs
            for natural in order
        )
    )
    attributed_prefix = prefix_len if first_order else 0
    return {
        "representation": SHARED_PREFIX_REPRESENTATION,
        "execution": execution,
        "prefix_tokens": attributed_prefix,
        "candidate_tokens": candidate_tokens,
        "prefix_forwards": 1 if first_order else 0,
        "candidate_forwards": 0,
        "suffix_forwards": int(suffix_forwards),
        "processed_tokens": attributed_prefix + candidate_tokens,
        "tokens": attributed_prefix + candidate_tokens,
        "attention_pairs": int(prefix_pairs + suffix_pairs),
        "candidates": len(order),
        "max_sequence_tokens": int(
            prefix_len + max(len(suffixes[int(natural)]) for natural in order)
        ),
    }


def shared_prefix_batch_order_states(
    backbone: Any,
    heads: Sequence[Sequence[int]],
    suffix_lists: Sequence[Sequence[Sequence[int]]],
    orders_lists: Sequence[Sequence[Sequence[int]]],
    *,
    row_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[list[list[Any]], list[list[dict[str, Any]]], dict[str, Any]]:
    """Score many items and orders with one batched prefix and suffix rounds.

    Items stay isolated two ways: each suffix row selects only its own item's
    cached prefix, and the attention mask zeroes every other row's head.  Every
    row keeps its item-local suffix positions.  Rounds are grouped by order
    index, so one prefill serves all orders of all items.
    """
    import torch

    if row_batch < 1:
        raise ValueError("row_batch must be positive")
    items = len(heads)
    if not (items == len(suffix_lists) == len(orders_lists)):
        raise ValueError("heads, suffix lists and order lists must align")
    if items < 1:
        raise ValueError("batched shared prefix needs at least one item")
    for suffixes, orders in zip(suffix_lists, orders_lists):
        if not orders:
            raise ValueError("every item needs at least one order")
        k = len(suffixes)
        for order in orders:
            if sorted(int(x) for x in order) != list(range(k)):
                raise ValueError("order is not a permutation of the candidates")
    for head, suffixes in zip(heads, suffix_lists):
        width = max(len(value) for value in suffixes) if suffixes else 0
        if len(head) + width > max_ctx:
            raise ValueError(
                f"prefix {len(head)} + suffix {width} exceeds limit {max_ctx}; refusing truncation"
            )
    cache, snapshot, lengths, head_width = begin_shared_prefix_batch(
        backbone, heads, pad_id=pad_id, device=device, grad=grad
    )
    rounds = max(len(orders) for orders in orders_lists)
    states_out: list[list[list[Any]]] = [
        [[None for _ in order] for order in orders] for orders in orders_lists
    ]
    suffix_forwards = 0
    candidate_tokens = 0
    attention_pairs = int(sum(length * (length + 1) // 2 for length in lengths))
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for round_index in range(rounds):
            rows: list[tuple[int, int, int, Sequence[int]]] = []
            for item, orders in enumerate(orders_lists):
                if round_index >= len(orders):
                    continue
                order = orders[round_index]
                for slot, natural in enumerate(order):
                    rows.append((item, round_index, slot, suffix_lists[item][int(natural)]))
            for start in range(0, len(rows), row_batch):
                chunk = rows[start : start + row_batch]
                _select_prefix_rows(
                    cache,
                    snapshot,
                    [item for item, _, _, _ in chunk],
                    device=device,
                )
                width = max(len(suffix) for _, _, _, suffix in chunk)
                count = len(chunk)
                input_ids = torch.full(
                    (count, width), pad_id, dtype=torch.long, device=device
                )
                mask = torch.zeros(
                    (count, head_width + width), dtype=torch.long, device=device
                )
                positions = torch.zeros(
                    (count, width), dtype=torch.long, device=device
                )
                last = torch.zeros(count, dtype=torch.long, device=device)
                for row, (item, _, _, suffix) in enumerate(chunk):
                    n = len(suffix)
                    input_ids[row, :n] = torch.tensor(
                        list(suffix), dtype=torch.long, device=device
                    )
                    mask[row, : lengths[item]] = 1
                    mask[row, head_width : head_width + n] = 1
                    positions[row, :n] = torch.arange(
                        lengths[item], lengths[item] + n, device=device
                    )
                    last[row] = n - 1
                output = backbone(
                    input_ids=input_ids,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                )
                hidden = output.last_hidden_state
                selected = hidden[torch.arange(count, device=device), last]
                for row, (item, order_index, slot, _) in enumerate(chunk):
                    states_out[item][order_index][slot] = selected[row]
                suffix_forwards += 1
                candidate_tokens += int(sum(len(suffix) for _, _, _, suffix in chunk))
                attention_pairs += int(
                    sum(
                        (lengths[item] + len(suffix))
                        * (lengths[item] + len(suffix) + 1)
                        // 2
                        - lengths[item] * (lengths[item] + 1) // 2
                        for item, _, _, suffix in chunk
                    )
                )
    states = [
        [torch.stack(order_states) for order_states in item_orders]
        for item_orders in states_out
    ]
    resources = [
        [
            _shared_resource(
                lengths[item],
                order,
                suffix_lists[item],
                first_order=order_index == 0,
                suffix_forwards=1,
                execution="batched",
            )
            for order_index, order in enumerate(orders)
        ]
        for item, orders in enumerate(orders_lists)
    ]
    combined = {
        "representation": SHARED_PREFIX_REPRESENTATION,
        "execution": "batched",
        "prefix_tokens": int(sum(lengths)),
        "candidate_tokens": int(candidate_tokens),
        "prefix_forwards": 1,
        "candidate_forwards": 0,
        "suffix_forwards": int(suffix_forwards),
        "processed_tokens": int(sum(lengths)) + int(candidate_tokens),
        "tokens": int(sum(lengths)) + int(candidate_tokens),
        "attention_pairs": int(attention_pairs),
        "items": items,
        "rounds": int(rounds),
        "row_batch": int(row_batch),
        "max_sequence_tokens": int(head_width + max(len(value) for suffixes in suffix_lists for value in suffixes)),
    }
    return states, resources, combined


def dense_batch_order_states(
    backbone: Any,
    heads: Sequence[Sequence[int]],
    suffix_lists: Sequence[Sequence[Sequence[int]]],
    orders_lists: Sequence[Sequence[Sequence[int]]],
    *,
    row_batch: int,
    pad_id: int,
    max_ctx: int,
    device: Any,
    grad: bool,
) -> tuple[list[list[Any]], list[list[dict[str, Any]]], dict[str, Any]]:
    """Dense matched control with rows from several items in one forward.

    Each row is an independent causal ``head + candidate`` sequence, exactly
    as in the per-item dense path, but rows are packed across items and orders
    so the control receives the same cross-item batching as the shared path.
    """
    import torch

    if row_batch < 1:
        raise ValueError("row_batch must be positive")
    items = len(heads)
    if not (items == len(suffix_lists) == len(orders_lists)):
        raise ValueError("heads, suffix lists and order lists must align")
    if items < 1:
        raise ValueError("batched dense needs at least one item")
    for head, suffixes, orders in zip(heads, suffix_lists, orders_lists):
        if not orders:
            raise ValueError("every item needs at least one order")
        k = len(suffixes)
        for order in orders:
            if sorted(int(x) for x in order) != list(range(k)):
                raise ValueError("order is not a permutation of the candidates")
        if len(head) + max(len(value) for value in suffixes) > max_ctx:
            raise ValueError(
                f"candidate needs {len(head) + max(len(value) for value in suffixes)} "
                f"tokens, limit {max_ctx}; refusing truncation"
            )
    rows: list[tuple[int, int, int, list[int]]] = []
    for item, (head, suffixes, orders) in enumerate(
        zip(heads, suffix_lists, orders_lists)
    ):
        for order_index, order in enumerate(orders):
            for slot, natural in enumerate(order):
                rows.append(
                    (item, order_index, slot, list(head) + list(suffixes[int(natural)]))
                )
    states_out: list[list[list[Any]]] = [
        [[None for _ in order] for order in orders] for orders in orders_lists
    ]
    forwards = 0
    processed = 0
    attention_pairs = 0
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for start in range(0, len(rows), row_batch):
            chunk = rows[start : start + row_batch]
            width = max(len(tokens) for _, _, _, tokens in chunk)
            count = len(chunk)
            input_ids = torch.full(
                (count, width), pad_id, dtype=torch.long, device=device
            )
            attention = torch.zeros((count, width), dtype=torch.long, device=device)
            positions = torch.zeros((count, width), dtype=torch.long, device=device)
            lengths = torch.zeros(count, dtype=torch.long, device=device)
            for row, (_, _, _, tokens) in enumerate(chunk):
                n = len(tokens)
                input_ids[row, :n] = torch.tensor(tokens, dtype=torch.long, device=device)
                attention[row, :n] = 1
                positions[row, :n] = torch.arange(n, device=device)
                lengths[row] = n
            output = backbone(
                input_ids=input_ids,
                attention_mask=attention,
                position_ids=positions,
            )
            hidden = output.last_hidden_state
            selected = hidden[torch.arange(count, device=device), lengths - 1]
            for row, (item, order_index, slot, _) in enumerate(chunk):
                states_out[item][order_index][slot] = selected[row]
            forwards += 1
            processed += int(sum(len(tokens) for _, _, _, tokens in chunk))
            attention_pairs += int(sum(len(tokens) * (len(tokens) + 1) // 2 for _, _, _, tokens in chunk))
    states = [
        [torch.stack(order_states) for order_states in item_orders]
        for item_orders in states_out
    ]
    resources: list[list[dict[str, Any]]] = []
    for item, (head, suffixes, orders) in enumerate(
        zip(heads, suffix_lists, orders_lists)
    ):
        item_resources = []
        for order in orders:
            k = len(order)
            candidate_tokens = int(sum(len(suffixes[int(natural)]) for natural in order))
            item_resources.append(
                {
                    "representation": DENSE_REPRESENTATION,
                    "execution": "batched",
                    "prefix_tokens": int(len(head) * k),
                    "candidate_tokens": candidate_tokens,
                    "prefix_forwards": k,
                    "candidate_forwards": int(math.ceil(k / row_batch)),
                    "suffix_forwards": 0,
                    "processed_tokens": int(len(head) * k) + candidate_tokens,
                    "tokens": int(len(head) * k) + candidate_tokens,
                    "attention_pairs": int(
                        sum(
                            (len(head) + len(suffixes[int(natural)]))
                            * (len(head) + len(suffixes[int(natural)]) + 1)
                            // 2
                            for natural in order
                        )
                    ),
                    "candidates": k,
                    "max_sequence_tokens": int(
                        len(head) + max(len(suffixes[int(natural)]) for natural in order)
                    ),
                }
            )
        resources.append(item_resources)
    combined = {
        "representation": DENSE_REPRESENTATION,
        "execution": "batched",
        "prefix_tokens": int(sum(len(head) * len(order) for head, orders in zip(heads, orders_lists) for order in orders)),
        "candidate_tokens": int(sum(entry["candidate_tokens"] for item in resources for entry in item)),
        "prefix_forwards": int(sum(len(order) for orders in orders_lists for order in orders)),
        "candidate_forwards": int(forwards),
        "suffix_forwards": 0,
        "processed_tokens": int(processed),
        "tokens": int(processed),
        "attention_pairs": int(attention_pairs),
        "items": items,
        "row_batch": int(row_batch),
    }
    return states, resources, combined


class CandidateLocalModel:
    """One candidate-local backbone and a shared scalar candidate head."""

    def __init__(
        self,
        arm: str,
        model_id: str,
        device: str,
        dtype: str,
        seed: int,
        *,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_layers: int = 8,
        candidate_batch: int = 8,
        gradient_checkpointing: bool = True,
        representation: str = REPRESENTATION,
        execution: str = "item",
        row_batch: int = 32,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if representation not in REPRESENTATIONS:
            raise ValueError(f"unknown representation {representation!r}")
        if execution not in EXECUTIONS:
            raise ValueError(f"unknown execution mode {execution!r}")
        if (
            representation == FUNCTIONAL_GDN_REPRESENTATION
            and execution != "item"
        ):
            raise ValueError(
                "functional-GDN shared prefix currently supports item execution "
                "only; cross-item batched execution is not implemented"
            )
        if candidate_batch < 1:
            raise ValueError("candidate_batch must be positive")
        if row_batch < 1:
            raise ValueError("row_batch must be positive")
        self.arm = arm
        self.representation = representation
        self.execution = execution
        self.row_batch = int(row_batch)
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype_name = dtype
        self.dtype = getattr(torch, dtype)
        self.seed = seed
        self.candidate_batch = candidate_batch
        self.snapshot, self.revision = resolve_model_snapshot(model_id)
        self.model_config_sha256 = sha256_file(self.snapshot / "config.json")
        self.model_files = model_file_manifest(self.snapshot)
        self.causal, self.tok = load_causal_lm(
            str(self.snapshot), device=str(self.device), dtype=self.dtype, freeze=False
        )
        self.backbone = self.causal.model
        for parameter in self.causal.parameters():
            parameter.requires_grad_(False)
        self.max_ctx = int(self.causal.config.max_position_embeddings)
        layer_types = getattr(self.causal.config, "layer_types", None)
        hybrid = bool(layer_types) and any(
            "linear" in str(layer) for layer in layer_types
        )
        if representation == SHARED_PREFIX_REPRESENTATION and hybrid:
            raise ValueError(
                "native shared-prefix training requires a full-attention backbone; "
                "use the functional-GDN representation for this hybrid config"
            )
        if representation == FUNCTIONAL_GDN_REPRESENTATION and not hybrid:
            raise ValueError(
                "functional-GDN shared prefix requires linear-attention layers; "
                "use the native shared-prefix representation for full attention"
            )
        self.is_hybrid = hybrid
        if self.tok.padding_side != "right":
            self.tok.padding_side = "right"
        hidden = int(self.causal.config.hidden_size)
        # Construct the head before LoRA consumes random numbers.  Every arm
        # therefore starts from bit-identical head weights for a given seed.
        torch.manual_seed(seed)
        self.head = ScalarHead(hidden).to(device=self.device, dtype=torch.float32)
        self.head_initial_sha256 = state_digest(self.head.state_dict())
        self.lora_cfg: dict[str, Any] | None = None
        if arm == "lora":
            targets = ATTENTION_LORA_TARGETS
            if representation == FUNCTIONAL_GDN_REPRESENTATION:
                scoped_types = (
                    layer_types
                    if lora_layers is None
                    else layer_types[max(0, len(layer_types) - lora_layers) :]
                )
                # The LoRA guard requires every named target in the scoped layers.
                targets = tuple(
                    target
                    for target in FUNCTIONAL_GDN_LORA_TARGETS
                    if (
                        target in FUNCTIONAL_GDN_LINEAR_LORA_TARGETS
                        and "linear_attention" in scoped_types
                    )
                    or (target in ATTENTION_LORA_TARGETS and "full_attention" in scoped_types)
                )
            n_adapted = lora.inject_lora(
                self.backbone,
                targets=targets,
                rank=lora_rank,
                alpha=lora_alpha,
                last_n_layers=lora_layers,
            )
            self.lora_cfg = {
                "rank": lora_rank,
                "alpha": lora_alpha,
                "last_n_layers": lora_layers,
                "targets": list(targets),
                "n_adapted": n_adapted,
            }
        elif arm == "full":
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(True)
        # Qwen3 ties input and output embeddings.  Freezing only the LM-head
        # module would leave the shared weight trainable through the decoder.
        # Freeze by parameter identity on both sides and prove it before launch.
        self.shared_embedding_params = {
            id(parameter)
            for module in (
                self.causal.get_input_embeddings(),
                self.causal.get_output_embeddings(),
            )
            for parameter in module.parameters()
        }
        self.shared_embedding_tensors = list(
            {
                id(parameter): parameter
                for module in (
                    self.causal.get_input_embeddings(),
                    self.causal.get_output_embeddings(),
                )
                for parameter in module.parameters()
            }.values()
        )
        for parameter in self.shared_embedding_tensors:
            parameter.requires_grad_(False)
        self.shared_embedding_initial_sha256 = state_digest(
            {
                f"shared_embedding_{index}": parameter.detach().cpu()
                for index, parameter in enumerate(self.shared_embedding_tensors)
            }
        )
        if any(parameter.requires_grad for parameter in self.shared_embedding_tensors):
            raise RuntimeError("shared input/output embedding is still trainable")
        self.head_params = list(self.head.parameters())
        self.backbone_params = [
            parameter for parameter in self.backbone.parameters() if parameter.requires_grad
        ]
        self.trainable = self.head_params + self.backbone_params
        if not self.head_params or (arm != "frozen" and not self.backbone_params):
            raise RuntimeError(f"arm {arm} has no intended trainable parameters")
        leaked = [
            parameter
            for parameter in self.backbone_params
            if id(parameter) in self.shared_embedding_params
        ]
        if leaked:
            raise RuntimeError("shared embedding leaked into trainable backbone parameters")
        self.gradient_checkpointing_requested = bool(
            gradient_checkpointing and arm != "frozen"
        )
        self.gradient_checkpointing_disabled_reason: str | None = None
        self.gradient_checkpointing = self.gradient_checkpointing_requested
        if self.gradient_checkpointing and representation in SHARED_PREFIX_REPRESENTATIONS:
            # HF gradient checkpointing replaces use_cache with False, which
            # would break the shared prefix.  The 0.6B pilot does not need it.
            self.gradient_checkpointing = False
            self.gradient_checkpointing_disabled_reason = (
                "shared-prefix cache requires use_cache=True; HF gradient "
                "checkpointing disables the cache"
            )
        if self.gradient_checkpointing:
            self.causal.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.causal.enable_input_require_grads()
        self.output_embedding_params = sum(
            parameter.numel()
            for parameter in self.shared_embedding_tensors
        )
        self.set_mode(False)

    def assert_shared_embeddings_unchanged(self) -> None:
        current = state_digest(
            {
                f"shared_embedding_{index}": parameter.detach().cpu()
                for index, parameter in enumerate(self.shared_embedding_tensors)
            }
        )
        if current != self.shared_embedding_initial_sha256:
            raise RuntimeError("shared input/output embedding changed during the run")

    def set_mode(self, train: bool) -> None:
        self.causal.eval()
        self.head.train(train)
        if train and self.arm != "frozen":
            self.backbone.train()
        else:
            self.backbone.eval()

    def _head_scores(self, states: torch.Tensor, order: Sequence[int]) -> torch.Tensor:
        """Apply the scalar head and remap display slots to natural order."""
        valid = torch.ones(
            (1, states.shape[0]), dtype=torch.bool, device=states.device
        )
        display = self.head(states.unsqueeze(0).float(), valid)[0]
        natural: list[torch.Tensor | None] = [None] * len(order)
        for slot, candidate in enumerate(order):
            natural[int(candidate)] = display[slot]
        if any(value is None for value in natural):
            raise RuntimeError("candidate remapping left a missing score")
        return torch.stack(natural).float()  # type: ignore[arg-type]

    def candidate_states(
        self, item: dict[str, Any], order: Sequence[int], *, grad: bool
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return candidate-end states in display order and actual token cost."""
        head_tokens, suffixes = encode_candidate_texts(self.tok, item)
        pad_id = _pad_token_id(self.tok)
        if self.representation == DENSE_REPRESENTATION:
            return dense_independent_states(
                self.backbone,
                head_tokens,
                suffixes,
                order,
                candidate_batch=self.candidate_batch,
                pad_id=pad_id,
                max_ctx=self.max_ctx,
                device=self.device,
                grad=grad,
            )
        if self.representation == FUNCTIONAL_GDN_REPRESENTATION:
            cache, prefix_len = begin_functional_gdn_prefix(
                self.backbone, head_tokens, device=self.device, grad=grad
            )
            return functional_gdn_states_from_cache(
                self.backbone,
                cache,
                suffixes,
                order,
                prefix_len,
                candidate_batch=self.candidate_batch,
                pad_id=pad_id,
                max_ctx=self.max_ctx,
                device=self.device,
                grad=grad,
            )
        cache, prefix_len = begin_shared_prefix(
            self.backbone, head_tokens, device=self.device, grad=grad
        )
        states, _, resource = shared_prefix_states_from_cache(
            self.backbone,
            cache,
            suffixes,
            order,
            prefix_len,
            candidate_batch=self.candidate_batch,
            pad_id=pad_id,
            max_ctx=self.max_ctx,
            device=self.device,
            grad=grad,
            cache_scaled=False,
        )
        return states, resource

    def scores_many(
        self, item: dict[str, Any], orders: Sequence[Sequence[int]], *, grad: bool
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        """Score several orders of one item under one representation.

        The shared-prefix path encodes the head once and reuses its cache for
        every order.  One backward after all orders of an item traverses the
        shared prefix graph once.
        """
        if not orders:
            raise ValueError("scoring needs at least one order")
        head_tokens, suffixes = encode_candidate_texts(self.tok, item)
        pad_id = _pad_token_id(self.tok)
        context = torch.enable_grad() if grad else torch.no_grad()
        with context:
            if self.representation == DENSE_REPRESENTATION:
                scores: list[torch.Tensor] = []
                resources: list[dict[str, Any]] = []
                for order in orders:
                    states, resource = dense_independent_states(
                        self.backbone,
                        head_tokens,
                        suffixes,
                        order,
                        candidate_batch=self.candidate_batch,
                        pad_id=pad_id,
                        max_ctx=self.max_ctx,
                        device=self.device,
                        grad=grad,
                    )
                    scores.append(self._head_scores(states, order))
                    resources.append(resource)
                return scores, resources
            order_states = (
                functional_gdn_order_states
                if self.representation == FUNCTIONAL_GDN_REPRESENTATION
                else shared_prefix_order_states
            )
            states_list, resources, _ = order_states(
                self.backbone,
                head_tokens,
                suffixes,
                orders,
                candidate_batch=self.candidate_batch,
                pad_id=pad_id,
                max_ctx=self.max_ctx,
                device=self.device,
                grad=grad,
            )
            scores = [
                self._head_scores(states, order)
                for states, order in zip(states_list, orders)
            ]
        return scores, resources

    def scores_batch_many(
        self,
        entries: Sequence[tuple[dict[str, Any], Sequence[Sequence[int]]]],
        *,
        grad: bool,
    ) -> list[tuple[list[torch.Tensor], list[dict[str, Any]]]]:
        """Score several items and their orders, batched across items.

        ``item`` execution delegates to the established per-item path.  The
        ``batched`` execution packs item heads and candidate rows into shared
        forwards while keeping every candidate and every item isolated.
        """
        if not entries:
            raise ValueError("batched scoring needs at least one entry")
        if self.execution == "item":
            return [
                self.scores_many(item, list(orders), grad=grad)
                for item, orders in entries
            ]
        encoded = [encode_candidate_texts(self.tok, item) for item, _ in entries]
        heads = [head for head, _ in encoded]
        suffix_lists = [suffixes for _, suffixes in encoded]
        orders_lists = [list(orders) for _, orders in entries]
        pad_id = _pad_token_id(self.tok)
        if self.representation == DENSE_REPRESENTATION:
            states_list, resources_list, _ = dense_batch_order_states(
                self.backbone,
                heads,
                suffix_lists,
                orders_lists,
                row_batch=self.row_batch,
                pad_id=pad_id,
                max_ctx=self.max_ctx,
                device=self.device,
                grad=grad,
            )
        elif self.representation == FUNCTIONAL_GDN_REPRESENTATION:
            raise RuntimeError(
                "functional-GDN cross-item batched execution is not implemented; "
                "use execution=item"
            )
        else:
            states_list, resources_list, _ = shared_prefix_batch_order_states(
                self.backbone,
                heads,
                suffix_lists,
                orders_lists,
                row_batch=self.row_batch,
                pad_id=pad_id,
                max_ctx=self.max_ctx,
                device=self.device,
                grad=grad,
            )
        results = []
        for states_orders, resources, (_, orders) in zip(
            states_list, resources_list, entries
        ):
            scores = [
                self._head_scores(states, order)
                for states, order in zip(states_orders, orders)
            ]
            results.append((scores, resources))
        return results

    def scores(
        self, item: dict[str, Any], order: Sequence[int], *, grad: bool
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return natural-order logits under this model's representation."""
        scores, resources = self.scores_many(item, [order], grad=grad)
        return scores[0], resources[0]

    def adaptation_state(self) -> dict[str, torch.Tensor]:
        if self.arm == "full":
            return {
                key: value.detach().cpu()
                for key, value in self.backbone.state_dict().items()
            }
        if self.arm == "lora":
            return {
                key: value.detach().cpu()
                for key, value in self.backbone.state_dict().items()
                if "lora_" in key
            }
        return {}

    def load_adaptation_state(self, state: dict[str, torch.Tensor]) -> None:
        current = self.backbone.state_dict()
        if self.arm == "full":
            expected = set(current)
        elif self.arm == "lora":
            expected = {key for key in current if "lora_" in key}
        else:
            expected = set()
        if set(state) != expected:
            raise ValueError(
                f"adaptation state keys mismatch for {self.arm}: "
                f"missing={sorted(expected - set(state))[:5]} "
                f"unexpected={sorted(set(state) - expected)[:5]}"
            )
        if state:
            self.backbone.load_state_dict(state, strict=self.arm == "full")

    def checkpoint_config(self) -> dict[str, Any]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "representation": self.representation,
            "execution": self.execution,
            "row_batch": self.row_batch,
            "arm": self.arm,
            "model_id": self.model_id,
            "model_revision": self.revision,
            "model_config_sha256": self.model_config_sha256,
            "model_file_manifest_sha256": self.model_files["manifest_sha256"],
            "model_weight_manifest_sha256": self.model_files["weight_manifest_sha256"],
            "model_files": self.model_files["files"],
            "dtype": self.dtype_name,
            "seed": self.seed,
            "head": "ScalarHead(Linear(hidden,1))",
            "head_initial_sha256": self.head_initial_sha256,
            "lora": self.lora_cfg,
            "gradient_checkpointing": self.gradient_checkpointing,
            "gradient_checkpointing_requested": self.gradient_checkpointing_requested,
            "gradient_checkpointing_disabled_reason": self.gradient_checkpointing_disabled_reason,
            "is_hybrid_backbone": self.is_hybrid,
            "output_embedding_params_frozen": self.output_embedding_params,
            "shared_embedding_parameter_ids": sorted(self.shared_embedding_params),
            "shared_embedding_initial_sha256": self.shared_embedding_initial_sha256,
        }


def save_checkpoint(
    model: CandidateLocalModel,
    path: Path,
    *,
    step: int,
    train_report: dict[str, Any],
    selection_report: dict[str, Any],
    selection_metrics: dict[str, Any],
    schedule_report: dict[str, Any],
) -> str:
    """Atomically save all parameters needed to reconstruct this arm."""
    model.assert_shared_embeddings_unchanged()
    shared_embedding_final_sha256 = state_digest(
        {
            f"shared_embedding_{index}": parameter.detach().cpu()
            for index, parameter in enumerate(model.shared_embedding_tensors)
        }
    )
    payload = {
        "format": "krino.candidate_local_tensors/v9",
        "config": {
            **model.checkpoint_config(),
            "step": step,
            "train_plan_sha256": train_report["sha256"],
            "train_role": train_report["role"],
            "train_subset": train_report,
            "selection_plan_sha256": selection_report["sha256"],
            "selection_role": selection_report["role"],
            "selection_subset": selection_report,
            "schedule_manifest_sha256": schedule_report["manifest_sha256"],
            "schedule_content_sha256": schedule_report["content_sha256"],
            "shared_embedding_final_sha256": shared_embedding_final_sha256,
            "scope": SCOPE,
        },
        "head": {key: value.detach().cpu() for key, value in model.head.state_dict().items()},
        "adaptation": model.adaptation_state(),
        "selection_metrics": selection_metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return sha256_file(path)


def load_checkpoint(
    path: Path,
    *,
    device: str,
    dtype: str | None = None,
    candidate_batch: int = 8,
) -> tuple[CandidateLocalModel, dict[str, Any]]:
    """Rebuild the exact architecture before loading any trained tensor."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "krino.candidate_local_tensors/v9":
        raise ValueError("unsupported checkpoint tensor format")
    config = payload["config"]
    if config.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported checkpoint schema")
    if config.get("implementation_sha256") != IMPLEMENTATION_SHA256:
        raise ValueError("checkpoint implementation hash mismatch")
    if config.get("representation") not in REPRESENTATIONS:
        raise ValueError("checkpoint representation mismatch")
    if dtype is not None and dtype != config["dtype"]:
        raise ValueError(
            f"eval dtype {dtype} differs from checkpoint dtype {config['dtype']}; "
            "refusing a precision-changing override"
        )
    model = CandidateLocalModel(
        config["arm"],
        config["model_id"],
        device,
        config["dtype"] if dtype is None else dtype,
        int(config["seed"]),
        lora_rank=(config.get("lora") or {}).get("rank", 16),
        lora_alpha=(config.get("lora") or {}).get("alpha", 32),
        lora_layers=(config.get("lora") or {}).get("last_n_layers", 8),
        candidate_batch=candidate_batch,
        gradient_checkpointing=bool(
            config.get("gradient_checkpointing_requested", config.get("gradient_checkpointing"))
        ),
        representation=str(config["representation"]),
        execution=str(config.get("execution", "item")),
        row_batch=int(config.get("row_batch", 32)),
    )
    if model.dtype_name != config["dtype"]:
        raise ValueError("constructed model dtype differs from checkpoint dtype")
    if model.model_config_sha256 != config["model_config_sha256"]:
        raise ValueError("model config hash mismatch")
    if model.model_files["manifest_sha256"] != config.get("model_file_manifest_sha256"):
        raise ValueError("model file manifest mismatch")
    if model.model_files["weight_manifest_sha256"] != config.get("model_weight_manifest_sha256"):
        raise ValueError("model weight manifest mismatch")
    if model.model_files["files"] != config.get("model_files"):
        raise ValueError("model file list or hashes mismatch")
    if model.revision != config["model_revision"]:
        raise ValueError(
            f"model revision mismatch: checkpoint {config['model_revision']}, live {model.revision}"
        )
    if model.head_initial_sha256 != config["head_initial_sha256"]:
        raise ValueError("head initialization mismatch")
    for field in ("schedule_manifest_sha256", "schedule_content_sha256", "shared_embedding_final_sha256"):
        if field not in config:
            raise ValueError(f"checkpoint missing required binding field {field}")
    if config["shared_embedding_final_sha256"] != config["shared_embedding_initial_sha256"]:
        raise ValueError("checkpoint shared embedding changed during training")
    model.load_adaptation_state(payload["adaptation"])
    model.head.load_state_dict(payload["head"], strict=True)
    model.assert_shared_embeddings_unchanged()
    model.set_mode(False)
    return model, payload


def build_optimizers(
    model: CandidateLocalModel,
    *,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    reserve_gib: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use separate LR groups but one logical update per training step."""
    if (
        not math.isfinite(head_lr)
        or not math.isfinite(backbone_lr)
        or not math.isfinite(weight_decay)
        or head_lr <= 0
        or backbone_lr <= 0
        or weight_decay < 0
    ):
        raise ValueError("optimizer hyperparameters must be finite; LRs positive and weight decay non-negative")
    optimizers: dict[str, Any] = {
        "head": torch.optim.AdamW(
            model.head_params, lr=head_lr, weight_decay=weight_decay
        )
    }
    report: dict[str, Any] = {
        "head_lr": head_lr,
        "backbone_lr": backbone_lr,
        "weight_decay": weight_decay,
        "head_parameters": sum(p.numel() for p in model.head_params),
        "backbone_parameters": sum(p.numel() for p in model.backbone_params),
        "output_embedding_params_frozen": model.output_embedding_params,
        "shared_embedding_initial_sha256": model.shared_embedding_initial_sha256,
    }
    if model.arm == "lora":
        optimizers["backbone"] = torch.optim.AdamW(
            model.backbone_params, lr=backbone_lr, weight_decay=weight_decay
        )
        report["backbone_optimizer"] = "AdamW(fragmented fp32 LoRA factors)"
    elif model.arm == "full":
        memory = preflight_master_memory(
            model.backbone_params, model.device, reserve_gib=reserve_gib
        )
        report["memory_preflight"] = memory
        if not memory["ok"]:
            raise MemoryError(f"full-backbone fp32-master preflight failed: {memory}")
        optimizers["backbone"] = FP32MasterAdamW(
            model.backbone_params, lr=backbone_lr, weight_decay=weight_decay
        )
        report["backbone_optimizer"] = "FP32MasterAdamW"
    else:
        report["backbone_optimizer"] = "frozen"
    return optimizers, report


def optimizer_step(
    model: CandidateLocalModel, optimizers: dict[str, Any], max_grad_norm: float
) -> float:
    """Clip once across head/backbone, then apply both LR groups."""
    backbone_optimizer = optimizers.get("backbone")
    if isinstance(backbone_optimizer, FP32MasterAdamW):
        backbone_optimizer.load_grads_from_model()
        gradient_params = list(backbone_optimizer.gradient_params) + list(model.head_params)
    else:
        gradient_params = list(model.trainable)
    norm = float(torch.nn.utils.clip_grad_norm_(gradient_params, max_grad_norm))
    if not math.isfinite(norm):
        raise FloatingPointError(f"non-finite gradient norm {norm}")
    optimizers["head"].step()
    if backbone_optimizer is not None:
        backbone_optimizer.step()
    optimizers["head"].zero_grad(set_to_none=True)
    if backbone_optimizer is not None:
        backbone_optimizer.zero_grad(set_to_none=True)
    return norm



def permutation_loss(
    score_list: Sequence[torch.Tensor], gold: int, lam: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CE plus generalized-JS consistency, with tensor-valued diagnostics."""
    logp = [torch.log_softmax(scores, -1) for scores in score_list]
    ce = -torch.stack([value[..., gold] for value in logp]).mean()
    if len(score_list) > 1 and lam > 0:
        probs = torch.stack([value.exp() for value in logp])
        mean = probs.mean(0)
        js = (
            (probs * (probs.clamp_min(1e-12).log() - mean.clamp_min(1e-12).log()))
            .sum(-1)
            .mean()
        )
    else:
        js = ce.new_zeros(())
    return ce + lam * js, ce, js


def score_orders(
    model: Any, item: dict[str, Any], orders: Sequence[Sequence[int]], *, grad: bool
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Score all training/eval orders, reusing one shared prefix when possible.

    Models without ``scores_many`` (small test doubles) keep the per-order
    ``scores`` contract.
    """
    many = getattr(model, "scores_many", None)
    if many is not None:
        return many(item, list(orders), grad=grad)
    results = [model.scores(item, order, grad=grad) for order in orders]
    return [value for value, _ in results], [resource for _, resource in results]


def score_batch_entries(
    model: Any,
    entries: Sequence[tuple[dict[str, Any], Sequence[Sequence[int]]]],
    *,
    grad: bool,
) -> list[tuple[list[torch.Tensor], list[dict[str, Any]]]]:
    """Score several items/orders with batched execution when available."""
    many = getattr(model, "scores_batch_many", None)
    if many is not None:
        return many(entries, grad=grad)
    return [score_orders(model, item, orders, grad=grad) for item, orders in entries]


def selection_metrics(
    model: CandidateLocalModel,
    items: Sequence[dict[str, Any]],
    *,
    item_batch: int = 1,
) -> dict[str, Any]:
    """Canonical-order NLL on model_selection only; macro average over tasks."""
    model.set_mode(False)
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    wall = time.monotonic()
    tokens = 0
    step = max(1, int(item_batch))
    for start in range(0, len(items), step):
        group = list(items[start : start + step])
        entries = [
            (item, [list(range(len(item["texts"])))]) for item in group
        ]
        scored = score_batch_entries(model, entries, grad=False)
        for item, (score_list, resources) in zip(group, scored):
            scores = score_list[0]
            nll = float(
                F.cross_entropy(
                    scores.detach().float().unsqueeze(0),
                    torch.tensor([int(item["gold"])], device=scores.device),
                )
            )
            if not math.isfinite(nll):
                raise FloatingPointError(f"non-finite selection NLL for {item['id']}")
            bucket = totals[str(item["q_type"])]
            bucket[0] += nll
            bucket[1] += 1
            tokens += int(resources[0]["tokens"])
    per_type = {
        q_type: {"nll": values[0] / values[1], "n": values[1]}
        for q_type, values in sorted(totals.items())
    }
    if not per_type:
        raise ValueError("no selection items")
    return {
        "selection_objective": "unweighted macro mean of per-type canonical NLL",
        "macro_nll": sum(value["nll"] for value in per_type.values()) / len(per_type),
        "per_type": per_type,
        "n": sum(value["n"] for value in per_type.values()),
        "tokens": tokens,
        "wall_s": time.monotonic() - wall,
    }


def checkpoint_run_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Return the fields that must be identical across one training run."""
    fields = (
        "implementation_sha256",
        "representation",
        "arm",
        "seed",
        "model_id",
        "model_revision",
        "model_config_sha256",
        "model_file_manifest_sha256",
        "model_weight_manifest_sha256",
        "model_files",
        "dtype",
        "head_initial_sha256",
        "lora",
        "train_subset",
        "selection_subset",
        "schedule_manifest_sha256",
        "schedule_content_sha256",
        "shared_embedding_initial_sha256",
    )
    missing = [field for field in fields if field not in config]
    if missing:
        raise ValueError(f"checkpoint missing run identity fields: {missing}")
    return {field: config[field] for field in fields}


def validate_selection_history(
    history: Sequence[dict[str, Any]],
    *,
    expected_steps: Sequence[int] | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate every selection record against its checkpoint payload."""
    if not history:
        raise ValueError("no selection history")
    steps = [int(record.get("step", -1)) for record in history]
    if len(set(steps)) != len(steps):
        raise ValueError("selection history contains duplicate steps")
    if steps != sorted(steps):
        raise ValueError("selection history steps are not ordered")
    if steps[0] != 0:
        raise ValueError("selection history must start at step zero")
    if expected_steps is not None and steps != list(expected_steps):
        raise ValueError(
            f"selection history steps {steps} do not match expected {list(expected_steps)}"
        )
    validated = []
    for record in history:
        step = int(record["step"])
        macro_nll = float((record.get("metrics") or {}).get("macro_nll", float("nan")))
        if not math.isfinite(macro_nll):
            raise ValueError(f"non-finite selection macro NLL at step {step}")
        path = Path(record.get("path", ""))
        if not path.is_file():
            raise ValueError(f"selection checkpoint missing at step {step}: {path}")
        actual_sha = sha256_file(path)
        if record.get("sha256") != actual_sha:
            raise ValueError(f"selection checkpoint hash mismatch at step {step}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != "krino.candidate_local_tensors/v9":
            raise ValueError(f"unsupported selection checkpoint format at step {step}")
        config = payload.get("config") or {}
        identity = checkpoint_run_identity(config)
        if expected_identity is not None and identity != expected_identity:
            raise ValueError(f"selection checkpoint run identity mismatch at step {step}")
        if int(config.get("step", -1)) != step:
            raise ValueError(f"selection checkpoint step mismatch at step {step}")
        embedded = (payload.get("selection_metrics") or {}).get("macro_nll")
        if embedded is None or not math.isfinite(float(embedded)):
            raise ValueError(f"non-finite embedded selection metric at step {step}")
        if float(embedded) != macro_nll:
            raise ValueError(f"selection metric differs from checkpoint payload at step {step}")
        if (payload.get("selection_metrics") or {}) != record.get("metrics"):
            raise ValueError(f"full selection metrics differ from checkpoint payload at step {step}")
        validated.append(record)
    return validated


def select_best_checkpoint(history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Minimum model-selection macro NLL; ties keep the earlier checkpoint."""
    if not history:
        raise ValueError("no selection history")
    for record in history:
        if not math.isfinite(float(record["metrics"]["macro_nll"])):
            raise ValueError("non-finite selection macro NLL")
    return min(history, key=lambda record: (float(record["metrics"]["macro_nll"]), int(record["step"])))


def _public_args(args: argparse.Namespace) -> dict[str, Any]:
    """Convert CLI values to JSON, excluding callables/private runtime state."""
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "func"
        and key not in {"resolved_recipe", "registry"}
        and not key.startswith("_")
    }


def _new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=float) + "\n")
    os.replace(temporary, path)


#: CLI option -> recipe field for explicit-override detection.  Only fields
#: that are recipe-overridable are listed; model identity is never a recipe.
RECIPE_CLI_FIELDS = {
    "--steps": "steps",
    "--batch-rows": "batch_rows",
    "--item-batch": "item_batch",
    "--n-perm": "n_perm",
    "--lam": "lam",
    "--head-lr": "head_lr",
    "--backbone-lr": "backbone_lr",
    "--weight-decay": "weight_decay",
    "--execution": "execution",
    "--candidate-batch": "candidate_batch",
    "--row-batch": "row_batch",
    "--stage-mode": "stage_mode",
    "--stage-warmup-steps": "stage_warmup_steps",
    "--stage-progressive-steps": "stage_progressive_steps",
    "--stage-progressive-blocks": "stage_progressive_blocks",
}


def explicit_recipe_fields(argv: Sequence[str]) -> frozenset[str]:
    """Return recipe fields explicitly present in a CLI argv.

    ``--flag value`` and ``--flag=value`` are both recognized.  This keeps
    "recipe plus explicitly supplied override" distinct from a default that
    happens to equal the certified baseline.
    """
    found: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        field = RECIPE_CLI_FIELDS.get(option)
        if field is not None:
            found.add(field)
    return frozenset(found)


def resolve_training_recipe(args: argparse.Namespace) -> recipe_lib.TrainingRecipe | None:
    """Resolve the optional recipe and apply it to ``args`` in place.

    No recipe flags at all preserves the legacy code path exactly.  When a
    named/file recipe or any recipe-overridable CLI flag is present, the
    selected recipe is resolved, explicit CLI flags override it, and every
    recipe field is written back to ``args`` before validation/model load.
    """
    name = getattr(args, "recipe", None)
    path = getattr(args, "recipe_file", None)
    explicit_fields = frozenset(getattr(args, "_recipe_explicit_fields", frozenset()))
    if not name and not path and not explicit_fields:
        return None
    overrides = {
        field: getattr(args, field)
        for field in explicit_fields
        if field in recipe_lib.OVERRIDABLE_FIELDS and hasattr(args, field)
    }
    recipe = recipe_lib.resolve_recipe(name=name, path=path, overrides=overrides)
    recipe_lib.validate_recipe_for_arm(recipe, str(getattr(args, "arm", "")))
    for field in recipe_lib.OVERRIDABLE_FIELDS:
        if hasattr(args, field):
            setattr(args, field, getattr(recipe, field))
    args.resolved_recipe = recipe
    return recipe


def validate_train_args(args: argparse.Namespace) -> None:
    """Refuse invalid or vacuous training configurations before model load."""
    if args.steps < 1 or args.batch_rows < 1 or args.n_perm < 1:
        raise ValueError("steps, batch_rows and n_perm must be positive")
    if int(getattr(args, "item_batch", 1)) < 1 or int(getattr(args, "row_batch", 32)) < 1:
        raise ValueError("item_batch and row_batch must be positive")
    if args.eval_every < 1:
        raise ValueError("eval_every must be positive")
    if args.max_grad_norm <= 0 or not math.isfinite(args.max_grad_norm):
        raise ValueError("max_grad_norm must be finite and positive")
    if args.lam < 0 or not math.isfinite(args.lam):
        raise ValueError("lam must be finite and non-negative")
    if args.max_wall_seconds <= 0 or not math.isfinite(args.max_wall_seconds):
        raise ValueError("max_wall_seconds must be finite and positive")
    recipe = getattr(args, "resolved_recipe", None)
    if recipe is not None:
        recipe_lib.validate_recipe_for_arm(recipe, args.arm)
        if recipe.execution != args.execution:
            raise ValueError("resolved recipe execution differs from train args")
    if (
        not math.isfinite(args.head_lr)
        or not math.isfinite(args.backbone_lr)
        or not math.isfinite(args.weight_decay)
        or args.head_lr <= 0
        or args.backbone_lr <= 0
        or args.weight_decay < 0
    ):
        raise ValueError("optimizer hyperparameters must be finite; LRs positive and weight decay non-negative")


def train_command(args: argparse.Namespace) -> int:
    started = time.monotonic()
    args.q_types = tuple(part.strip() for part in args.q_types.split(",") if part.strip())
    recipe = resolve_training_recipe(args)
    validate_train_args(args)
    out = args.outdir
    _new_output_dir(out)
    status = "running"
    failure: dict[str, Any] | None = None
    completed_steps = 0
    total_tokens = 0
    total_examples = 0
    try:
        train_items, train_report = load_plan(
            args.train_plan,
            args.train_plan_sha256,
            "train",
            per_type=args.train_per_type,
            subset_seed=args.seed,
            q_types=args.q_types,
        )
        selection_items, selection_report = load_plan(
            args.selection_plan,
            args.selection_plan_sha256,
            "model_selection",
            per_type=args.selection_per_type,
            subset_seed=args.seed,
            q_types=args.q_types,
        )
        full_train, _ = load_plan(args.train_plan, args.train_plan_sha256, "train")
        full_selection, _ = load_plan(
            args.selection_plan, args.selection_plan_sha256, "model_selection"
        )
        disjoint = audit_role_disjoint(
            {"train": full_train, "model_selection": full_selection}
        )
        choice_ks = _parse_ks(args.choice_train_ks, allow_native=True)
        schedule, schedule_report = build_training_schedule(
            train_items,
            steps=args.steps,
            batch_rows=args.batch_rows,
            n_perm=args.n_perm,
            seed=args.seed,
            choice_ks=choice_ks,
            distractors=args.train_distractors,
        )
        _write_json(out / "schedule_manifest.json", schedule_report["manifest"])
        model = CandidateLocalModel(
            args.arm,
            args.model,
            args.device,
            args.dtype,
            args.seed,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_layers=args.lora_layers,
            candidate_batch=args.candidate_batch,
            gradient_checkpointing=not args.no_gradient_checkpointing,
            representation=args.representation,
            execution=getattr(args, "execution", "item"),
            row_batch=getattr(args, "row_batch", 32),
        )
        optimizers, optimizer_report = build_optimizers(
            model,
            head_lr=args.head_lr,
            backbone_lr=args.backbone_lr,
            weight_decay=args.weight_decay,
            reserve_gib=args.optimizer_memory_reserve_gib,
        )
        stage_plan = (
            recipe_lib.build_stage_plan(recipe)
            if recipe is not None
            else ({"start_step": 1, "backbone": "all"},)
        )
        config = {
            "schema": "krino.candidate_local_train/v2",
            "status": "running",
            "scope": SCOPE,
            "production_training_corpus_accepted": False,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "arm": args.arm,
            "seed": args.seed,
            "code_commit": args.code_commit,
            "model": model.checkpoint_config(),
            "train_plan": train_report,
            "selection_plan": selection_report,
            "role_disjointness": disjoint,
            "schedule": {
                key: value for key, value in schedule_report.items() if key != "manifest"
            },
            "optimizer": optimizer_report,
            "recipe": recipe.to_dict() if recipe is not None else None,
            "stage_plan": list(stage_plan),
            "gradient_accumulation": {
                "effective_batch_rows": args.batch_rows,
                "microbatch_items": max(1, int(getattr(args, "item_batch", 1))),
                "microbatches_per_step": len(
                    recipe_lib.microbatch_slices(
                        args.batch_rows, max(1, int(getattr(args, "item_batch", 1)))
                    )
                ),
                "loss_normalization": (
                    "sum(item losses) / effective_batch_rows per microbatch"
                ),
                "equivalence": (
                    "accumulated gradient equals the full-step mean-loss gradient"
                ),
                "optimizer_steps": args.steps,
            },
            "args": _public_args(args),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json(out / "run_config.json", config)
        history: list[dict[str, Any]] = []
        stage_events: list[dict[str, Any]] = []

        def evaluate_and_save(step: int) -> None:
            model.assert_shared_embeddings_unchanged()
            metrics = selection_metrics(model, selection_items, item_batch=getattr(args, "item_batch", 1))
            path = out / "checkpoints" / f"step_{step:06d}.pt"
            digest = save_checkpoint(
                model,
                path,
                step=step,
                train_report=train_report,
                selection_report=selection_report,
                selection_metrics=metrics,
                schedule_report=schedule_report,
            )
            record = {
                "step": step,
                "metrics": metrics,
                "path": str(path),
                "sha256": digest,
            }
            history.append(record)
            print(
                json.dumps(
                    {
                        "selection_step": step,
                        "macro_nll": metrics["macro_nll"],
                        "checkpoint_sha256": digest,
                    }
                ),
                flush=True,
            )

        evaluate_and_save(0)
        log_path = out / "train_log.jsonl"
        model.set_mode(True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        current_stage = -1
        with log_path.open("w") as log:
            for step, examples in enumerate(schedule, start=1):
                step_start = time.monotonic()
                target_stage = recipe_lib.stage_index_for_step(stage_plan, step)
                if target_stage != current_stage:
                    current_stage = target_stage
                    trainable_backbone = recipe_lib.apply_stage(
                        model, str(stage_plan[target_stage]["backbone"])
                    )
                    event = {
                        "step": step,
                        "stage_index": target_stage,
                        "backbone": stage_plan[target_stage]["backbone"],
                        "trainable_backbone_parameters": trainable_backbone,
                        "trainable_head_parameters": int(
                            sum(p.numel() for p in model.head_params)
                        ),
                        "elapsed_s": time.monotonic() - started,
                    }
                    stage_events.append(event)
                    print(json.dumps({"stage_event": event}), flush=True)
                totals = {
                    "loss": 0.0,
                    "ce": 0.0,
                    "js": 0.0,
                    "correct": 0.0,
                    "tokens": 0,
                }
                micro = max(1, int(getattr(args, "item_batch", 1)))
                for start, stop in recipe_lib.microbatch_slices(len(examples), micro):
                    group = examples[start:stop]
                    entries = [(item, item["orders"]) for item in group]
                    scored = score_batch_entries(model, entries, grad=True)
                    group_loss = None
                    for item, (score_list, resources) in zip(group, scored):
                        for resource in resources:
                            totals["tokens"] += int(resource["tokens"])
                        loss, ce_value, js_value = permutation_loss(
                            score_list, int(item["gold"]), args.lam
                        )
                        if not math.isfinite(float(loss.detach())):
                            raise FloatingPointError(
                                f"non-finite loss at step {step}: {float(loss.detach())}"
                            )
                        group_loss = loss if group_loss is None else group_loss + loss
                        totals["loss"] += float(loss.detach())
                        totals["ce"] += float(ce_value.detach())
                        totals["js"] += float(js_value.detach())
                        totals["correct"] += float(
                            score_list[0].argmax().item() == int(item["gold"])
                        )
                    if group_loss is None:
                        raise RuntimeError("empty microbatch produced no loss")
                    # Sum of item losses times the microbatch share of the
                    # full step; accumulation equals the full-step mean loss.
                    scale = recipe_lib.accumulation_scale(len(group), len(examples))
                    (group_loss * scale).backward()
                grad_norm = optimizer_step(model, optimizers, args.max_grad_norm)
                model.assert_shared_embeddings_unchanged()
                completed_steps = step
                total_tokens += int(totals["tokens"])
                total_examples += len(examples)
                record = {
                    "step": step,
                    "stage_index": current_stage,
                    "backbone_stage": stage_plan[current_stage]["backbone"],
                    "loss": totals["loss"] / len(examples),
                    "ce": totals["ce"] / len(examples),
                    "js": totals["js"] / len(examples),
                    "accuracy_order0": totals["correct"] / len(examples),
                    "grad_norm": grad_norm,
                    "tokens": totals["tokens"],
                    "examples": len(examples),
                    "microbatches": len(
                        recipe_lib.microbatch_slices(len(examples), micro)
                    ),
                    "wall_s": time.monotonic() - step_start,
                    "elapsed_s": time.monotonic() - started,
                    "peak_gib": (
                        torch.cuda.max_memory_allocated() / (1 << 30)
                        if torch.cuda.is_available()
                        else None
                    ),
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
                if step % args.eval_every == 0 or step == args.steps:
                    evaluate_and_save(step)
                    model.set_mode(True)
                if time.monotonic() - started > args.max_wall_seconds:
                    raise TimeoutError(
                        f"wall cap {args.max_wall_seconds}s exceeded at step {step}"
                    )
        best = select_best_checkpoint(history)
        status = "completed"
        result = {
            **config,
            "status": status,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": time.monotonic() - started,
            "selection_history": history,
            "selected_checkpoint": best,
            "selection_split": "model_selection",
            "eval_split_used": False,
            "stage_events": stage_events,
            "actual_exposure": {
                "steps": completed_steps,
                "examples": total_examples,
                "tokens": total_tokens,
                "schedule_manifest_sha256": schedule_report["manifest_sha256"],
                "schedule_content_sha256": schedule_report["content_sha256"],
            },
            "peak_gib": (
                torch.cuda.max_memory_allocated() / (1 << 30)
                if torch.cuda.is_available()
                else None
            ),
        }
    except Exception as error:
        status = "incomplete_wall_cap" if isinstance(error, TimeoutError) else "failed"
        failure = {"type": type(error).__name__, "message": str(error)}
        result = {
            "schema": "krino.candidate_local_train/v2",
            "status": status,
            "scope": SCOPE,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "arm": args.arm,
            "seed": args.seed,
            "code_commit": args.code_commit,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": time.monotonic() - started,
            "completed_steps": completed_steps,
            "actual_exposure": {"examples": total_examples, "tokens": total_tokens},
            "failure": failure,
            "eval_split_used": False,
            "stage_events": locals().get("stage_events", []),
        }
        if "config" in locals():
            result["run_config"] = config
        if "history" in locals():
            result["selection_history"] = history
            if history:
                result["selected_checkpoint"] = select_best_checkpoint(history)
    result["train_result_sha256"] = canonical_digest(result)
    _write_json(out / "train_result.json", result)
    if "run_config.json" in {path.name for path in out.iterdir()}:
        config_path = out / "run_config.json"
        if config_path.exists():
            current = json.loads(config_path.read_text())
            current["status"] = status
            if failure is not None:
                current["failure"] = failure
            current["completed_steps"] = completed_steps
            _write_json(config_path, current)
    print(json.dumps({"status": status, "failure": failure}), flush=True)
    return 0 if status == "completed" else 2


def validate_eval_orders(value: str) -> list[str]:
    orders = [part.strip() for part in value.split(",") if part.strip()]
    if not orders or len(set(orders)) != len(orders) or any(
        order not in ("canonical", "reverse", "random") for order in orders
    ):
        raise ValueError("eval orders must be a unique subset of canonical,reverse,random")
    if "canonical" not in orders or "reverse" not in orders:
        raise ValueError("eval orders must include canonical and reverse")
    return orders


def validate_subset_identity(
    config: dict[str, Any],
    train_result: dict[str, Any],
    train_report: dict[str, Any],
    selection_report: dict[str, Any],
) -> None:
    """Require exact train/selection subset populations and row IDs."""
    run_config = train_result.get("run_config") or train_result
    for role, checkpoint_field, result_field, current in (
        ("train", "train_subset", "train_plan", train_report),
        ("model_selection", "selection_subset", "selection_plan", selection_report),
    ):
        checkpoint_subset = config.get(checkpoint_field)
        result_subset = run_config.get(result_field) or train_result.get(result_field)
        if not isinstance(checkpoint_subset, dict) or not isinstance(result_subset, dict):
            raise ValueError(f"missing {role} subset identity")
        for field in (
            "sha256",
            "role",
            "q_types",
            "subset_per_type",
            "subset_seed",
            "selected_rows",
            "selected_q_type",
            "selected_row_ids_sha256",
        ):
            if checkpoint_subset.get(field) != result_subset.get(field):
                raise ValueError(f"{role} subset {field} differs between checkpoint and train result")
            if checkpoint_subset.get(field) != current.get(field):
                raise ValueError(f"{role} subset {field} differs from eval invocation")


def expected_selection_steps(train_result: dict[str, Any]) -> list[int]:
    """Derive checkpoint steps from completed steps and eval_every."""
    exposure = train_result.get("actual_exposure") or {}
    completed = int(exposure.get("steps", -1))
    if completed < 0:
        raise ValueError("training result has no completed step count")
    args = train_result.get("args") or (train_result.get("run_config") or {}).get("args") or {}
    eval_every = int(args.get("eval_every", 0))
    requested_steps = int(args.get("steps", completed))
    if eval_every < 1 or requested_steps < 0 or completed > requested_steps:
        raise ValueError("invalid steps/eval_every in training result")
    steps = list(range(0, completed + 1, eval_every))
    if not steps or steps[-1] != completed:
        steps.append(completed)
    return steps


def validate_selected_checkpoint(
    checkpoint: Path,
    train_result_path: Path,
    train_result_sha256: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Recompute and require the exact val-selected best checkpoint identity."""
    train_result = json.loads(train_result_path.read_text())
    supplied_result_hash = _check_sha256(train_result_sha256, "train result SHA-256")
    actual_result_hash = sha256_file(train_result_path)
    if supplied_result_hash != actual_result_hash:
        raise ValueError("train result file hash mismatch")
    recorded_result_hash = train_result.get("train_result_sha256")
    payload_for_hash = {key: value for key, value in train_result.items() if key != "train_result_sha256"}
    if recorded_result_hash != canonical_digest(payload_for_hash):
        raise ValueError("train result canonical payload hash mismatch")
    if train_result.get("status") != "completed":
        raise ValueError("eval requires a completed training result")
    expected_steps = expected_selection_steps(train_result)
    expected_identity = checkpoint_run_identity(config)
    history = validate_selection_history(
        train_result.get("selection_history") or [],
        expected_steps=expected_steps,
        expected_identity=expected_identity,
    )
    best = select_best_checkpoint(history)
    selected = train_result.get("selected_checkpoint") or {}
    for field in ("path", "sha256", "step"):
        if selected.get(field) != best.get(field):
            raise ValueError(
                f"recorded selected_checkpoint.{field} is not the recomputed validation minimum"
            )
    if Path(best["path"]) != checkpoint:
        raise ValueError("eval checkpoint is not the recomputed val-selected best checkpoint")
    if best["sha256"] != sha256_file(checkpoint):
        raise ValueError("eval checkpoint hash differs from the selected checkpoint record")
    if int(best["step"]) != int(config.get("step", -2)):
        raise ValueError("eval checkpoint step differs from the selected step")
    if train_result.get("implementation_sha256") != IMPLEMENTATION_SHA256:
        raise ValueError("training result implementation hash mismatch")
    # Successful results keep model metadata at top level; the exception path
    # nests the run config.  Prefer the actual producer field in either shape.
    result_model = train_result.get("model") or (train_result.get("run_config") or {}).get("model") or {}
    for field in (
        "model_id",
        "model_revision",
        "model_config_sha256",
        "model_file_manifest_sha256",
        "model_weight_manifest_sha256",
        "model_files",
        "dtype",
        "head_initial_sha256",
    ):
        if result_model.get(field) != config.get(field):
            raise ValueError(f"training result model {field} differs from checkpoint")
    # Bind arm, seed and plan identity in both directions.
    for result_field, config_field in (
        ("arm", "arm"),
        ("seed", "seed"),
    ):
        if train_result.get(result_field) != config.get(config_field):
            raise ValueError(f"training result {result_field} differs from checkpoint")
    run_config = train_result.get("run_config") or train_result
    for field in ("arm", "seed"):
        if run_config.get(field) != config.get(field):
            raise ValueError(f"run_config {field} differs from checkpoint")
    run_train_plan = run_config.get("train_plan") or train_result.get("train_plan") or {}
    run_selection_plan = run_config.get("selection_plan") or train_result.get("selection_plan") or {}
    if config.get("train_plan_sha256") != run_train_plan.get("sha256"):
        raise ValueError("checkpoint train plan differs from training run config")
    if config.get("selection_plan_sha256") != run_selection_plan.get("sha256"):
        raise ValueError("checkpoint selection plan differs from training run config")
    schedule = train_result.get("actual_exposure") or {}
    for field in ("schedule_manifest_sha256", "schedule_content_sha256"):
        if config.get(field) != schedule.get(field):
            raise ValueError(f"checkpoint {field} differs from training result")
    return train_result


def eval_command(args: argparse.Namespace) -> int:
    started = time.monotonic()
    args.q_types = tuple(part.strip() for part in args.q_types.split(",") if part.strip())
    # Load the checkpoint first so its exact subset drives plan loading.
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, payload = load_checkpoint(
        args.checkpoint, device=args.device, dtype=args.dtype, candidate_batch=args.candidate_batch
    )
    config = payload["config"]
    run_peak_gib = (
        torch.cuda.max_memory_allocated() / (1 << 30)
        if torch.cuda.is_available()
        else 0.0
    )
    train_result = validate_selected_checkpoint(
        args.checkpoint, args.train_result, args.train_result_sha256, config
    )
    train_subset = config.get("train_subset") or {}
    selection_subset = config.get("selection_subset") or {}
    train_items, train_report = load_plan(
        args.train_plan,
        args.train_plan_sha256,
        "train",
        per_type=train_subset.get("subset_per_type"),
        subset_seed=int(train_subset.get("subset_seed", args.seed)),
        q_types=train_subset.get("q_types") if train_subset.get("q_types") != "all" else None,
    )
    selection_items, selection_report = load_plan(
        args.selection_plan,
        args.selection_plan_sha256,
        "model_selection",
        per_type=selection_subset.get("subset_per_type"),
        subset_seed=int(selection_subset.get("subset_seed", args.seed)),
        q_types=selection_subset.get("q_types") if selection_subset.get("q_types") != "all" else None,
    )
    eval_items, eval_report = load_plan(
        args.eval_plan,
        args.eval_plan_sha256,
        "eval",
        per_type=args.eval_per_type,
        subset_seed=args.seed,
        q_types=args.q_types,
    )
    full_train, _ = load_plan(args.train_plan, args.train_plan_sha256, "train")
    full_selection, _ = load_plan(args.selection_plan, args.selection_plan_sha256, "model_selection")
    full_eval, _ = load_plan(args.eval_plan, args.eval_plan_sha256, "eval")
    disjoint = audit_role_disjoint(
        {"train": full_train, "model_selection": full_selection, "eval": full_eval}
    )
    validate_subset_identity(config, train_result, train_report, selection_report)
    if config["train_plan_sha256"] != train_report["sha256"]:
        raise ValueError("checkpoint train-plan hash does not match the supplied train role")
    if config["selection_plan_sha256"] != selection_report["sha256"]:
        raise ValueError("checkpoint selection-plan hash does not match the supplied selection role")
    if int(config["seed"]) != int(args.seed):
        raise ValueError("eval seed does not match checkpoint training seed")
    choice_ks = _parse_ks(args.choice_eval_ks, allow_native=False)
    assert choice_ks is not None
    pool_provenance = args.eval_pool_provenance
    if pool_provenance != "synthetic_content_free":
        raise ValueError("eval distractors must be synthetic and content-free")
    pool = synthetic_distractor_pool(max(choice_ks))
    cells = build_eval_cells(
        eval_items,
        pool=pool,
        choice_ks=choice_ks,
        seed=args.seed,
        distractors=args.eval_distractors,
        pool_provenance=pool_provenance,
    )
    option_audits = [
        audit_option_disjoint(full_train, cells, label="train_to_eval_cells"),
        audit_option_disjoint(full_selection, cells, label="model_selection_to_eval_cells"),
    ]
    if torch.cuda.is_available():
        run_peak_gib = max(
            run_peak_gib, torch.cuda.max_memory_allocated() / (1 << 30)
        )
    out = args.outdir
    _new_output_dir(out)
    records: list[dict[str, Any]] = []
    raw_path = out / "predictions.jsonl"
    orders = validate_eval_orders(args.eval_orders)
    with raw_path.open("w") as raw:
        for index, item in enumerate(cells, start=1):
            item_start = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            k = len(item["texts"])
            order_map = {
                "canonical": list(range(k)),
                "reverse": list(reversed(range(k))),
            }
            random_order = list(range(k))
            random.Random(f"candidate-local:eval-order:{args.seed}:{item['id']}").shuffle(random_order)
            order_map["random"] = random_order
            score_map: dict[str, list[float]] = {}
            resource_map: dict[str, Any] = {}
            ordered_names = list(orders)
            score_list, resource_list = score_orders(
                model, item, [order_map[name] for name in ordered_names], grad=False
            )
            for name, scores, resource in zip(ordered_names, score_list, resource_list):
                values = [float(value) for value in scores.detach().cpu()]
                if len(values) != k or not all(math.isfinite(value) for value in values):
                    raise FloatingPointError(f"invalid scores for {item['id']} ({name})")
                score_map[name] = values
                resource_map[name] = resource
            canonical = score_map["canonical"]
            record = {
                "id": item["id"],
                "source_id": item["source_id"],
                "cell": item["cell"],
                "q_type": item["q_type"],
                "source": item["source"],
                "split": item["split"],
                "gold": int(item["gold"]),
                "k": k,
                "natural_k": int(item["natural_k"]),
                "construction": item["construction"],
                "distractor_mode": item["distractor_mode"],
                "distractor_pool_provenance": item["distractor_pool_provenance"],
                "source_indices": item["source_indices"],
                "scores": canonical,
                "scores_rev": score_map["reverse"],
                "scores_by_order": score_map,
                "predicted_by_order": {
                    name: max(range(k), key=lambda i: (values[i], -i))
                    for name, values in score_map.items()
                },
                "correct": int(max(range(k), key=lambda i: (canonical[i], -i)) == int(item["gold"])),
                "levels": osem.parse_score_levels(item["texts"]) if item["q_type"] == "score" else None,
                "resources": resource_map,
                "wall_s": time.monotonic() - item_start,
                "peak_gib": (
                    torch.cuda.max_memory_allocated() / (1 << 30)
                    if torch.cuda.is_available()
                    else None
                ),
            }
            if torch.cuda.is_available():
                run_peak_gib = max(run_peak_gib, float(record["peak_gib"]))
            raw.write(json.dumps(record) + "\n")
            raw.flush()
            records.append(record)
            if index % 25 == 0 or index == len(cells):
                print(json.dumps({"eval_item": index, "n_cells": len(cells), "cell": item["cell"]}), flush=True)
    metrics_by_cell = {}
    for cell in sorted({item["cell"] for item in cells}):
        cell_items = [item for item in cells if item["cell"] == cell]
        cell_records = [record for record in records if record["cell"] == cell]
        metrics_by_cell[cell] = summarize_evaluation(
            cell_records,
            {str(item["id"]): item for item in cell_items},
            scope=SCOPE,
            contract_version=osem.CONTRACT_VERSION,
        )
    result = {
        "schema": "krino.candidate_local_eval/v2",
        "implementation_sha256": IMPLEMENTATION_SHA256,
        "status": "completed",
        "scope": SCOPE,
        "production_training_corpus_accepted": False,
        "code_commit": args.code_commit,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_config": config,
        "train_plan": train_report,
        "selection_plan": selection_report,
        "eval_plan": eval_report,
        "role_disjointness": disjoint,
        "choice_eval_ks": list(choice_ks),
        "eval_distractors": args.eval_distractors,
        "eval_pool_provenance": pool_provenance,
        "option_overlap_audits": option_audits,
        "eval_orders": orders,
        "n_cells": len(cells),
        "metrics_by_cell": metrics_by_cell,
        "predictions_sha256": sha256_file(raw_path),
        "wall_s": time.monotonic() - started,
        "peak_gib": run_peak_gib if torch.cuda.is_available() else None,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "No pooled cross-task or cross-K acceptance metric; read metrics_by_cell.",
    }
    _write_json(out / "eval_result.json", result)
    print(json.dumps({"status": "completed", "n_cells": len(cells), "predictions_sha256": result["predictions_sha256"]}), flush=True)
    return 0


class _DenseReader:
    """Adapter for the existing dense marker-local reference extractor."""

    def __init__(self, model: CandidateLocalModel) -> None:
        self.model = model.causal
        self.backbone = model.backbone
        self.tok = model.tok
        self.device = model.device
        self.max_ctx = model.max_ctx

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def hidden(self, ids: torch.Tensor, attention_mask=None, position_ids=None) -> torch.Tensor:
        return self.backbone(
            input_ids=ids, attention_mask=attention_mask, position_ids=position_ids
        ).last_hidden_state


def _matched_dense_parity_states(
    model: CandidateLocalModel,
    item: dict[str, Any],
    order: Sequence[int],
) -> torch.Tensor:
    """Dense independent-causal control, without changing the model representation."""
    head_tokens, suffixes = encode_candidate_texts(model.tok, item)
    states, _ = dense_independent_states(
        model.backbone,
        head_tokens,
        suffixes,
        order,
        candidate_batch=model.candidate_batch,
        pad_id=_pad_token_id(model.tok),
        max_ctx=model.max_ctx,
        device=model.device,
        grad=False,
    )
    return states.float()


def _parity_case(
    model: CandidateLocalModel,
    reader: _DenseReader,
    item: dict[str, Any],
    tolerance: float,
) -> dict[str, Any]:
    """Compare dense and independent states, head logits, and top-1 decisions."""
    k = len(item["texts"])
    canonical = list(range(k))
    reverse = list(reversed(range(k)))
    if getattr(model, "representation", REPRESENTATION) == FUNCTIONAL_GDN_REPRESENTATION:
        # The marker-local all-candidate mask is not the matched GDN control:
        # its recurrent-state reduction differs even when every row is isolated.
        dense = _matched_dense_parity_states(model, item, canonical)
        dense_reverse = _matched_dense_parity_states(model, item, reverse)
        reference_name = "matched_dense_independent_causal_v2"
    else:
        layout = ml.layout_marker_local(
            item["state"], item["instr"], item["texts"], lh.stable_ids(k), canonical
        )
        reverse_layout = ml.layout_marker_local(
            item["state"], item["instr"], item["texts"], lh.stable_ids(k), reverse
        )
        dense = ml.candidate_states(lp, reader, layout).float()
        dense_reverse = ml.candidate_states(lp, reader, reverse_layout).float()
        reference_name = "marker_local_dense_reference"
    independent, resource = model.candidate_states(item, canonical, grad=False)
    reverse_states, _ = model.candidate_states(item, reverse, grad=False)
    independent = independent.float()
    natural_reverse = torch.empty_like(reverse_states)
    natural_dense_reverse = torch.empty_like(dense_reverse)
    for slot, candidate in enumerate(reverse):
        natural_reverse[candidate] = reverse_states[slot]
        natural_dense_reverse[candidate] = dense_reverse[slot]
    natural_reverse = natural_reverse.float()
    natural_dense_reverse = natural_dense_reverse.float()
    valid = torch.ones((1, k), dtype=torch.bool, device=model.device)
    with torch.no_grad():
        dense_logits = model.head(dense.unsqueeze(0).float(), valid)[0]
        independent_logits = model.head(independent.unsqueeze(0).float(), valid)[0]
        reverse_logits = model.head(natural_reverse.unsqueeze(0).float(), valid)[0]
        dense_reverse_logits = model.head(natural_dense_reverse.unsqueeze(0).float(), valid)[0]
    logit_diff = float((dense_logits - independent_logits).abs().max())
    order_logit_diff = float((independent_logits - reverse_logits).abs().max())
    reverse_reference_logit_diff = float((dense_logits - dense_reverse_logits).abs().max())
    dense_prediction = int(dense_logits.argmax())
    independent_prediction = int(independent_logits.argmax())
    reverse_prediction = int(reverse_logits.argmax())
    dense_reverse_prediction = int(dense_reverse_logits.argmax())
    representation_flips = int(dense_prediction != independent_prediction)
    order_flips = int(independent_prediction != reverse_prediction)
    reference_order_flips = int(dense_prediction != dense_reverse_prediction)
    state_diff = float((dense - independent).abs().max())
    order_state_diff = float((independent - natural_reverse).abs().max())
    reverse_reference_state_diff = float((dense - natural_dense_reverse).abs().max())
    passed = (
        state_diff <= tolerance
        and order_state_diff <= tolerance
        and reverse_reference_state_diff <= tolerance
        and logit_diff <= tolerance
        and order_logit_diff <= tolerance
        and reverse_reference_logit_diff <= tolerance
        and representation_flips == 0
        and order_flips == 0
        and reference_order_flips == 0
    )
    return {
        "id": item["id"],
        "reference": reference_name,
        "q_type": item["q_type"],
        "k": k,
        "status": "PASS" if passed else "FAIL",
        "max_abs_diff": state_diff,
        "order_max_abs_diff": order_state_diff,
        "reverse_reference_max_abs_diff": reverse_reference_state_diff,
        "logit_max_abs_diff": logit_diff,
        "order_logit_max_abs_diff": order_logit_diff,
        "reverse_reference_logit_max_abs_diff": reverse_reference_logit_diff,
        "dense_prediction": dense_prediction,
        "independent_prediction": independent_prediction,
        "reverse_prediction": reverse_prediction,
        "dense_reverse_prediction": dense_reverse_prediction,
        "prediction_identity": dense_prediction == independent_prediction == reverse_prediction == dense_reverse_prediction,
        "representation_flips": representation_flips,
        "order_flips": order_flips,
        "reference_order_flips": reference_order_flips,
        "resources": resource,
    }


def parity_command(args: argparse.Namespace) -> int:
    if args.items < 1:
        raise ValueError("parity requires at least one item per task; vacuous PASS is forbidden")
    if args.dtype != "float32":
        raise ValueError("launch parity must use float32; bf16 is diagnostic only")
    representation = getattr(args, "representation", REPRESENTATION)
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown parity representation {representation!r}")
    if representation == FUNCTIONAL_GDN_REPRESENTATION and args.tolerance is None:
        raise ValueError(
            "functional-GDN parity requires an explicit --tolerance; "
            "record the pre-registered state/score gate before launch"
        )
    tolerance = args.tolerance if args.tolerance is not None else 1e-3
    if tolerance <= 0 or tolerance > 1e-3:
        raise ValueError("launch parity tolerance must be in (0, 0.001]")
    args.parity_ks = _parse_ks(args.parity_ks, allow_native=False)
    assert args.parity_ks is not None
    items, report = load_plan(
        args.plan, args.plan_sha256, args.role, per_type=args.per_type, subset_seed=args.seed
    )
    model = CandidateLocalModel(
        "frozen", args.model, args.device, args.dtype, args.seed,
        candidate_batch=args.candidate_batch, gradient_checkpointing=False,
        representation=representation,
    )
    reader = _DenseReader(model)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_type[str(item["q_type"])].append(item)
    missing = {"noul", "choice", "score"} - set(by_type)
    if missing:
        raise ValueError(f"parity requires Noul, Choice and Score rows; missing {sorted(missing)}")
    cases: list[dict[str, Any]] = []
    for q_type in ("noul", "choice", "score"):
        for item in by_type[q_type][: args.items]:
            case = dict(item)
            case["parity_cell"] = f"{q_type}_native"
            cases.append(case)
    # Exercise the same high-K construction and candidate batching as eval.
    pool = synthetic_distractor_pool(max(args.parity_ks))
    for item in by_type["choice"][: args.items]:
        for target_k in args.parity_ks:
            case = resize_choice_item(
                item,
                target_k,
                pool,
                random.Random(f"parity:{args.seed}:{item['id']}:{target_k}"),
                "random",
                randomize_gold_slot=False,
            )
            case["parity_cell"] = f"choice_K{target_k}"
            cases.append(case)
    rows = [_parity_case(model, reader, item, tolerance) for item in cases]
    if not rows:
        raise ValueError("parity produced no rows; vacuous PASS is forbidden")
    covered_types = {row["q_type"] for row in rows}
    covered_ks = {int(row["k"]) for row in rows if row["q_type"] == "choice"}
    if covered_types != {"noul", "choice", "score"} or not set(args.parity_ks).issubset(covered_ks):
        raise ValueError("parity coverage is incomplete")
    passed = all(row["status"] == "PASS" for row in rows)
    result = {
        "schema": "krino.candidate_local_parity/v3",
        "status": "PASS" if passed else "FAIL",
        "implementation_sha256": IMPLEMENTATION_SHA256,
        "representation": representation,
        "reference": (
            "matched dense independent-causal states for functional GDN; "
            "marker-local dense reference otherwise; same ScalarHead logits and top-1 decisions"
        ),
        "model": model.checkpoint_config(),
        "plan": report,
        "dtype": args.dtype,
        "tolerance": tolerance,
        "n_rows": len(rows),
        "covered_types": sorted(covered_types),
        "covered_choice_ks": sorted(covered_ks),
        "max_abs_diff": max(row["max_abs_diff"] for row in rows),
        "max_order_abs_diff": max(row["order_max_abs_diff"] for row in rows),
        "max_reverse_reference_abs_diff": max(row["reverse_reference_max_abs_diff"] for row in rows),
        "max_logit_abs_diff": max(row["logit_max_abs_diff"] for row in rows),
        "max_order_logit_abs_diff": max(row["order_logit_max_abs_diff"] for row in rows),
        "max_reverse_reference_logit_abs_diff": max(row["reverse_reference_logit_max_abs_diff"] for row in rows),
        "all_prediction_identities": all(row["prediction_identity"] for row in rows),
        "representation_flips": sum(row["representation_flips"] for row in rows),
        "order_flips": sum(row["order_flips"] for row in rows),
        "reference_order_flips": sum(row["reference_order_flips"] for row in rows),
        "rows": rows,
        "note": "PASS requires every task, requested high-K shapes, fp32 state/logit tolerances, and identical top-1 predictions in canonical and reverse orders.",
    }
    _new_output_dir(args.outdir)
    _write_json(args.outdir / "parity.json", result)
    print(json.dumps({"status": result["status"], "n_rows": len(rows), "covered_types": result["covered_types"], "covered_choice_ks": result["covered_choice_ks"]}), flush=True)
    return 0 if passed else 2


def _control_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    items, _ = load_plan(
        args.plan, args.plan_sha256, args.role, per_type=args.per_type, subset_seed=args.seed
    )
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_type[str(item["q_type"])].append(item)
    missing = {"noul", "choice", "score"} - set(by_type)
    if missing:
        raise ValueError(f"control requires Noul, Choice and Score rows; missing {sorted(missing)}")
    cases: list[dict[str, Any]] = []
    for q_type in ("noul", "choice", "score"):
        for item in by_type[q_type][: args.items]:
            case = dict(item)
            case["control_cell"] = f"{q_type}_native"
            cases.append(case)
    ks = _parse_ks(args.control_ks, allow_native=False)
    assert ks is not None
    pool = synthetic_distractor_pool(max(ks))
    for item in by_type["choice"][: args.items]:
        for target_k in ks:
            case = resize_choice_item(
                item,
                target_k,
                pool,
                random.Random(f"control:{args.seed}:{item['id']}:{target_k}"),
                "random",
                randomize_gold_slot=False,
            )
            case["control_cell"] = f"choice_K{target_k}"
            cases.append(case)
    return cases


def _control_measure(
    model: CandidateLocalModel,
    item: dict[str, Any],
    *,
    repeats: int,
) -> dict[str, Any]:
    """Measure one representation on one item, then discard the graph."""
    k = len(item["texts"])
    canonical = list(range(k))
    reverse = list(reversed(range(k)))
    device = model.device
    # Warmup once so the timing excludes lazy kernel selection.
    with torch.no_grad():
        warm_states, _ = model.candidate_states(item, canonical, grad=False)
        warm_logits = model._head_scores(warm_states, canonical)
        del warm_states, warm_logits
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    wall: list[float] = []
    peak = 0.0
    states = None
    reverse_states = None
    logits = None
    resource = None
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.no_grad():
            states, resource = model.candidate_states(item, canonical, grad=False)
            logits = model._head_scores(states, canonical)
            reverse_states, _ = model.candidate_states(item, reverse, grad=False)
        wall.append(time.monotonic() - start)
        if torch.cuda.is_available():
            peak = max(peak, torch.cuda.max_memory_allocated() / (1 << 30))
    natural_reverse = torch.empty_like(reverse_states)
    for slot, candidate in enumerate(reverse):
        natural_reverse[candidate] = reverse_states[slot]
    # Determinism: the same representation must return the same states twice.
    with torch.no_grad():
        repeat_states, _ = model.candidate_states(item, canonical, grad=False)
    wall_sorted = sorted(wall)
    return {
        "states": states.detach().cpu().float(),
        "reverse_states": natural_reverse.detach().cpu().float(),
        "logits": logits.detach().cpu().float(),
        "resource": resource or {},
        "wall_s": wall_sorted[len(wall_sorted) // 2],
        "peak_gib": peak if torch.cuda.is_available() else None,
        "deterministic": bool(torch.equal(states, repeat_states)),
    }


def control_command(args: argparse.Namespace) -> int:
    """Measure dense and shared-prefix states without a bitwise gate.

    The two representations are separate forward paths; bf16 kernels need not
    produce identical states.  This command records the difference, the top-1
    identity, determinism, wall time and peak memory.  It never fails on a
    numerical difference.
    """
    if args.items < 1:
        raise ValueError("control requires at least one item per task")
    if args.repeats < 1:
        raise ValueError("control repeats must be positive")
    shared_representation = getattr(
        args, "representation", SHARED_PREFIX_REPRESENTATION
    )
    if shared_representation not in SHARED_PREFIX_REPRESENTATIONS:
        raise ValueError("control requires a shared-prefix representation")
    cases = _control_cases(args)
    out = args.outdir
    dense_model = CandidateLocalModel(
        "frozen",
        args.model,
        args.device,
        args.dtype,
        args.seed,
        candidate_batch=args.candidate_batch,
        gradient_checkpointing=False,
        representation=DENSE_REPRESENTATION,
    )
    dense_measures = [_control_measure(dense_model, case, repeats=args.repeats) for case in cases]
    del dense_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shared_model = CandidateLocalModel(
        "frozen",
        args.model,
        args.device,
        args.dtype,
        args.seed,
        candidate_batch=args.candidate_batch,
        gradient_checkpointing=False,
        representation=shared_representation,
    )
    shared_measures = [_control_measure(shared_model, case, repeats=args.repeats) for case in cases]
    shared_config = shared_model.checkpoint_config()
    del shared_model
    rows = []
    by_k: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for case, dense, shared in zip(cases, dense_measures, shared_measures):
        k = len(case["texts"])
        state_delta = (dense["states"] - shared["states"]).abs()
        logit_delta = (dense["logits"] - shared["logits"]).abs()
        dense_top = int(torch.argmax(dense["logits"]))
        shared_top = int(torch.argmax(shared["logits"]))
        dense_order = float((dense["states"] - dense["reverse_states"]).abs().max())
        shared_order = float((shared["states"] - shared["reverse_states"]).abs().max())
        row = {
            "id": case["id"],
            "source_id": case.get("source_id", case["id"]),
            "cell": case["control_cell"],
            "q_type": case["q_type"],
            "k": k,
            "gold": int(case["gold"]),
            "state_max_abs": float(state_delta.max()),
            "state_mean_abs": float(state_delta.mean()),
            "state_exact_rows": int((state_delta.max(dim=-1).values == 0).sum()),
            "logit_max_abs": float(logit_delta.max()),
            "dense_top1": dense_top,
            "shared_top1": shared_top,
            "top1_identity": dense_top == shared_top,
            "dense_order_state_max_abs": dense_order,
            "shared_order_state_max_abs": shared_order,
            "dense_deterministic": dense["deterministic"],
            "shared_deterministic": shared["deterministic"],
            "dense_wall_s": dense["wall_s"],
            "shared_wall_s": shared["wall_s"],
            "dense_peak_gib": dense["peak_gib"],
            "shared_peak_gib": shared["peak_gib"],
            "dense_resource": dense["resource"],
            "shared_resource": shared["resource"],
        }
        rows.append(row)
        for name, value in (
            ("dense_wall_s", dense["wall_s"]),
            ("shared_wall_s", shared["wall_s"]),
        ):
            by_k[k][name].append(float(value))
        for name, value in (
            ("dense_peak_gib", dense["peak_gib"]),
            ("shared_peak_gib", shared["peak_gib"]),
        ):
            if value is not None:
                by_k[k][name].append(float(value))
    summary = {
        str(k): {
            name: (sorted(values)[len(values) // 2] if values else None)
            for name, values in sorted(metrics.items())
        }
        for k, metrics in sorted(by_k.items())
    }
    result = {
        "schema": "krino.candidate_local_control/v1",
        "status": "DIAGNOSTIC",
        "bitwise_equivalence_gate": False,
        "implementation_sha256": IMPLEMENTATION_SHA256,
        "dtype": args.dtype,
        "representation": shared_representation,
        "model": shared_config,
        "cases": rows,
        "by_k": summary,
        "top1_identity_rows": sum(1 for row in rows if row["top1_identity"]),
        "rows": len(rows),
        "all_deterministic": all(
            row["dense_deterministic"] and row["shared_deterministic"] for row in rows
        ),
        "note": (
            "Diagnostic only. Dense and shared-prefix states need not be "
            "bitwise equal; the shared path is trained and evaluated on its "
            "own representation."
        ),
    }
    _new_output_dir(out)
    _write_json(out / "control.json", result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "rows": len(rows),
                "top1_identity_rows": result["top1_identity_rows"],
                "all_deterministic": result["all_deterministic"],
            }
        ),
        flush=True,
    )
    return 0


def _smoke_item(q_type: str, k: int) -> dict[str, Any]:
    if q_type == "noul":
        texts = ["no", "yes"]
        gold = 1
    elif q_type == "score":
        texts = [f"Level {index}: synthetic level {index}" for index in range(k)]
        gold = k - 1
    else:
        texts = [f"original candidate {index}" for index in range(k)]
        gold = k - 1
    return {
        "id": f"memory-{q_type}-K{k}",
        "state": "Synthetic memory preflight state.",
        "instr": "Select the correct candidate.",
        "texts": texts,
        "gold": gold,
        "q_type": q_type,
    }


def memory_smoke_schedule(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build one mixed task/K batch with the configured accumulation contract."""
    items = []
    for row in range(args.batch_rows):
        q_type = ("noul", "choice", "score")[row % 3]
        if q_type == "noul":
            k = 2
        elif q_type == "choice":
            k = args.smoke_k
        else:
            # Include a different high-K shape in the same retained batch.
            k = max(2, args.smoke_k // 2)
        item = _smoke_item(q_type, k)
        item["id"] = f"memory-mixed-{q_type}-K{k}-row{row}"
        n_perm = min(args.n_perm, math.factorial(k))
        item["orders"] = pb.training_orders(
            k, int(item["gold"]), row % k, n_perm,
            f"{args.seed}:memory-mixed:{q_type}:{row}",
        )
        if len(item["orders"]) != n_perm:
            raise ValueError("mixed memory smoke could not construct configured orders")
        items.append(item)
    return items


def _run_memory_batch(
    model: CandidateLocalModel,
    optimizers: dict[str, Any],
    items: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run one actual accumulated batch and return measured resources."""
    model.set_mode(True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    totals = {"loss": 0.0, "ce": 0.0, "js": 0.0, "tokens": 0, "forwards": 0}
    for item in items:
        score_list, resources = score_orders(model, item, item["orders"], grad=True)
        for resource in resources:
            totals["tokens"] += int(resource["tokens"])
            totals["forwards"] += int(
                resource.get("candidate_forwards", 0)
                + resource.get("suffix_forwards", 0)
            )
        loss, ce, js = permutation_loss(score_list, int(item["gold"]), args.lam)
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"non-finite memory smoke loss for {item['q_type']}")
        (loss / len(items)).backward()
        totals["loss"] += float(loss.detach())
        totals["ce"] += float(ce.detach())
        totals["js"] += float(js.detach())
    grad_norm = optimizer_step(model, optimizers, args.max_grad_norm)
    model.assert_shared_embeddings_unchanged()
    if not math.isfinite(grad_norm):
        raise FloatingPointError("non-finite memory smoke gradient")
    for key in ("loss", "ce", "js"):
        if not math.isfinite(totals[key]):
            raise FloatingPointError(f"non-finite memory smoke {key}")
    return {
        "status": "PASS",
        "batch_rows": len(items),
        "n_perm": args.n_perm,
        "lam": args.lam,
        "loss": totals["loss"] / len(items),
        "ce": totals["ce"] / len(items),
        "js": totals["js"] / len(items),
        "grad_norm": grad_norm,
        "peak_gib": torch.cuda.max_memory_allocated() / (1 << 30),
        "wall_s": time.monotonic() - started,
        "tokens": totals["tokens"],
        "candidate_forwards": totals["forwards"],
        "task_k": [{"q_type": item["q_type"], "k": len(item["texts"])} for item in items],
    }


def memory_command(args: argparse.Namespace) -> int:
    """Fail closed unless configured and mixed training batches fit."""
    if args.smoke_k < 2:
        raise ValueError("memory smoke K must be at least two")
    if args.dtype != "bfloat16":
        raise ValueError("launch memory smoke must use the configured bfloat16 path")
    if not torch.cuda.is_available():
        raise RuntimeError("launch memory smoke requires CUDA")
    validate_train_args(args)
    model = CandidateLocalModel(
        args.arm, args.model, args.device, args.dtype, args.seed,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_layers=args.lora_layers, candidate_batch=args.candidate_batch,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        representation=getattr(args, "representation", REPRESENTATION),
        execution=getattr(args, "execution", "item"),
        row_batch=getattr(args, "row_batch", 32),
    )
    optimizers, report = build_optimizers(
        model, head_lr=args.head_lr, backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay, reserve_gib=args.optimizer_memory_reserve_gib,
    )
    batches = []
    for q_type in ("noul", "choice", "score"):
        k = 2 if q_type == "noul" else args.smoke_k
        items = []
        for row in range(args.batch_rows):
            item = _smoke_item(q_type, k)
            item["id"] = f"memory-{q_type}-K{k}-row{row}"
            n_perm = min(args.n_perm, math.factorial(k))
            item["orders"] = pb.training_orders(
                k, int(item["gold"]), row % k, n_perm,
                f"{args.seed}:memory:{q_type}:{row}",
            )
            items.append(item)
        batches.append((q_type, items))
    batches.append(("mixed", memory_smoke_schedule(args)))
    records = []
    try:
        for label, items in batches:
            record = _run_memory_batch(model, optimizers, items, args)
            record["q_type"] = label
            record["k"] = sorted({len(item["texts"]) for item in items})
            records.append(record)
    except Exception as error:
        result = {
            "schema": "krino.candidate_local_memory/v4",
            "status": "FAIL",
            "failure": {"type": type(error).__name__, "message": str(error)},
            "arm": args.arm,
            "model": model.checkpoint_config(),
            "optimizer": report,
            "records": records,
        }
        _new_output_dir(args.outdir)
        _write_json(args.outdir / "memory.json", result)
        print(json.dumps({"status": "FAIL", "failure": result["failure"]}), flush=True)
        return 2
    result = {
        "schema": "krino.candidate_local_memory/v4",
        "status": "PASS",
        "arm": args.arm,
        "model": model.checkpoint_config(),
        "optimizer": report,
        "optimizer_classes": {key: type(value).__name__ for key, value in optimizers.items()},
        "records": records,
        "max_peak_gib": max(record["peak_gib"] for record in records),
        "note": "PASS covers per-task and mixed task/K scheduled batches with retained order graphs, JS accumulation, one optimizer step, finite metrics, and unchanged shared embeddings.",
    }
    _new_output_dir(args.outdir)
    _write_json(args.outdir / "memory.json", result)
    print(json.dumps({"status": "PASS", "arm": args.arm, "max_peak_gib": result["max_peak_gib"]}), flush=True)
    return 0


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-batch", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-layers", type=int, default=8)


def _add_optimizer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer-memory-reserve-gib", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--arm", choices=ARMS, required=True)
    train.add_argument(
        "--representation", choices=REPRESENTATIONS, default=REPRESENTATION
    )
    train.add_argument("--train-plan", type=Path, required=True)
    train.add_argument("--train-plan-sha256", required=True)
    train.add_argument("--selection-plan", type=Path, required=True)
    train.add_argument("--selection-plan-sha256", required=True)
    train.add_argument("--q-types", default="noul,choice,score", help="comma-separated task filter")
    train.add_argument("--train-per-type", type=int, default=None)
    train.add_argument("--selection-per-type", type=int, default=None)
    train.add_argument("--steps", type=int, default=12)
    train.add_argument("--batch-rows", type=int, default=4)
    train.add_argument("--n-perm", type=int, default=2)
    train.add_argument("--lam", type=float, default=0.5)
    train.add_argument("--choice-train-ks", default="native")
    train.add_argument("--train-distractors", choices=("random", "placeholder_lexicographic", "alternate"), default="alternate")
    train.add_argument("--eval-every", type=int, default=6)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--max-wall-seconds", type=float, default=1800)
    train.add_argument("--no-gradient-checkpointing", action="store_true")
    train.add_argument("--outdir", type=Path, required=True)
    train.add_argument("--code-commit", required=True)
    train.add_argument("--execution", choices=EXECUTIONS, default="item")
    train.add_argument("--item-batch", type=int, default=1)
    train.add_argument("--row-batch", type=int, default=32)
    train.add_argument(
        "--recipe",
        default=None,
        help=(
            "named training recipe (" + ", ".join(recipe_lib.known_recipe_names()) + "); "
            "default: certified baseline"
        ),
    )
    train.add_argument(
        "--recipe-file",
        type=Path,
        default=None,
        help="JSON recipe file; mutually exclusive with --recipe",
    )
    train.add_argument("--stage-mode", choices=recipe_lib.STAGE_MODES, default=None)
    train.add_argument("--stage-warmup-steps", type=int, default=None)
    train.add_argument("--stage-progressive-steps", type=int, default=None)
    train.add_argument("--stage-progressive-blocks", type=int, default=None)
    _add_model_args(train)
    _add_optimizer_args(train)
    train.set_defaults(func=train_command)

    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--train-result", type=Path, required=True)
    evaluate.add_argument("--train-result-sha256", required=True)
    evaluate.add_argument("--train-plan", type=Path, required=True)
    evaluate.add_argument("--train-plan-sha256", required=True)
    evaluate.add_argument("--selection-plan", type=Path, required=True)
    evaluate.add_argument("--selection-plan-sha256", required=True)
    evaluate.add_argument("--eval-plan", type=Path, required=True)
    evaluate.add_argument("--eval-plan-sha256", required=True)
    evaluate.add_argument("--q-types", default="noul,choice,score", help="comma-separated task filter")
    evaluate.add_argument("--eval-per-type", type=int, default=None)
    evaluate.add_argument("--choice-eval-ks", default="4,32,256")
    evaluate.add_argument("--eval-distractors", choices=("random", "placeholder_lexicographic"), default="random")
    evaluate.add_argument("--eval-pool-provenance", choices=("synthetic_content_free",), default="synthetic_content_free")
    evaluate.add_argument("--eval-orders", default="canonical,reverse,random")
    evaluate.add_argument("--outdir", type=Path, required=True)
    evaluate.add_argument("--code-commit", required=True)
    _add_model_args(evaluate)
    evaluate.set_defaults(func=eval_command, dtype=None)

    parity = sub.add_parser("parity")
    parity.add_argument("--plan", type=Path, required=True)
    parity.add_argument("--plan-sha256", required=True)
    parity.add_argument("--role", choices=("train", "model_selection", "eval"), required=True)
    parity.add_argument("--per-type", type=int, default=1)
    parity.add_argument("--items", type=int, default=2)
    parity.add_argument("--tolerance", type=float, default=None)
    parity.add_argument(
        "--representation", choices=REPRESENTATIONS, default=REPRESENTATION
    )
    parity.add_argument("--parity-ks", default="4,32,256")
    parity.add_argument("--outdir", type=Path, required=True)
    _add_model_args(parity)
    parity.set_defaults(func=parity_command)

    control = sub.add_parser("control")
    control.add_argument("--plan", type=Path, required=True)
    control.add_argument("--plan-sha256", required=True)
    control.add_argument("--role", choices=("train", "model_selection", "eval"), required=True)
    control.add_argument("--per-type", type=int, default=1)
    control.add_argument("--items", type=int, default=1)
    control.add_argument("--control-ks", default="4,32,256")
    control.add_argument("--repeats", type=int, default=3)
    control.add_argument(
        "--representation",
        choices=SHARED_PREFIX_REPRESENTATIONS,
        default=SHARED_PREFIX_REPRESENTATION,
    )
    control.add_argument("--outdir", type=Path, required=True)
    _add_model_args(control)
    control.set_defaults(func=control_command)

    memory = sub.add_parser("memory")
    memory.add_argument("--arm", choices=ARMS, required=True)
    memory.add_argument(
        "--representation", choices=REPRESENTATIONS, default=REPRESENTATION
    )
    memory.add_argument("--outdir", type=Path, required=True)
    memory.add_argument("--smoke-k", type=int, default=256)
    memory.add_argument("--batch-rows", type=int, default=4)
    memory.add_argument("--n-perm", type=int, default=2)
    memory.add_argument("--lam", type=float, default=0.5)
    memory.add_argument("--steps", type=int, default=1)
    memory.add_argument("--eval-every", type=int, default=1)
    memory.add_argument("--max-wall-seconds", type=float, default=1800)
    memory.add_argument("--max-grad-norm", type=float, default=1.0)
    memory.add_argument("--no-gradient-checkpointing", action="store_true")
    memory.add_argument("--execution", choices=EXECUTIONS, default="item")
    memory.add_argument("--item-batch", type=int, default=1)
    memory.add_argument("--row-batch", type=int, default=32)
    _add_model_args(memory)
    _add_optimizer_args(memory)
    memory.set_defaults(func=memory_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)
    args._recipe_explicit_fields = explicit_recipe_fields(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
