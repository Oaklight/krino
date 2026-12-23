"""Bounded matched frozen-backbone scalar-head comparison.

Only sanitized V2-exploratory train/val files are accepted. Three scalar heads
(candidate-local, causal-marker, and causal-tree) are fit for seeds 42 and 43
on train states for a fixed five epochs. Validation is final reporting only.
The frozen native pointwise baseline uses one unpadded forward per candidate.
Dense states and native scores are shared across seeds; no fast path is used.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

REPRESENTATIONS = ("marker_local", "marker_causal", "tree")
SEEDS = (42, 43)
ORDERS = ("canonical", "reverse", "random")
NATIVE = "native_pointwise"
TRAIN_EPOCHS = 5
SELECTION = "fixed_epochs_no_val_selection"
MODEL_REVISIONS = {
    "Qwen/Qwen3-Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    "Qwen/Qwen3-Reranker-4B": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
}

# The remote environment has an editable Krino install that can redirect imports
# to another checkout. Pin this runner's sibling code snapshot before any model
# import and reject editable finders. Callers must verify reported module paths.
CODE_ROOT = Path(
    os.environ.get("KRINO_CODE_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()
if not (CODE_ROOT / "model" / "scripts" / "lmhead_pilot.py").is_file():
    raise RuntimeError(f"repository code is missing: {CODE_ROOT}")
sys.path.insert(0, str(CODE_ROOT))
sys.meta_path[:] = [
    finder
    for finder in sys.meta_path
    if "editable" not in type(finder).__module__.lower()
]
for module_name in list(sys.modules):
    if module_name == "model" or module_name.startswith("model."):
        del sys.modules[module_name]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: str | Path, expected_split: str) -> list[dict[str, Any]]:
    """Read one physically separate, choice-only sanitized split file."""
    if expected_split not in ("train", "val"):
        raise ValueError("only train and val splits are permitted")
    rows = []
    with Path(path).open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise ValueError(f"wrong split at line {line_number}")
            if row.get("source") != "v3gen" or not str(row.get("id", "")).startswith(
                "v3gen-choice-"
            ):
                raise ValueError(f"non-choice exploratory row at line {line_number}")
            if type(row.get("gold")) is not int:
                raise ValueError(f"non-integral choice gold at line {line_number}")
            texts = row.get("texts")
            if (
                not isinstance(texts, list)
                or not texts
                or len(set(texts)) != len(texts)
            ):
                raise ValueError(f"invalid candidate list at line {line_number}")
            if not all(isinstance(text, str) and text.strip() for text in texts):
                raise ValueError(f"empty candidate at line {line_number}")
            if not 0 <= row["gold"] < len(texts):
                raise ValueError(f"gold out of range at line {line_number}")
            if not isinstance(row.get("state"), str) or not row["state"].strip():
                raise ValueError(f"empty state at line {line_number}")
            if not isinstance(row.get("instr"), str) or not row["instr"].strip():
                raise ValueError(f"empty instructions at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no {expected_split} rows")
    return rows


def arm_name(representation: str, seed: int) -> str:
    return f"{representation}_s{seed}"


def argmax_first(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def natural_scores(values: Sequence[float], d2n: Sequence[int]) -> list[float]:
    if len(values) != len(d2n) or sorted(d2n) != list(range(len(d2n))):
        raise ValueError("scores and display order are not aligned")
    output = [0.0] * len(values)
    for display, natural in enumerate(d2n):
        output[natural] = float(values[display])
    return output


def make_orders(k: int, seed: int | str) -> dict[str, list[int]]:
    candidates = {
        "canonical": list(range(k)),
        "reverse": list(reversed(range(k))),
    }
    random_order = list(range(k))
    random.Random(seed).shuffle(random_order)
    candidates["random"] = random_order
    unique = {}
    for name, order in candidates.items():
        if order not in unique.values():
            unique[name] = order
    if len(unique) < 2:
        raise ValueError("fewer than two unique orders; flip/TV is insufficient")
    return unique


def expand_row(
    row: dict[str, Any],
    target_k: int | None,
    distractors: str,
    pool: Sequence[str],
    rng: random.Random,
) -> tuple[list[str], int]:
    """Expand from the train pool without truncating or moving the gold."""
    from model.evaluation import position_bias as pb

    texts = list(row["texts"])
    gold = int(row["gold"])
    if target_k is None or len(texts) == target_k:
        return texts, gold
    if len(texts) > target_k:
        raise ValueError("refusing to truncate base candidates")
    local_pool = [text for text in pool if text not in texts]
    if distractors == "hard":
        return pb.build_hard_item(texts, gold, local_pool, target_k, 1)
    if distractors != "random":
        raise ValueError(distractors)
    return texts + rng.sample(local_pool, target_k - len(texts)), gold


def representation_states(
    lp: Any,
    reader: Any,
    row: dict[str, Any],
    texts: Sequence[str],
    d2n: Sequence[int],
    representation: str,
) -> Any:
    """Return dense states in display order for one representation."""
    from model.evaluation import lmhead_readout as lh
    from model.evaluation import marker_local as ml
    from model.evaluation.state_extraction import slot_hidden_states

    ids = lh.stable_ids(len(texts))
    if representation == "marker_local":
        layout = ml.layout_marker_local(row["state"], row["instr"], texts, ids, d2n)
        return ml.candidate_states(lp, reader, layout)
    if representation == "marker_causal":
        layout = lh.layout_marker_causal(row["state"], row["instr"], texts, ids, d2n)
        token_ids, spans = lp.tokenize_layout(reader, layout)
        return lp.forward_causal(
            reader, token_ids, [spans[i][1] - 1 for i in layout.slot_indices()]
        )
    if representation == "tree":
        layout = lh.layout_list_score(
            row["state"], row["instr"], texts, ids, d2n, "tree"
        )
        return slot_hidden_states(lp, reader, layout, "tree")
    raise ValueError(representation)


def native_pointwise_scores(
    reader: Any,
    row: dict[str, Any],
    texts: Sequence[str],
    d2n: Sequence[int],
) -> list[float]:
    """Return display-order independent P(yes), without truncation or padding."""
    import torch

    from model.evaluation import lmhead_readout as lh
    from model.src.reranker_prompt import PREFIX, SUFFIX, build_query_doc

    ids = lh.stable_ids(len(texts))
    prefix = reader.enc(PREFIX)
    suffix = reader.enc(SUFFIX)
    scores = []
    for natural in d2n:
        body = reader.enc(
            build_query_doc(
                row["state"], row["instr"], "choice", ids[natural], texts[natural]
            )
        )
        sequence = prefix + body + suffix
        lh.check_budget(len(sequence), reader.max_ctx, "native pointwise prompt")
        tensor = torch.tensor([sequence], device=reader.device)
        attention = torch.ones_like(tensor)
        positions = torch.arange(len(sequence), device=reader.device).unsqueeze(0)
        hidden = reader.hidden(
            tensor, attention_mask=attention, position_ids=positions
        )[:, -1]
        pair = reader.logit(hidden, [reader.no_nsp, reader.yes_nsp]).float()
        scores.append(float(torch.softmax(pair, dim=-1)[0, 1]))
    return scores


@torch.inference_mode()
def scalar_logits(head: Any, states: Any, device: str) -> Any:
    import torch

    valid = torch.ones(1, states.shape[0], dtype=torch.bool, device=device)
    return head(states.unsqueeze(0).float(), valid)[0]


def softmax(values: Sequence[float]) -> list[float]:
    top = max(values)
    exponentials = [math.exp(value - top) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def summarize_items(
    items: Sequence[dict[str, Any]], arms: Sequence[str]
) -> dict[str, Any]:
    """Compute per-item order-mean accuracy and unique-order flip/TV controls.

    Different items may have different unique order names when a sampled random
    order duplicates canonical or reverse. Every item contributes its own mean;
    pair counts are reported explicitly and native metrics remain structural.
    """
    if not items:
        raise ValueError("no items")
    metrics = {}
    for arm in arms:
        item_accuracies = []
        canonical_correct = 0
        per_order_correct = {order: 0 for order in ORDERS}
        per_order_counts = {order: 0 for order in ORDERS}
        item_flip_rates = []
        item_order_tvs = []
        pair_count = 0
        for item in items:
            order_names = [name for name in ORDERS if name in item["scores"]]
            if len(order_names) < 2:
                raise ValueError("fewer than two unique orders for item")
            gold = int(item["gold"])
            predictions = {}
            distributions = {}
            item_correct = []
            for order in order_names:
                scores = item["scores"][order][arm]
                if len(scores) != int(item["K"]):
                    raise ValueError("malformed score vector")
                predictions[order] = argmax_first(scores)
                distributions[order] = softmax(scores)
                correct = int(predictions[order] == gold)
                item_correct.append(correct)
                per_order_correct[order] += correct
                per_order_counts[order] += 1
            item_accuracies.append(sum(item_correct) / len(item_correct))
            canonical_correct += int(predictions["canonical"] == gold)
            item_flips = 0
            item_tv_sum = 0.0
            item_pair_count = 0
            for left_index, left in enumerate(order_names):
                for right in order_names[left_index + 1 :]:
                    item_pair_count += 1
                    pair_count += 1
                    item_flips += int(predictions[left] != predictions[right])
                    item_tv_sum += 0.5 * sum(
                        abs(a - b)
                        for a, b in zip(distributions[left], distributions[right])
                    )
            item_flip_rates.append(item_flips / item_pair_count)
            item_order_tvs.append(item_tv_sum / item_pair_count)
        n = len(items)
        metrics[arm] = {
            "n": n,
            "order_mean_accuracy": sum(item_accuracies) / n,
            "per_order_accuracy": {
                order: per_order_correct[order] / per_order_counts[order]
                for order in ORDERS
                if per_order_counts[order]
            },
            "items_with_order": {
                order: per_order_counts[order]
                for order in ORDERS
                if per_order_counts[order]
            },
            "canonical_accuracy_diagnostic": canonical_correct / n,
            "pair_count": pair_count,
            "flip_rate": sum(item_flip_rates) / n,
            "order_tv": sum(item_order_tvs) / n,
            "flip_rate_aggregation": "unweighted mean of per-item unique-order-pair flip rates",
            "order_tv_aggregation": "unweighted mean of per-item unique-order-pair TVs",
            "metric_caution": "native pointwise flip/TV are structural controls; expanded-K base options remain in front; order sets are unique per item",
        }
    for index, left in enumerate(arms):
        for right in arms[index + 1 :]:
            differences = []
            for item in items:
                order_names = [name for name in ORDERS if name in item["scores"]]
                left_mean = sum(
                    int(argmax_first(item["scores"][order][left]) == item["gold"])
                    for order in order_names
                ) / len(order_names)
                right_mean = sum(
                    int(argmax_first(item["scores"][order][right]) == item["gold"])
                    for order in order_names
                ) / len(order_names)
                differences.append(left_mean - right_mean)
            n = len(differences)
            rng = random.Random(f"bootstrap:{left}:{right}")
            bootstraps = sorted(
                sum(differences[rng.randrange(n)] for _ in range(n)) / n
                for _ in range(2000)
            )
            metrics[f"paired_{left}_minus_{right}"] = {
                "delta_order_mean_accuracy": sum(differences) / n,
                "ci95": [bootstraps[50], bootstraps[1949]],
                "n": n,
                "resamples": 2000,
            }
    return metrics


def fit_scalar_head(
    cache: dict[int, tuple[Any, Any]],
    hidden: int,
    seed: int,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[Any, list[dict[str, Any]]]:
    """Fit only a linear head on train states for exactly five epochs."""
    import torch
    import torch.nn.functional as F

    from model.src.isolated_scalar_head import ScalarHead

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = ScalarHead(hidden)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    history = []
    for epoch in range(1, TRAIN_EPOCHS + 1):
        head.train()
        loss_sum = 0.0
        seen = 0
        for states, gold in cache.values():
            indices = torch.randperm(states.shape[0], generator=generator)
            for start in range(0, states.shape[0], batch_size):
                selected = indices[start : start + batch_size]
                batch = states[selected].float()
                labels = gold[selected]
                valid = torch.ones(batch.shape[:2], dtype=torch.bool)
                loss = F.cross_entropy(head(batch, valid), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(labels)
                seen += len(labels)
        history.append(
            {"epoch": epoch, "train_nll": loss_sum / max(seen, 1), "train_rows": seen}
        )
    head.eval()
    return head, history


def sync(device: str) -> None:
    import torch

    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def timed_call(device: str, function: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    import torch

    sync(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    value = function()
    sync(device)
    sample = {"wall_ms": (time.perf_counter() - started) * 1000}
    if str(device).startswith("cuda"):
        sample["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        sample["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    return value, sample


def timing_summary(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    walls = [sample["wall_ms"] for sample in samples]
    output = {
        "wall_ms": {
            "p50": statistics.median(walls),
            "min": min(walls),
            "max": max(walls),
        }
    }
    for key in ("peak_allocated_gib", "peak_reserved_gib"):
        if key in samples[0]:
            output[key] = max(sample[key] for sample in samples)
    return output


def evaluate(
    lp: Any,
    reader: Any,
    heads: dict[tuple[str, int], Any],
    rows: Sequence[dict[str, Any]],
    pool: Sequence[str],
    ks: Sequence[str],
    distractors: str,
    device: str,
    timing_reps: int,
    limit: int,
    seeds: Sequence[int],
) -> dict[str, Any]:
    import torch

    selected = list(rows[:limit] if limit else rows)
    cells = {}
    for k_spec in ks:
        target_k = None if k_spec == "native" else int(k_spec)
        items = []
        native_checks = []
        for row_index, row in enumerate(selected):
            cell_seed = f"{row['id']}:{k_spec}:{distractors}"
            texts, gold = expand_row(
                row,
                target_k,
                distractors,
                pool,
                random.Random(f"distractors:{cell_seed}"),
            )
            # Native K has identical items under random/hard. Use the same
            # orders in both cells so their metrics are directly comparable.
            order_seed = (
                f"{row['id']}:{k_spec}:shared-native-orders"
                if target_k is None
                else f"orders:{cell_seed}"
            )
            orders = make_orders(len(texts), order_seed)
            scores = {order: {} for order in orders}
            for order, d2n in orders.items():
                for representation in REPRESENTATIONS:
                    states = representation_states(
                        lp, reader, row, texts, d2n, representation
                    )
                    for seed in seeds:
                        display = scalar_logits(
                            heads[(representation, seed)], states, device
                        ).tolist()
                        scores[order][arm_name(representation, seed)] = natural_scores(
                            display, d2n
                        )
            # Pointwise prompts have no list-order input. Compute independent
            # P(yes) once in natural order, normalize across candidates for the
            # choice distribution, and reuse by construction across orders/seeds.
            native_independent = native_pointwise_scores(
                reader, row, texts, list(range(len(texts)))
            )
            native_total = sum(native_independent)
            if native_total <= 0.0:
                raise RuntimeError("native P(yes) sum is not positive")
            native_natural = [value / native_total for value in native_independent]
            for order in orders:
                scores[order][NATIVE] = list(native_natural)
            native_checks.append(
                {
                    "id": row["id"],
                    "K": k_spec,
                    "construction": "pointwise order-invariant by prompt semantics",
                    "independent_p_yes_sha256": hashlib.sha256(
                        json.dumps(native_independent, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "normalized_sum": sum(native_natural),
                    "shared_across_orders_and_seeds": True,
                }
            )
            items.append(
                {
                    "id": row["id"],
                    "gold": gold,
                    "K": len(texts),
                    "texts": texts,
                    "base_texts": list(row["texts"]),
                    "base_gold": int(row["gold"]),
                    "source_content_sha256": hashlib.sha256(
                        json.dumps(
                            {
                                "id": row["id"],
                                "state": row["state"],
                                "instr": row["instr"],
                                "texts": row["texts"],
                                "gold": row["gold"],
                                "cluster": row.get("cluster"),
                                "source": row.get("source"),
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                    "distractors": distractors,
                    "distractor_pool_sha256": hashlib.sha256(
                        json.dumps(pool, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "added_texts": texts[len(row["texts"]) :],
                    "orders": orders,
                    "order_seed": order_seed,
                    "scores": scores,
                    "native_independent_p_yes": native_independent,
                }
            )
            print(
                f"{k_spec} {distractors} {row['id']} {len(items)}/{len(selected)}",
                flush=True,
            )
        metrics_by_seed = {}
        for seed in seeds:
            arms = [arm_name(rep, seed) for rep in REPRESENTATIONS] + [NATIVE]
            metrics_by_seed[str(seed)] = summarize_items(items, arms)
        timing = []
        if timing_reps:
            timing_row = selected[0]
            cell_seed = f"{timing_row['id']}:{k_spec}:{distractors}"
            timing_texts, timing_gold = expand_row(
                timing_row,
                target_k,
                distractors,
                pool,
                random.Random(f"distractors:{cell_seed}"),
            )
            d2n = list(range(len(timing_texts)))
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            for representation in REPRESENTATIONS:
                for seed in seeds:
                    samples = []
                    for _ in range(timing_reps + 1):

                        def call(
                            rep: str = representation, head_seed: int = seed
                        ) -> Any:
                            states = representation_states(
                                lp, reader, timing_row, timing_texts, d2n, rep
                            )
                            return scalar_logits(
                                heads[(rep, head_seed)], states, device
                            )

                        _, sample = timed_call(device, call)
                        samples.append(sample)
                    timing.append(
                        {
                            "arm": arm_name(representation, seed),
                            "K": len(timing_texts),
                            "item_id": timing_row["id"],
                            "gold": timing_gold,
                            "order": "canonical",
                            "repetitions": timing_reps,
                            "warmup_excluded": True,
                            "scope": "single-item microbenchmark, not cell throughput",
                            **timing_summary(samples[1:]),
                        }
                    )
            samples = []
            for _ in range(timing_reps + 1):
                _, sample = timed_call(
                    device,
                    lambda: native_pointwise_scores(
                        reader, timing_row, timing_texts, d2n
                    ),
                )
                samples.append(sample)
            timing.append(
                {
                    "arm": NATIVE,
                    "K": len(timing_texts),
                    "item_id": timing_row["id"],
                    "gold": timing_gold,
                    "order": "canonical",
                    "repetitions": timing_reps,
                    "warmup_excluded": True,
                    "shared_across_seeds": True,
                    "scope": "single-item microbenchmark, K sequential forwards; not cell throughput",
                    **timing_summary(samples[1:]),
                }
            )
        cells[k_spec] = {
            "metrics_by_seed": metrics_by_seed,
            "per_item": items,
            "native_order_checks": native_checks,
            "timing": timing,
            "train_pool_sha256": hashlib.sha256(
                json.dumps(pool, separators=(",", ":")).encode()
            ).hexdigest(),
            "train_pool": pool,
        }
    return cells


def load_heads(
    root: Path,
    seeds: Sequence[int],
    *,
    model: str,
    dtype: str,
    rows_sha256: str,
    device: str,
    model_revision: str,
    extraction_runner_sha256: Sequence[str],
) -> tuple[dict[tuple[str, int], Any], list[dict[str, Any]]]:
    import torch

    from model.src.isolated_scalar_head import ScalarHead

    heads = {}
    metadata = []
    hidden_sizes = set()
    cache_hashes = set()
    if len(extraction_runner_sha256) != len(REPRESENTATIONS):
        raise ValueError("one extraction runner hash is required per representation")
    for representation, extraction_runner in zip(
        REPRESENTATIONS, extraction_runner_sha256, strict=True
    ):
        for seed in seeds:
            path = root / representation / f"{representation}_s{seed}.pt"
            if not path.exists():
                path = root / f"heads_{representation}" / f"{representation}_s{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            expected = {
                "head": "scalar",
                "representation": representation,
                "seed": seed,
                "model": model,
                "dtype": dtype,
                "rows_sha256": rows_sha256,
                "model_revision": model_revision,
                "epochs": TRAIN_EPOCHS,
                "training_split": "train",
                "evaluation_split": "val",
                "selection": SELECTION,
                "runner_sha256": extraction_runner,
            }
            for key, value in expected.items():
                if checkpoint.get(key) != value:
                    raise ValueError(f"checkpoint {key} mismatch: {path}")
            hidden = int(checkpoint["hidden"])
            hidden_sizes.add(hidden)
            cache_hashes.add(checkpoint.get("cache_sha256"))
            head = ScalarHead(hidden)
            head.load_state_dict(checkpoint["state_dict"])
            head.to(device).eval()
            heads[(representation, seed)] = head
            metadata.append(
                {
                    "representation": representation,
                    "seed": seed,
                    "sha256": sha256_file(path),
                    "hidden": hidden,
                    "epochs": TRAIN_EPOCHS,
                    "selection": SELECTION,
                    "cache_sha256": checkpoint["cache_sha256"],
                    "extraction_runner_sha256": checkpoint["runner_sha256"],
                }
            )
    if len(hidden_sizes) != 1:
        raise ValueError("head hidden sizes differ")
    if len(cache_hashes) != 3 or None in cache_hashes:
        raise ValueError(
            "each representation must have one distinct verified cache hash"
        )
    return heads, metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("--rows", required=True)
    extract.add_argument("--model", default="Qwen/Qwen3-Reranker-4B")
    extract.add_argument("--device", default="cuda:0")
    extract.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    extract.add_argument("--representation", required=True, choices=REPRESENTATIONS)
    extract.add_argument("--out", required=True)
    extract.add_argument("--limit", type=int, default=0)
    extract.add_argument("--expected-rows-sha256")
    extract.add_argument("--expected-row-count", type=int)

    train = sub.add_parser("train")
    train.add_argument("--cache", required=True)
    train.add_argument("--representation", required=True, choices=REPRESENTATIONS)
    train.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS
    )
    train.add_argument("--out-dir", required=True)

    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--train-rows", required=True)
    eval_parser.add_argument("--val-rows", required=True)
    eval_parser.add_argument("--heads-dir", required=True)
    eval_parser.add_argument("--model", default="Qwen/Qwen3-Reranker-4B")
    eval_parser.add_argument("--device", default="cuda:0")
    eval_parser.add_argument(
        "--dtype", default="bfloat16", choices=["bfloat16", "float32"]
    )
    eval_parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS
    )
    eval_parser.add_argument("--ks", default="native,32,256")
    eval_parser.add_argument("--distractors", required=True, choices=["random", "hard"])
    eval_parser.add_argument("--out", required=True)
    eval_parser.add_argument("--timing-reps", type=int, default=3)
    eval_parser.add_argument("--limit", type=int, default=0)
    eval_parser.add_argument("--expected-train-sha256", required=True)
    eval_parser.add_argument("--expected-val-sha256", required=True)
    eval_parser.add_argument("--expected-runner-sha256", required=True)
    eval_parser.add_argument("--extraction-runner-sha256", nargs=3, required=True)
    args = parser.parse_args(argv)

    from model.scripts import lmhead_pilot as lp

    if args.command == "eval" and sha256_file(__file__) != args.expected_runner_sha256:
        raise ValueError("evaluation runner hash differs from registered runner")

    model_id = None
    if args.command in ("extract", "eval"):
        from huggingface_hub import snapshot_download

        model_id = args.model
        if model_id not in MODEL_REVISIONS:
            raise ValueError(f"unregistered model: {model_id}")
        model_path = snapshot_download(model_id, local_files_only=True)
        if Path(model_path).name != MODEL_REVISIONS[model_id]:
            raise ValueError(f"model revision mismatch: {Path(model_path).name}")
        args.model = model_path

    if args.command == "extract":
        import numpy as np

        rows = read_rows(args.rows, "train")
        if (
            args.expected_rows_sha256
            and sha256_file(args.rows) != args.expected_rows_sha256
        ):
            raise ValueError("extraction input hash mismatch")
        if args.expected_row_count is not None and len(rows) != args.expected_row_count:
            raise ValueError("extraction row count mismatch")
        if args.limit:
            rows = rows[: args.limit]
        if not Path(lp.__file__).is_relative_to(CODE_ROOT):
            raise RuntimeError(f"unpinned lmhead_pilot import: {lp.__file__}")
        reader = lp.Reader(args.model, args.device, None, args.dtype)
        if any(parameter.requires_grad for parameter in reader.model.parameters()):
            raise RuntimeError("backbone is not frozen")
        grouped: dict[int, list[tuple[str, Any, int]]] = {}
        for row in rows:
            d2n = list(range(len(row["texts"])))
            states = representation_states(
                lp, reader, row, row["texts"], d2n, args.representation
            )
            grouped.setdefault(len(row["texts"]), []).append(
                (row["id"], states.detach().cpu().float(), int(row["gold"]))
            )
            print(f"extracted {row['id']} {tuple(states.shape)}", flush=True)
        import torch

        arrays = {}
        for k, values in sorted(grouped.items()):
            arrays[f"states_K{k}"] = torch.stack([value[1] for value in values]).numpy()
            arrays[f"gold_K{k}"] = np.array(
                [value[2] for value in values], dtype=np.int64
            )
            arrays[f"ids_K{k}"] = np.array([value[0] for value in values])
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        cache_path = out / "train_states.npz"
        temporary = out / "train_states.npz.tmp"
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, cache_path)
        metadata = {
            "representation": args.representation,
            "model": model_id,
            "model_revision": MODEL_REVISIONS[model_id],
            "dtype": args.dtype,
            "rows_sha256": sha256_file(args.rows),
            "cache_sha256": sha256_file(cache_path),
            "split": "train",
            "rows": len(rows),
            "hidden": int(next(iter(grouped.values()))[0][1].shape[-1]),
            "runner_sha256": sha256_file(__file__),
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("DONE", out, flush=True)
        return 0

    if args.command == "train":
        import numpy as np
        import torch

        cache_path = Path(args.cache)
        metadata = json.loads((cache_path / "metadata.json").read_text())
        if (
            metadata["representation"] != args.representation
            or metadata["split"] != "train"
        ):
            raise ValueError("cache contract mismatch")
        if sha256_file(cache_path / "train_states.npz") != metadata["cache_sha256"]:
            raise ValueError("cache hash mismatch")
        if metadata.get("model") not in MODEL_REVISIONS:
            raise ValueError("cache model is not registered")
        if metadata.get("model_revision") != MODEL_REVISIONS[metadata["model"]]:
            raise ValueError("cache model revision mismatch")
        if metadata.get("runner_sha256") != sha256_file(__file__):
            raise ValueError("cache runner hash mismatch")
        cache = {}
        with np.load(cache_path / "train_states.npz", allow_pickle=False) as data:
            for key in data.files:
                if not key.startswith("states_K"):
                    continue
                k = int(key.removeprefix("states_K"))
                cache[k] = (
                    torch.from_numpy(data[key]),
                    torch.from_numpy(data[f"gold_K{k}"]).long(),
                )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            started = time.perf_counter()
            head, history = fit_scalar_head(cache, int(metadata["hidden"]), seed)
            payload = {
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in head.state_dict().items()
                },
                "head": "scalar",
                "hidden": int(metadata["hidden"]),
                "representation": args.representation,
                "model": metadata["model"],
                "model_revision": metadata["model_revision"],
                "dtype": metadata["dtype"],
                "rows_sha256": metadata["rows_sha256"],
                "cache_sha256": metadata["cache_sha256"],
                "runner_sha256": sha256_file(__file__),
                "seed": seed,
                "epochs": TRAIN_EPOCHS,
                "training_split": "train",
                "evaluation_split": "val",
                "selection": SELECTION,
                "optimizer": "AdamW",
                "lr": 1e-3,
                "weight_decay": 0.01,
                "batch": 64,
                "history": history,
                "wall_s": time.perf_counter() - started,
            }
            path = out_dir / f"{args.representation}_s{seed}.pt"
            temporary = path.with_suffix(".pt.tmp")
            torch.save(payload, temporary)
            os.replace(temporary, path)
            path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        key: value
                        for key, value in payload.items()
                        if key != "state_dict"
                    },
                    indent=2,
                )
                + "\n"
            )
            print("DONE", path, flush=True)
        return 0

    train_rows = read_rows(args.train_rows, "train")
    val_rows = read_rows(args.val_rows, "val")
    train_sha256 = sha256_file(args.train_rows)
    val_sha256 = sha256_file(args.val_rows)
    if (
        train_sha256 != args.expected_train_sha256
        or val_sha256 != args.expected_val_sha256
    ):
        raise ValueError(
            "evaluation input hash differs from registered sanitized inputs"
        )
    pool = sorted({text for row in train_rows for text in row["texts"] if text.strip()})
    if not Path(lp.__file__).is_relative_to(CODE_ROOT):
        raise RuntimeError(f"unpinned lmhead_pilot import: {lp.__file__}")
    reader = lp.Reader(args.model, args.device, None, args.dtype)
    if any(parameter.requires_grad for parameter in reader.model.parameters()):
        raise RuntimeError("backbone is not frozen")
    heads, head_metadata = load_heads(
        Path(args.heads_dir),
        args.seeds,
        model=model_id,
        dtype=args.dtype,
        rows_sha256=train_sha256,
        device=args.device,
        model_revision=MODEL_REVISIONS[model_id],
        extraction_runner_sha256=args.extraction_runner_sha256,
    )
    cells = evaluate(
        lp,
        reader,
        heads,
        val_rows,
        pool,
        args.ks.split(","),
        args.distractors,
        args.device,
        args.timing_reps,
        args.limit,
        args.seeds,
    )
    payload = {
        "meta": {
            "model": model_id,
            "model_revision": MODEL_REVISIONS[model_id],
            "dtype": args.dtype,
            "train_rows_sha256": train_sha256,
            "val_rows_sha256": val_sha256,
            "runner_sha256": sha256_file(__file__),
            "extraction_runner_sha256": dict(
                zip(REPRESENTATIONS, args.extraction_runner_sha256, strict=True)
            ),
            "split": "val",
            "artifact_role": "smoke" if args.limit else "final",
            "limit": args.limit,
            "n_items": len(val_rows[: args.limit] if args.limit else val_rows),
            "expected_final_rows": len(val_rows),
            "distractors": args.distractors,
            "seeds": args.seeds,
            "heads": head_metadata,
            "native_protocol": "one unpadded forward per candidate in natural order; independent P(yes) normalized across candidates; reused across orders and seeds by pointwise construction",
            "native_k_order_protocol": "identical order seed across random/hard for identical native-K items",
            "per_item_input_provenance": "texts, base_texts, base_gold, added_texts, actual orders, order seed, distractor mode, and train-pool hash",
            "timing_scope": "first validation row per K cell; warmup excluded",
            "scope": "V2-derived exploratory; val-only final metrics; no protected-data training",
        },
        "cells": cells,
    }
    out = Path(args.out)
    if args.limit and "smoke" not in out.name:
        raise ValueError("limited evaluation output filename must contain 'smoke'")
    if not args.limit and "smoke" in out.name:
        raise ValueError("full evaluation output filename must not contain 'smoke'")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, out)
    print("DONE", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
