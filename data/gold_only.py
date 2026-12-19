"""Gold-only training-row converter and matched-budget arm selection.

Reads the frozen canonical corpus and keeps every row whose label is a
verifiable gold or execution label, with no teacher required.  Teacher-tier
rows, invalid, duplicate, eval-overlapping and abstention-unsafe rows are
dropped, and each drop is counted under one reason.

Gate order is cluster-first: a cluster (``source``, ``group``) that touches the
held-out, abstention-eval or other protected population is removed whole before
any row-level dedup runs, so a row cannot survive because a sibling was the one
that matched.  Every row gets exactly one first-matching reason; ``reasons_any``
counts every reason that fires, so overlaps stay visible.

Nothing here edits a pinned plan, the canonical corpus or the held-out file.
The outputs are derived manifests keyed by sha256 of every input.

Usage::

    python -m data.gold_only build --canonical krino-canonical-234285.jsonl \\
        --heldout model/experiments/canonical/heldout_6400.json \\
        --abstention research/237-abstention-eval-selection.json \\
        --out OUT_DIR --seed 42 --budget-rows 4000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from data import provenance

SCHEMA_VERSION = 1

# First-matching reason order.  Cluster gates come before row-level dedup.
REASONS = (
    "malformed_record",
    "tier_teacher",
    "unverifiable_provenance",
    "abstention_unsafe",
    "invalid_label",
    "score_fractional",
    "score_pending_unified_extension",
    "cluster_protected",
    "not_train_split",
    "protected_id",
    "protected_content",
    "duplicate_id",
    "label_conflict",
    "duplicate_content",
)

SCORE_POLICIES = ("exclude", "integer_levels")

_WS = re.compile(r"\s+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_digest(ids: Iterable[str]) -> str:
    """sha256 of the sorted id list, one id per line."""
    return sha256_bytes("\n".join(sorted(ids)).encode())


def normalise_text(text: Any) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", str(text or ""))).strip().lower()


def question_of(rec: dict) -> dict:
    question = rec.get("question")
    return question if isinstance(question, dict) else {}


def label_text(rec: dict) -> str | None:
    """A label as comparable text: the option text for choice, else the value."""
    question = question_of(rec)
    try:
        label = provenance.normalise_label(rec)
    except (TypeError, ValueError):
        return None
    q_type = question.get("type")
    if q_type == "choice":
        criteria = question.get("criteria")
        if isinstance(criteria, dict) and label in criteria:
            return normalise_text(criteria[label])
        return None
    if q_type == "noul":
        return "true" if label is True else "false" if label is False else None
    if q_type == "score":
        try:
            return repr(float(label))
        except (TypeError, ValueError):
            return None
    return None


def content_key(rec: dict) -> str:
    """Hash of the normalised state, instructions and option set (no label)."""
    question = question_of(rec)
    criteria = question.get("criteria")
    if isinstance(criteria, dict):
        options = sorted(normalise_text(value) for value in criteria.values())
    elif isinstance(criteria, list):
        options = [normalise_text(value) for value in criteria]
    else:
        options = []
    payload = json.dumps(
        [
            question.get("type"),
            normalise_text(rec.get("state")),
            normalise_text(question.get("instructions")),
            options,
        ],
        ensure_ascii=False,
    )
    return sha256_bytes(payload.encode())


def cluster_of(rec: dict) -> tuple[str, str]:
    return (str(rec.get("source") or ""), str(rec.get("group") or ""))


def is_abstention_unsafe(rec: dict) -> bool:
    """Whether the row is an abstention construction or has withheld gold."""
    if rec.get("answerable") is False:
        return True
    if rec.get("label_kind") == "withheld_gold":
        return True
    if "-abstain-" in str(rec.get("id") or ""):
        return True
    return rec.get("reason") in provenance._ANSWER_REASONS


def _score_is_integer_level(rec: dict) -> bool:
    try:
        value = float(provenance.normalise_label(rec))
    except (TypeError, ValueError):
        return False
    return value == int(value)


class Protected:
    """The populations a training row must not touch."""

    def __init__(self) -> None:
        self.clusters: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.ids: dict[str, set[str]] = defaultdict(set)
        self.content: dict[str, set[str]] = defaultdict(set)

    def add_clusters(self, name: str, clusters: Iterable[dict]) -> None:
        for entry in clusters:
            self.clusters[(str(entry["source"]), str(entry["group"]))].add(name)

    def add_ids(self, name: str, ids: Iterable[str]) -> None:
        for item in ids:
            self.ids[str(item)].add(name)

    def add_records(self, name: str, records: Iterable[dict]) -> None:
        for rec in records:
            if rec.get("id") is not None:
                self.ids[str(rec["id"])].add(name)
            if question_of(rec) and rec.get("state") is not None:
                self.content[content_key(rec)].add(name)

    def summary(self) -> dict:
        names: Counter = Counter()
        for sets in (self.clusters, self.ids, self.content):
            for tags in sets.values():
                names.update(tags)
        return {
            "clusters": len(self.clusters),
            "ids": len(self.ids),
            "content_keys": len(self.content),
            "entries_by_population": dict(sorted(names.items())),
        }


def load_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def row_reasons(rec: dict, protected: Protected, score_policy: str) -> list[str]:
    """Every row-local drop reason that fires, in ``REASONS`` order."""
    question = question_of(rec)
    q_type = question.get("type")
    if not rec.get("id") or q_type not in ("noul", "choice", "score"):
        return ["malformed_record"]

    fired: list[str] = []
    try:
        tier = provenance.classify(rec).tier
    except ValueError:
        tier = None
    if tier == provenance.TEACHER:
        fired.append("tier_teacher")
    elif tier is None:
        fired.append("unverifiable_provenance")

    if is_abstention_unsafe(rec):
        fired.append("abstention_unsafe")

    # Validity is checked as if the row were answerable, so a row is not
    # reported "invalid" only because the abstention gate already caught it.
    probe = {k: v for k, v in rec.items() if k not in ("answerable", "reason")}
    if tier in (provenance.GOLD, provenance.EXECUTION) and not (
        provenance.may_drive_hard_label(probe)
    ):
        fired.append("invalid_label")

    if q_type == "score":
        if rec.get("label_kind") == "fractional" or not _score_is_integer_level(rec):
            fired.append("score_fractional")
        elif score_policy == "exclude":
            fired.append("score_pending_unified_extension")

    if cluster_of(rec) in protected.clusters:
        fired.append("cluster_protected")
    if rec.get("split") != "train":
        fired.append("not_train_split")
    if str(rec["id"]) in protected.ids:
        fired.append("protected_id")
    if content_key(rec) in protected.content:
        fired.append("protected_content")
    order = {name: index for index, name in enumerate(REASONS)}
    fired.sort(key=order.__getitem__)
    return fired


def build_eligible(
    records: Iterable[dict],
    protected: Protected,
    score_policy: str = "exclude",
) -> tuple[list[dict], dict]:
    """Filter the canonical records and return ``(eligible, audit)``.

    Row-local gates run first (including the cluster gate).  Survivors are then
    deduplicated by id and by normalised content; a content group whose
    survivors disagree on the label is dropped whole (``label_conflict``).
    """
    if score_policy not in SCORE_POLICIES:
        raise ValueError(f"score_policy must be one of {SCORE_POLICIES}")
    first: Counter = Counter()
    any_reason: Counter = Counter()
    by_type_in: Counter = Counter()
    survivors: list[dict] = []
    total = 0
    for rec in records:
        total += 1
        by_type_in[str(question_of(rec).get("type"))] += 1
        fired = row_reasons(rec, protected, score_policy)
        for name in fired:
            any_reason[name] += 1
        if fired:
            first[fired[0]] += 1
        else:
            survivors.append(rec)

    seen_ids: set[str] = set()
    unique: list[dict] = []
    for rec in survivors:
        if rec["id"] in seen_ids:
            first["duplicate_id"] += 1
            any_reason["duplicate_id"] += 1
            continue
        seen_ids.add(rec["id"])
        unique.append(rec)

    labels: dict[str, set] = defaultdict(set)
    for rec in unique:
        labels[content_key(rec)].add(label_text(rec))
    conflicting = {key for key, value in labels.items() if len(value) > 1}
    eligible: list[dict] = []
    seen_content: set[str] = set()
    for rec in unique:
        key = content_key(rec)
        if key in conflicting:
            first["label_conflict"] += 1
            any_reason["label_conflict"] += 1
        elif key in seen_content:
            first["duplicate_content"] += 1
            any_reason["duplicate_content"] += 1
        else:
            seen_content.add(key)
            eligible.append(rec)

    audit = {
        "input_rows": total,
        "eligible_rows": len(eligible),
        "dropped_first_reason": {name: first.get(name, 0) for name in REASONS},
        "reasons_any": {name: any_reason.get(name, 0) for name in REASONS},
        "score_policy": score_policy,
        "input_by_type": dict(sorted(by_type_in.items())),
    }
    accounted = audit["eligible_rows"] + sum(audit["dropped_first_reason"].values())
    if accounted != total:
        raise AssertionError(f"row accounting broke: {accounted} != {total}")
    return eligible, audit


def effective_counts(rows: list[dict]) -> dict:
    """Counts by type, source, provenance tier and teacher presence."""
    return {
        "rows": len(rows),
        "by_type": dict(sorted(Counter(question_of(r).get("type") for r in rows).items())),
        "by_tier": dict(
            sorted(Counter(provenance.classify(r).tier for r in rows).items())
        ),
        "by_source": dict(sorted(Counter(r.get("source") for r in rows).items())),
        "by_type_source": dict(
            sorted(
                Counter(
                    f"{question_of(r).get('type')}/{r.get('source')}" for r in rows
                ).items()
            )
        ),
        "teacher_present": sum(1 for r in rows if r.get("teacher_probs")),
        "clusters": len({cluster_of(r) for r in rows}),
    }


def _rank(seed: int, tag: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{tag}:{value}".encode()).hexdigest()


def split_dev(
    rows: list[dict], seed: int, dev_fraction: float
) -> tuple[list[dict], list[dict]]:
    """Cluster-disjoint (train, dev) split; dev is never trained on."""
    if not 0.0 <= dev_fraction < 1.0:
        raise ValueError("dev_fraction must be in [0, 1)")
    train, dev = [], []
    cutoff = int(dev_fraction * (1 << 32))
    for rec in rows:
        bucket = int(_rank(seed, "dev", "|".join(cluster_of(rec)))[:8], 16)
        (dev if bucket < cutoff else train).append(rec)
    return train, dev


def draw_rows(pool: list[dict], quota: dict[str, int], seed: int, tag: str) -> list[dict]:
    """Seeded draw of ``quota[q_type]`` rows per type, stable under pool order."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for rec in pool:
        by_type[question_of(rec)["type"]].append(rec)
    picked: list[dict] = []
    for q_type, want in sorted(quota.items()):
        ranked = sorted(by_type.get(q_type, []), key=lambda r: _rank(seed, tag, r["id"]))
        if len(ranked) < want:
            raise ValueError(
                f"arm {tag!r} needs {want} {q_type} rows, pool has {len(ranked)}"
            )
        picked.extend(ranked[:want])
    return sorted(picked, key=lambda r: _rank(seed, tag + ":order", r["id"]))


def type_quota(pool: list[dict], budget_rows: int) -> dict[str, int]:
    """Largest-remainder quota proportional to the pool's type mix."""
    counts = Counter(question_of(r)["type"] for r in pool)
    total = sum(counts.values())
    if budget_rows > total:
        raise ValueError(f"budget {budget_rows} exceeds pool {total}")
    raw = {k: budget_rows * v / total for k, v in counts.items()}
    quota = {k: int(v) for k, v in raw.items()}
    short = budget_rows - sum(quota.values())
    for k in sorted(raw, key=lambda k: (quota[k] - raw[k], k))[:short]:
        quota[k] += 1
    return quota


def approx_tokens(rec: dict) -> int:
    """Length proxy (characters / 4).  The GPU host recounts with the tokenizer."""
    question = question_of(rec)
    text = str(rec.get("state") or "") + str(question.get("instructions") or "")
    criteria = question.get("criteria")
    if isinstance(criteria, dict):
        text += "".join(str(v) for v in criteria.values())
    elif isinstance(criteria, list):
        text += "".join(str(v) for v in criteria)
    return max(1, len(text) // 4)


LENGTH_BINS = 64


def length_edges(rows: list[dict], bins: int = LENGTH_BINS) -> list[int]:
    """Quantile edges of the length proxy over ``rows``."""
    lengths = sorted(approx_tokens(r) for r in rows)
    return [lengths[len(lengths) * i // bins] for i in range(1, bins)]


def stratum_of(rec: dict, edges: list[int]) -> tuple[str, int]:
    length = approx_tokens(rec)
    return (question_of(rec)["type"], sum(length >= e for e in edges))


def draw_strata(
    pool: list[dict],
    strata: Counter,
    edges: list[int],
    seed: int,
    tag: str,
) -> list[dict]:
    """Seeded draw of ``strata[(type, bin)]`` rows from each stratum."""
    buckets: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for rec in pool:
        buckets[stratum_of(rec, edges)].append(rec)
    picked: list[dict] = []
    for key, want in sorted(strata.items()):
        ranked = sorted(buckets.get(key, []), key=lambda r: _rank(seed, tag, r["id"]))
        if len(ranked) < want:
            raise ValueError(f"arm {tag!r} needs {want} rows in {key}, pool has {len(ranked)}")
        picked.extend(ranked[:want])
    return sorted(picked, key=lambda r: _rank(seed, tag + ":order", r["id"]))


TEACHER = "jev"


def has_teacher(rec: dict, name: str = TEACHER, aligned: set | None = None) -> bool:
    """Whether the row carries a stored target from teacher ``name``.

    ``aligned`` optionally limits this to ids whose target maps onto the
    plan's option order (see ``model/scripts/build_teacher_arm_plans.py``).
    """
    probs = rec.get("teacher_probs")
    if not (isinstance(probs, dict) and probs.get(name)):
        return False
    return aligned is None or rec["id"] in aligned


def matched_arms(
    train_pool: list[dict],
    budget_rows: int,
    seed: int,
    batch_rows: int,
    world: int,
    aligned: set | None = None,
) -> dict:
    """Matched-budget arm selections.

    * ``gold_only_all``          rows drawn from every eligible row, teacher
      not needed.
    * ``gold_only_teacher_rows`` rows drawn from the teacher-present subset,
      labels one-hot gold.
    * ``gold_teacher``           the identical rows plus teacher soft targets.

    The last two share one row set, so their difference is the teacher signal.
    The first shares the (type, length-bin) counts, so rows, steps and token
    totals match and its difference from the second is coverage.  All arms use the same rows, steps and seed; candidate
    order is the plan's per-row permutation
    (``model.src.plan_rows.permute_options``), not corpus order.
    """
    teacher_pool = [r for r in train_pool if has_teacher(r, aligned=aligned)]
    if budget_rows > len(teacher_pool):
        raise ValueError(
            f"teacher-present eligible rows {len(teacher_pool)} < budget {budget_rows}"
        )
    quota = type_quota(teacher_pool, budget_rows)
    teacher_rows = draw_rows(teacher_pool, quota, seed, "teacher_rows")
    # Length strata come from the teacher arm's own rows, so the other arm
    # draws the same (type, length-bin) counts and the token totals match.
    edges = length_edges(teacher_rows)
    # Rows longer than anything in the teacher arm would all fall in the top
    # bin and break the token match, so they are not eligible for this draw.
    max_len = max(approx_tokens(r) for r in teacher_rows)
    comparable_pool = [r for r in train_pool if approx_tokens(r) <= max_len]
    strata = Counter(stratum_of(r, edges) for r in teacher_rows)
    chosen = {
        "gold_only_all": draw_strata(comparable_pool, strata, edges, seed, "gold_only_all"),
        "gold_only_teacher_rows": teacher_rows,
    }
    chosen["gold_teacher"] = chosen["gold_only_teacher_rows"]
    per_step = batch_rows * world
    steps = -(-budget_rows // per_step)
    arms: dict = {}
    for name, rows in chosen.items():
        arms[name] = {
            "rows": len(rows),
            "steps": steps,
            "rows_per_step": per_step,
            "type_counts": dict(
                sorted(Counter(question_of(r)["type"] for r in rows).items())
            ),
            "proxy_tokens": sum(approx_tokens(r) for r in rows),
            "teacher_present": sum(1 for r in rows if has_teacher(r)),
            "uses_teacher_target": name == "gold_teacher",
            "ids_sha256": ids_digest(r["id"] for r in rows),
            "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
        }
    base = arms["gold_only_teacher_rows"]["proxy_tokens"]
    for arm in arms.values():
        arm["proxy_token_ratio_vs_teacher_rows"] = round(arm["proxy_tokens"] / base, 4)
    return {"arms": arms, "quota": quota, "rows": chosen}


def read_ids_file(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="filter, audit and select matched arms")
    build.add_argument("--canonical", type=Path, required=True)
    build.add_argument("--heldout", type=Path, help="heldout_6400.json")
    build.add_argument("--abstention", type=Path, help="abstention selection json")
    build.add_argument(
        "--protect-ids",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="file of ids (one per line) that must not be trained on",
    )
    build.add_argument(
        "--protect-jsonl",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="eval jsonl whose ids and exact content must not be trained on",
    )
    build.add_argument("--score-policy", choices=SCORE_POLICIES, default="exclude")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--dev-fraction", type=float, default=0.05)
    build.add_argument(
        "--restrict-ids",
        type=Path,
        help="keep only ids in this file (e.g. rows present in a pinned plan)",
    )
    build.add_argument(
        "--teacher-aligned-ids",
        type=Path,
        help="ids whose teacher target maps onto the plan's option order",
    )
    build.add_argument("--dev-max", type=int, default=0, help="cap the dev set (seeded)")
    build.add_argument("--budget-rows", type=int, default=0)
    build.add_argument("--batch-rows", type=int, default=8)
    build.add_argument("--world", type=int, default=8)
    build.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    protected = Protected()
    inputs: dict[str, Any] = {"canonical": {"sha256": sha256_file(args.canonical)}}
    if args.heldout:
        held = json.loads(args.heldout.read_text())
        protected.add_clusters("heldout", held["clusters"])
        protected.add_ids("heldout", held["ids"])
        inputs["heldout"] = {
            "sha256": sha256_file(args.heldout),
            "ids_sha256": held.get("ids_sha256"),
            "ids": len(held["ids"]),
        }
    if args.abstention:
        sel = json.loads(args.abstention.read_text())
        protected.add_clusters("abstention_eval", sel["clusters"])
        protected.add_ids("abstention_eval", sel["ids"])
        inputs["abstention"] = {
            "sha256": sha256_file(args.abstention),
            "ids_sha256": sel.get("ids_sha256"),
            "ids": len(sel["ids"]),
        }
    for spec in args.protect_ids:
        name, _, path = spec.partition("=")
        ids = read_ids_file(Path(path))
        protected.add_ids(name, ids)
        inputs[name] = {"sha256": sha256_file(Path(path)), "ids": len(ids)}
    for spec in args.protect_jsonl:
        name, _, path = spec.partition("=")
        protected.add_records(name, load_jsonl(Path(path)))
        inputs[name] = {"sha256": sha256_file(Path(path))}

    eligible, audit = build_eligible(
        load_jsonl(args.canonical), protected, args.score_policy
    )
    if args.restrict_ids:
        allowed = set(read_ids_file(args.restrict_ids))
        audit["restrict_ids"] = {
            "sha256": sha256_file(args.restrict_ids),
            "ids": len(allowed),
            "eligible_before": len(eligible),
        }
        eligible = [r for r in eligible if r["id"] in allowed]
        audit["restrict_ids"]["eligible_after"] = len(eligible)
    train_pool, dev = split_dev(eligible, args.seed, args.dev_fraction)
    if args.dev_max and len(dev) > args.dev_max:
        dev = sorted(dev, key=lambda r: _rank(args.seed, "devcap", r["id"]))[: args.dev_max]
    audit["protected"] = protected.summary()
    audit["eligible_effective"] = effective_counts(eligible)
    audit["train_pool_effective"] = effective_counts(train_pool)
    audit["dev_effective"] = effective_counts(dev)
    audit["dev_cluster_disjoint"] = not (
        {cluster_of(r) for r in dev} & {cluster_of(r) for r in train_pool}
    )
    audit["eligible_ids_sha256"] = ids_digest(r["id"] for r in eligible)
    audit["train_pool_ids_sha256"] = ids_digest(r["id"] for r in train_pool)
    audit["dev_ids_sha256"] = ids_digest(r["id"] for r in dev)

    args.out.mkdir(parents=True, exist_ok=True)
    arms_report = None
    if args.budget_rows:
        selection = matched_arms(
            train_pool,
            args.budget_rows,
            args.seed,
            args.batch_rows,
            args.world,
            aligned=(
                set(read_ids_file(args.teacher_aligned_ids))
                if args.teacher_aligned_ids
                else None
            ),
        )
        arms_report = {"quota": selection["quota"], "arms": selection["arms"]}
        for name in ("gold_only_all", "gold_only_teacher_rows"):
            (args.out / f"arm_{name}.ids").write_text(
                "\n".join(r["id"] for r in selection["rows"][name]) + "\n"
            )
    (args.out / "train_pool.ids").write_text(
        "\n".join(sorted(r["id"] for r in train_pool)) + "\n"
    )
    (args.out / "dev.ids").write_text("\n".join(sorted(r["id"] for r in dev)) + "\n")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "tool": "data.gold_only",
        "seed": args.seed,
        "dev_fraction": args.dev_fraction,
        "inputs": inputs,
        "audit": audit,
        "matched_arms": arms_report,
        "file_hashes": {
            name: sha256_file(args.out / name)
            for name in sorted(p.name for p in args.out.glob("*.ids"))
        },
    }
    (args.out / "audit.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "eligible": audit["eligible_rows"],
                "dropped": audit["dropped_first_reason"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
