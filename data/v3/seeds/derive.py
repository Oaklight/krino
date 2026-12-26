"""Derive Choice/Noul/Score questions from structured, licence-cleared seeds."""

from __future__ import annotations

import hashlib
import itertools
import random
from collections import Counter, defaultdict
from typing import Any

from .schema import PROVENANCE_SCHEMA_VERSION

PIPELINE_VERSION = "seed-derive/v2"


def _groups(seeds: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for seed in seeds:
        if seed.get("license_verdict") != "permissive":
            continue
        key = (seed["source_name"], seed["source_revision"], seed["license_id"],
               seed["license_verdict"], seed["domain"], seed["operation"])
        grouped[key].append(seed)
    groups = []
    for key in sorted(grouped):
        rows = grouped[key]
        labels = Counter(row["label"] for row in rows)
        rows = [row for row in rows if labels[row["label"]] == 1]
        if len(rows) < 6:
            continue
        shared = set.intersection(*(set(row["attrs"]) for row in rows))
        if len(shared) >= 2:
            groups.append(rows)
    if not groups:
        raise ValueError("no source/revision has enough unique items with two shared attributes")
    return groups


def _items(seeds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    labels = Counter(row["label"] for row in seeds)
    items = [{"label": row["label"], "attrs": dict(row["attrs"]), "seed": row}
             for row in seeds if labels[row["label"]] == 1]
    attrs = sorted(set.intersection(*(set(item["attrs"]) for item in items)),
                   key=lambda attr: (-len({item["attrs"][attr] for item in items}), attr))
    return items, attrs


def _table(items: list[dict[str, Any]], attrs: list[str]) -> str:
    lines = [" | ".join(["label"] + attrs)]
    lines += [" | ".join([item["label"]] + [item["attrs"][attr] for attr in attrs]) for item in items]
    return "\n".join(lines)


def _prov(seed: dict[str, Any]) -> dict[str, Any]:
    return {key: seed[key] for key in ("seed_id", "record_sha256", "source_name", "source_kind", "source_url",
                                      "source_revision", "retrieved_at", "license_id", "license_verdict",
                                      "license_evidence_url", "label")} | {"schema": PROVENANCE_SCHEMA_VERSION,
                                                                  "pipeline_version": PIPELINE_VERSION}


def _base(item: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    seed = item["seed"]
    return {"domain": seed["domain"], "operation": seed["operation"],
            "semantic_complexity": seed["semantic_complexity"], "family": seed["family"],
            "source_name": seed["source_name"], "source_kind": seed["source_kind"],
            "license_id": seed["license_id"], "license_verdict": seed["license_verdict"],
            "split": "unassigned", "provenance": {**_prov(seed), "contributors": [_prov(row["seed"]) for row in rows]}}


def derive(seeds: list[dict[str, Any]], per_task: dict[str, int], *, seed: int = 20261224,
           max_template_share: float = 0.30, hide_table_sources: set[str] | None = None,
           namespace: str = "seed") -> list[dict[str, Any]]:
    """Derive from every source/revision, then apply one global template cap."""
    if not 0 < max_template_share <= 1:
        raise ValueError("max_template_share must be in (0, 1]")
    hidden = hide_table_sources or set()
    parts = [_derive_group(group, per_task, seed=seed + i, hide_table_sources=hidden, namespace=namespace)
             for i, group in enumerate(_groups(seeds))]
    output: list[dict[str, Any]] = []
    for task in ("choice", "noul", "score"):
        wanted = per_task.get(task, 0)
        if not wanted:
            continue
        queues = [[q for q in part if q["task"] == task] for part in parts]
        candidates: list[dict[str, Any]] = []
        index = 0
        while any(index < len(queue) for queue in queues):
            for queue in queues:
                if index < len(queue):
                    candidates.append(queue[index])
            index += 1
        cap = max(1, int(max_template_share * wanted))
        template_counts: Counter = Counter()
        seen_states: set[str] = set()
        selected: list[dict[str, Any]] = []
        for question in candidates:
            digest = hashlib.sha256(question["state"].encode()).hexdigest()
            if digest in seen_states or template_counts[question["template_id"]] >= cap:
                continue
            seen_states.add(digest)
            template_counts[question["template_id"]] += 1
            selected.append(question)
            if len(selected) == wanted:
                break
        output.extend(selected)
    for index, question in enumerate(output):
        question["prompt_id"] = f"{namespace}:{question['task']}:{index:05d}"
    return output


def _derive_group(seeds: list[dict[str, Any]], per_task: dict[str, int], *, seed: int,
                  hide_table_sources: set[str], namespace: str) -> list[dict[str, Any]]:
    items, attrs = _items(seeds)
    rng = random.Random(seed)
    pairs = list(itertools.combinations(attrs, 2))
    score_sets = list(itertools.combinations(attrs, 3)) if len(attrs) >= 3 else [tuple(attrs)]
    pool = list(items)
    rng.shuffle(pool)
    questions: list[dict[str, Any]] = []
    seen_states: set[str] = set()
    cursor = 0

    def add(question: dict[str, Any]) -> bool:
        digest = hashlib.sha256(question["state"].encode()).hexdigest()
        if digest in seen_states:
            return False
        seen_states.add(digest)
        question["prompt_id"] = f"{namespace}:{question['task']}:{len(questions):05d}"
        questions.append(question)
        return True

    for task in ("choice", "noul", "score"):
        wanted = per_task.get(task, 0)
        produced = attempts = 0
        while produced < wanted and attempts < max(50, wanted * 50):
            attempts += 1
            item = pool[cursor % len(pool)]
            cursor += 1
            a1, a2 = pairs[(attempts - 1) % len(pairs)]
            others = [other for other in items if other["label"] != item["label"]]
            v1, v2 = item["attrs"][a1], item["attrs"][a2]
            if sum(1 for other in items if other["attrs"][a1] == v1 and other["attrs"][a2] == v2) != 1:
                continue
            hard = list({other["label"]: other for other in others
                         if (other["attrs"][a1] == v1) != (other["attrs"][a2] == v2)}.values())
            option_count = 4
            if len(hard) < (3 if task == "choice" else 2):
                continue
            variant = "base" if task == "choice" else ("flip-a1" if attempts % 2 else "flip-a2")
            template_id = f"{item['seed']['source_name']}/{task}/{a1}+{a2}/{variant}/v2"
            window = [item] + [other for other in pool if other["label"] != item["label"]][:7]

            def context(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
                head = f"Source: {item['seed']['source_name']} ({item['seed']['license_id']}).\n"
                if item["seed"]["source_name"] in hide_table_sources:
                    return head + "No attribute table is provided; use knowledge of these public facts.\n"
                return head + f"Table:\n{_table(rows, columns or [a1, a2])}\n"

            if task == "choice":
                rng.shuffle(hard)
                options = [item] + hard[:3]
                rng.shuffle(options)
                labels = [option["label"] for option in options]
                state = (f"{context(options)}Intent: pick the single item that satisfies both constraints "
                         f"{a1} = {v1} and {a2} = {v2}.\nCandidates: " + "; ".join(labels) +
                         '.\nReturn exactly one JSON object {"answer": "<complete candidate label, including resource.method, HTTP method and path>"} and nothing else.')
                question = {**_base(item, options), "task": task, "template_id": template_id, "state": state,
                            "records": [{"label": row["label"], "attrs": row["attrs"]} for row in options],
                            "gold": {"kind": "program_gold", "value": item["label"], "check": "exact_label_match"},
                            "constraint_attrs": {a1: v1, a2: v2},
                            "option_count": option_count, "negative_kind": "hard_negative",
                            "table_hidden": item["seed"]["source_name"] in hide_table_sources}
                produced += int(add(question))
            elif task == "noul":
                truth = produced % 2 == 0
                if truth:
                    label, c1, c2 = item["label"], v1, v2
                elif attempts % 2:
                    alternative = next((other["attrs"][a1] for other in others if other["attrs"][a1] != v1), None)
                    if alternative is None:
                        continue
                    label, c1, c2 = item["label"], alternative, v2
                else:
                    alternative = next((other["attrs"][a2] for other in others if other["attrs"][a2] != v2), None)
                    if alternative is None:
                        continue
                    label, c1, c2 = item["label"], v1, alternative
                state = (f"{context(window)}Intent: decide whether the statement is true for the named item.\n"
                         f"Statement: {label} has {a1} = {c1} and {a2} = {c2}.\n"
                         'Return exactly one JSON object {"answer": true|false} and nothing else.')
                question = {**_base(item, window), "task": task, "template_id": template_id, "state": state,
                            "records": [{"label": row["label"], "attrs": row["attrs"]} for row in window],
                            "gold": {"kind": "program_gold", "value": truth, "check": "exact_bool_match"},
                            "constraint_attrs": {a1: c1, a2: c2},
                            "option_count": 2, "table_hidden": item["seed"]["source_name"] in hide_table_sources}
                produced += int(add(question))
            else:
                used = list(score_sets[(attempts - 1) % len(score_sets)])
                k = len(used)
                satisfied = produced % (k + 1)
                conditions = []
                for index, attr in enumerate(used):
                    actual = item["attrs"][attr]
                    if index < satisfied:
                        value = actual
                    else:
                        alternatives = sorted({other["attrs"][attr] for other in items
                                               if other["attrs"][attr] != actual})
                        if not alternatives:
                            break
                        value = alternatives[0]
                    conditions.append((attr, value))
                if len(conditions) != k:
                    continue
                gold = round(satisfied / k, 4)
                condition_text = "; ".join(f"{attr} = {value}" for attr, value in conditions)
                state = (f"{context(window, used)}Intent: compute the fraction of the listed conditions satisfied for {item['label']}.\n"
                         f"Conditions: {condition_text}.\n"
                         'Return exactly one JSON object {"answer": <float 0.0-1.0 rounded to 4 decimals>} and nothing else.')
                question = {**_base(item, window), "task": task,
                            "template_id": f"{item['seed']['source_name']}/score/{'+'.join(used)}/v1",
                            "state": state, "records": [{"label": row["label"], "attrs": row["attrs"]} for row in window],
                            "gold": {"kind": "program_gold", "value": gold, "check": "exact_float_match"},
                            "constraint_attrs": dict(conditions),
                            "option_count": k + 1, "levels": [round(i / k, 4) for i in range(k + 1)],
                            "table_hidden": item["seed"]["source_name"] in hide_table_sources}
                produced += int(add(question))
    return questions


def summarize(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"n": len(questions), "by_task": dict(Counter(q["task"] for q in questions)),
            "by_source": dict(Counter(q["source_name"] for q in questions)),
            "by_template": dict(Counter(q["template_id"] for q in questions)),
            "by_domain": dict(Counter(q["domain"] for q in questions)),
            "by_operation": dict(Counter(q["operation"] for q in questions)),
            "by_negative": dict(Counter(q.get("negative_kind", "n/a") for q in questions)),
            "by_gold_kind": dict(Counter(q["gold"]["kind"] for q in questions)),
            "by_license": dict(Counter(q["license_id"] for q in questions)),
            "by_split": dict(Counter(q.get("split") for q in questions))}
