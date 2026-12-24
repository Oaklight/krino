"""Derive Choice/Noul/Score scenario questions from structured seeds.

All gold answers are computed from the structured attributes (program gold).
Choice questions include hard negatives that satisfy a strict subset of the
constraints.  Template-level concentration is capped per task.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from typing import Any

from .schema import PROVENANCE_SCHEMA_VERSION, sha256_json

PIPELINE_VERSION = "seed-derive/v1"


def _groups(seeds: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in seeds:
        if s.get("license_verdict") == "permissive":
            by_source[s["source_name"]].append(s)
    groups = []
    for source, rows in sorted(by_source.items()):
        labels = Counter(r["label"] for r in rows)
        items = [r for r in rows if labels[r["label"]] == 1]
        if len(items) < 6:
            continue
        attrs = set.intersection(*(set(r["attrs"]) for r in items))
        if len(attrs) < 2:
            continue
        groups.append(items)
    if not groups:
        raise ValueError("no source has enough uniquely labelled items with two shared attributes")
    return groups


def _items(seeds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    rows = _groups(seeds)[0]
    labels = Counter(r["label"] for r in rows)
    items = [{"label": r["label"], "attrs": dict(r["attrs"]), "seed": r} for r in rows if labels[r["label"]] == 1]
    attrs = sorted(set.intersection(*(set(i["attrs"]) for i in items)))
    attrs = sorted(attrs, key=lambda a: (-len({i["attrs"][a] for i in items}), a))
    return items, attrs


def _table(items: list[dict[str, Any]], attrs: list[str]) -> str:
    lines = [" | ".join(["label"] + attrs)]
    for it in items:
        lines.append(" | ".join([it["label"]] + [it["attrs"][a] for a in attrs]))
    return "\n".join(lines)


def _prov(seed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": PROVENANCE_SCHEMA_VERSION, "pipeline_version": PIPELINE_VERSION,
        "seed_id": seed["seed_id"], "record_sha256": seed["record_sha256"],
        "source_name": seed["source_name"], "source_kind": seed["source_kind"],
        "source_url": seed["source_url"], "source_revision": seed["source_revision"],
        "retrieved_at": seed["retrieved_at"], "license_id": seed["license_id"],
        "license_verdict": seed["license_verdict"], "license_evidence_url": seed["license_evidence_url"],
    }


def derive(seeds: list[dict[str, Any]], per_task: dict[str, int], *, seed: int = 20261224,
           max_template_share: float = 0.30, hide_table_sources: set[str] | None = None) -> list[dict[str, Any]]:
    """Derive questions from every viable source, interleaved, capped per template."""
    parts = [_derive_group(g, per_task, seed=seed + i, max_template_share=max_template_share,
                           hide_table_sources=hide_table_sources or set())
             for i, g in enumerate(_groups(seeds))]
    out: list[dict[str, Any]] = []
    for task in ("choice", "noul", "score"):
        queues = [[q for q in p if q["task"] == task] for p in parts]
        want = per_task.get(task, 0)
        got: list[dict[str, Any]] = []
        j = 0
        while len(got) < want and any(j < len(q) for q in queues):
            for q in queues:
                if j < len(q) and len(got) < want:
                    got.append(q[j])
            j += 1
        out.extend(got)
    for n, q in enumerate(out):
        q["prompt_id"] = f"seed:{q['task']}:{n:05d}"
    return out


def _derive_group(seeds: list[dict[str, Any]], per_task: dict[str, int], *, seed: int = 20261224,
                  max_template_share: float = 0.30, hide_table_sources: set[str] | None = None) -> list[dict[str, Any]]:
    """Derive up to ``per_task`` questions per task within one source."""
    items, attrs = _items(seeds)
    rng = random.Random(seed)
    a1, a2 = attrs[0], attrs[1]
    by_a1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_a1[it["attrs"][a1]].append(it)
    pool = list(items)
    rng.shuffle(pool)
    questions: list[dict[str, Any]] = []
    tpl_counts: Counter = Counter()
    seen_state: set[str] = set()

    def add(q: dict[str, Any]) -> None:
        h = hashlib.sha256(q["state"].encode()).hexdigest()
        if h in seen_state:
            return
        task_tpl = q["template_id"]
        if tpl_counts[task_tpl] >= max(1, int(max_template_share * per_task.get(q["task"], 0))):
            return
        seen_state.add(h)
        tpl_counts[task_tpl] += 1
        q["prompt_id"] = f"seed:{q['task']}:{len(questions):05d}"
        questions.append(q)

    idx = 0
    for task in ("choice", "noul", "score"):
        produced = 0
        attempts = 0
        while produced < per_task.get(task, 0) and attempts < per_task.get(task, 0) * 20:
            attempts += 1
            it = pool[idx % len(pool)]; idx += 1
            others = [x for x in items if x["label"] != it["label"]]
            v1, v2 = it["attrs"][a1], it["attrs"][a2]
            if sum(1 for x in items if x["attrs"][a1] == v1 and x["attrs"][a2] == v2) != 1:
                continue
            shared_a1 = [x for x in others if x["attrs"][a1] == v1]
            shared_a2 = [x for x in others if x["attrs"][a2] == v2]
            hard = [x for x in shared_a1 + shared_a2 if not (x["attrs"][a1] == v1 and x["attrs"][a2] == v2)]
            # de-duplicate by label and prefer negatives that fail exactly one constraint
            uniq = {x["label"]: x for x in hard}
            hard = list(uniq.values())
            if len(hard) < (3 if task == "choice" else 2):
                continue
            template_id = f"{seeds[0]['source_name'] if False else it['seed']['source_name']}/{task}/{a1}+{a2}/v1"
            provenance = _prov(it["seed"])
            base = {"domain": it["seed"]["domain"], "operation": it["seed"]["operation"],
                    "semantic_complexity": it["seed"]["semantic_complexity"], "family": it["seed"]["family"],
                    "source_name": it["seed"]["source_name"], "source_kind": it["seed"]["source_kind"],
                    "license_id": it["seed"]["license_id"], "license_verdict": it["seed"]["license_verdict"],
                    "provenance": provenance}
            def make_ctx(rows, cols=None):
                head = f"Source: {it['seed']['source_name']} ({it['seed']['license_id']}).\n"
                if it["seed"]["source_name"] in (hide_table_sources or set()):
                    return head + "No attribute table is provided; use knowledge of these public facts.\n"
                return head + f"Table:\n{_table(rows, cols or [a1, a2])}\n"
            window = [it] + [x for x in pool if x["label"] != it["label"]][:7]
            if task == "choice":
                rng.shuffle(hard)
                opts = [it] + hard[:3]
                if len(opts) < 4:
                    continue
                rng.shuffle(opts)
                if opts[0]["label"] != it["label"] and it not in opts:
                    continue
                labels = [o["label"] for o in opts]
                prompt = (f"{make_ctx(opts)}Intent: pick the single item that satisfies both constraints "
                          f"{a1} = {v1} and {a2} = {v2}.\nCandidates: " + "; ".join(labels) +
                          '.\nReturn exactly one JSON object {"answer": "<candidate label>"} and nothing else.')
                q = {**base, "task": "choice", "template_id": template_id, "state": prompt,
                     "records": [{"label": o["label"], "attrs": o["attrs"]} for o in opts],
                     "gold": {"kind": "program_gold", "value": it["label"], "check": "exact_label_match"},
                     "option_count": 4, "negative_kind": "hard_negative",
                     "table_hidden": it["seed"]["source_name"] in (hide_table_sources or set())}
                add(q); produced += 1
            elif task == "noul":
                truth = (produced % 2 == 0)
                if truth:
                    label, c1, c2 = it["label"], v1, v2
                else:
                    alt2 = next((x["attrs"][a2] for x in others if x["attrs"][a2] != v2), None)
                    alt1 = next((x["attrs"][a1] for x in others if x["attrs"][a1] != v1), None)
                    if alt2 is None or alt1 is None:
                        continue
                    label, c1, c2 = it["label"], v1, alt2
                prompt = (f"{make_ctx(window)}Intent: decide whether the statement is true for the named item.\n"
                          f"Statement: {label} has {a1} = {c1} and {a2} = {c2}.\n"
                          'Return exactly one JSON object {"answer": true|false} and nothing else.')
                q = {**base, "task": "noul", "template_id": template_id, "state": prompt,
                     "records": [{"label": i["label"], "attrs": i["attrs"]} for i in window],
                     "gold": {"kind": "program_gold", "value": bool(truth), "check": "exact_bool_match"},
                     "option_count": 2}
                add(q); produced += 1
            else:  # score
                k = min(3, len(attrs))
                used = attrs[:k]
                m = attempts % (k + 1)          # 0..k satisfied conditions
                conds = []
                for j, a in enumerate(used):
                    actual = it["attrs"][a]
                    if j < m:
                        val = actual
                    else:
                        alt = [x["attrs"][a] for x in items if x["attrs"][a] != actual]
                        if not alt:
                            break
                        val = sorted(alt)[0]
                    conds.append((a, val))
                if len(conds) != k:
                    continue
                gold = round(m / k, 4)
                cond_text = "; ".join(f"{a} = {v}" for a, v in conds)
                prompt = (f"{make_ctx(window, used)}Intent: compute the fraction of the listed conditions satisfied by {it['label']}.\n"
                          f"Conditions: {cond_text}.\n"
                          'Return exactly one JSON object {"answer": <float 0.0-1.0 rounded to 4 decimals>} and nothing else.')
                q = {**base, "task": "score", "template_id": f"{it['seed']['source_name']}/score/{'+'.join(used)}/v1",
                     "state": prompt, "records": [{"label": i["label"], "attrs": i["attrs"]} for i in window],
                     "gold": {"kind": "program_gold", "value": gold, "check": "exact_float_match"},
                     "option_count": k}
                add(q); produced += 1
    return questions


def summarize(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(questions),
        "by_task": dict(Counter(q["task"] for q in questions)),
        "by_source": dict(Counter(q["source_name"] for q in questions)),
        "by_template": dict(Counter(q["template_id"] for q in questions)),
        "by_domain": dict(Counter(q["domain"] for q in questions)),
        "by_operation": dict(Counter(q["operation"] for q in questions)),
        "by_negative": dict(Counter(q.get("negative_kind", "n/a") for q in questions)),
        "by_gold_kind": dict(Counter(q["gold"]["kind"] for q in questions)),
        "by_license": dict(Counter(q["license_id"] for q in questions)),
    }
