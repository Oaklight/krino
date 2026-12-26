"""Independent program-gold and generation verification for public seeds."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

CHECKS = {
    "exact_label_match", "exact_bool_match", "exact_count_match",
    "exact_float_match", "exact_percent_match",
}


def _table_rows(state: str) -> list[dict[str, str]]:
    lines = state.splitlines()
    try:
        start = lines.index("Table:") + 1
    except ValueError as exc:
        raise ValueError("prompt state has no Table section") from exc
    header = lines[start].split(" | ")
    rows = []
    for line in lines[start + 1:]:
        if not line or line.startswith("Intent:"):
            break
        values = line.split(" | ")
        if len(values) != len(header):
            raise ValueError(f"malformed table row: {line!r}")
        rows.append(dict(zip(header, values)))
    if not rows:
        raise ValueError("prompt table is empty")
    return rows


def _parse_conditions(text: str) -> list[tuple[str, str]]:
    conditions = []
    for part in re.split(r"; | and ", text):
        if " = " not in part:
            raise ValueError(f"malformed condition: {part!r}")
        key, value = part.split(" = ", 1)
        conditions.append((key.strip(), value.strip()))
    if not conditions:
        raise ValueError("empty condition list")
    return conditions


def _conditions(state: str, marker: str) -> list[tuple[str, str]]:
    lines = state.splitlines()
    prefix = marker + " "
    for line in lines:
        if line.startswith(prefix):
            return _parse_conditions(line[len(prefix):].rstrip("."))
    for line in lines:
        if line.startswith("Intent: pick the single item that satisfies "):
            text = line
            for marker_text in (
                "satisfies both constraints ", "satisfies every constraint: ",
                "satisfies every constraint ",
            ):
                if marker_text in text:
                    text = text.split(marker_text, 1)[1]
                    break
            else:
                continue
            return _parse_conditions(text.rstrip("."))
    raise ValueError(f"condition marker not found: {marker}")


def _structured_records(prompt: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    records = prompt.get("records") or []
    if not records:
        raise ValueError("prompt has no structured records")
    return {str(record["label"]): dict(record.get("attrs") or {}) for record in records}


def _validate_table(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]]) -> None:
    if prompt.get("table_hidden"):
        if "No attribute table is provided" not in str(prompt.get("state") or ""):
            raise ValueError("table_hidden prompt lacks hidden-table notice")
        return
    table = _table_rows(str(prompt.get("state") or ""))
    if {row["label"] for row in table} != set(records):
        raise ValueError("table labels do not match structured records")
    columns = set(table[0]) - {"label"}
    for label, attrs in records.items():
        row = next(row for row in table if row["label"] == label)
        for key in columns:
            if key in attrs and row.get(key) != str(attrs[key]):
                raise ValueError(f"record/table attribute mismatch: {label}:{key}")


def _choice_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> str:
    conditions = _conditions(state, "Intent: pick the single item that satisfies every constraint:")
    matches = [label for label, attrs in records.items()
               if all(attrs.get(key) == value for key, value in conditions)]
    if len(matches) != 1:
        raise ValueError(f"choice gold is not unique: {matches}")
    expected = matches[0]
    declared = prompt.get("constraint_attrs")
    if declared is not None and {key for key, _ in conditions} != set(declared):
        raise ValueError("choice constraints do not match constraint_attrs")
    candidates_line = next((line for line in state.splitlines() if line.startswith("Candidates: ")), None)
    if candidates_line is None:
        raise ValueError("choice candidates are missing")
    candidates = [part.strip() for part in candidates_line[len("Candidates: "):].rstrip(".").split("; ")]
    if set(candidates) != set(records) or expected not in candidates:
        raise ValueError("choice candidates do not match records/gold")
    return expected


def _noul_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> bool:
    statement = next((line for line in state.splitlines() if line.startswith("Statement: ")), None)
    if statement is None:
        raise ValueError("noul statement is missing")
    statement = statement[len("Statement: "):].rstrip(".")
    negated = statement.startswith("It is false that ")
    if negated:
        statement = statement[len("It is false that "):]
    comparison = " matches more listed attributes than " in statement
    if comparison:
        left_label, remainder = statement.split(" matches more listed attributes than ", 1)
        right_label = remainder.split(":", 1)[0]
        conditions = _conditions(remainder, right_label + ":")
        left, right = records[left_label], records[right_label]
        expected = sum(left.get(key) == value for key, value in conditions) > sum(
            right.get(key) == value for key, value in conditions)
    else:
        label = statement.split(" has ", 1)[0]
        conditions = _conditions(statement, label + " has")
        row = records[label]
        expected = all(row.get(key) == value for key, value in conditions)
    if negated:
        expected = not expected
    declared = prompt.get("constraint_attrs")
    if declared is not None and {key for key, _ in conditions} != set(declared):
        raise ValueError("noul constraints do not match constraint_attrs")
    return expected


def _score_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> Any:
    check = (prompt.get("gold") or {}).get("check")
    item = None
    for line in state.splitlines():
        if not line.startswith("Intent:"):
            continue
        for marker in (" satisfied for ", " satisfied by "):
            if marker in line:
                item = line.rsplit(marker, 1)[1].rstrip(".")
                break
        if item:
            break
    if item not in records:
        raise ValueError(f"score item is missing: {item!r}")
    conditions = _conditions(state, "Conditions:")
    row = records[item]
    satisfied = sum(row.get(key) == value for key, value in conditions)
    total = len(conditions)
    declared = prompt.get("constraint_attrs")
    if declared is not None and ({key for key, _ in conditions} != set(declared) or total != len(declared)):
        raise ValueError("score constraints do not match constraint_attrs")
    if check == "exact_count_match":
        return satisfied
    if check == "exact_float_match":
        return round(satisfied / total, 4)
    if check == "exact_percent_match":
        return round(100 * satisfied / total, 2)
    raise ValueError(f"unsupported score check: {check!r}")


def recompute_gold(prompt: Mapping[str, Any]) -> Any:
    """Recompute program gold from structured records and prompt constraints."""
    gold = prompt.get("gold") or {}
    if gold.get("kind") != "program_gold":
        raise ValueError(f"unsupported gold kind: {gold.get('kind')!r}")
    check = gold.get("check")
    if check not in CHECKS:
        raise ValueError(f"unsupported gold check: {check!r}")
    task = prompt.get("task")
    state = str(prompt.get("state") or "")
    records = _structured_records(prompt)
    _validate_table(prompt, records)
    if task == "choice":
        expected = _choice_gold(prompt, records, state)
    elif task == "noul":
        expected = _noul_gold(prompt, records, state)
    elif task == "score":
        expected = _score_gold(prompt, records, state)
    else:
        raise ValueError(f"unsupported task: {task!r}")
    if "value" not in gold or gold["value"] != expected:
        raise ValueError(f"gold value mismatch: claimed {gold.get('value')!r} recomputed {expected!r}")
    return expected


def latest_generations(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        prompt_id = str(row.get("prompt_id") or "")
        attempt = row.get("attempt")
        if not prompt_id or isinstance(attempt, bool) or not isinstance(attempt, int):
            raise ValueError("generation row lacks prompt_id/attempt")
        previous = latest.get(prompt_id)
        if previous is not None and attempt == previous["attempt"] and row != previous:
            raise ValueError(f"conflicting duplicate generation attempt: {prompt_id}:{attempt}")
        if previous is None or attempt > int(previous["attempt"]):
            latest[prompt_id] = row
    return latest


def verify_generations(prompts: list[Mapping[str, Any]], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Recompute latest-answer exact/failed IDs without trusting ledger claims."""
    prompt_by_id = {str(row["prompt_id"]): row for row in prompts}
    latest = latest_generations(rows)
    if set(latest) != set(prompt_by_id):
        raise ValueError("generation prompt ids do not match prompts.jsonl")
    exact_ids, failed_ids = set(), set()
    for prompt_id, prompt in prompt_by_id.items():
        generation = latest[prompt_id]
        expected_prompt_hash = hashlib.sha256(str(prompt["state"]).encode()).hexdigest()
        if generation.get("prompt_sha256") != expected_prompt_hash:
            raise ValueError(f"generation prompt hash mismatch: {prompt_id}")
        if generation.get("status") != "ok":
            failed_ids.add(prompt_id)
            continue
        answer = generation.get("answer")
        expected = recompute_gold(prompt)
        task = prompt["task"]
        valid_type = (
            (task == "choice" and isinstance(answer, str))
            or (task == "noul" and isinstance(answer, bool))
            or (task == "score" and isinstance(answer, (int, float)) and not isinstance(answer, bool))
        )
        if not valid_type or answer != expected:
            failed_ids.add(prompt_id)
        else:
            exact_ids.add(prompt_id)
    return {"exact_ids": exact_ids, "failed_ids": failed_ids, "latest": latest}
