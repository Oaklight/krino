"""Independent program-gold and generation verification for public seeds."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import lru_cache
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


def _parse_conditions(text: str, attrs: set[str] | None = None,
                      separators: tuple[str, ...] = ("; ", " and "),
                      expected_count: int | None = None) -> list[tuple[str, str]]:
    """Parse one deterministic rendering, rejecting ambiguous legacy text.

    New prompts carry structured constraint values. Legacy prompts are parsed
    against their expected condition count and known record attributes so a
    delimiter inside a value is not silently treated as another constraint.
    """
    if not text or isinstance(expected_count, bool) or not isinstance(expected_count, int) \
            or expected_count <= 0 or not separators or any(not sep for sep in separators):
        raise ValueError("malformed or ambiguous condition list")
    attributes = tuple(sorted(attrs)) if attrs is not None else None
    generic_key = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")

    def keys_at(position: int) -> list[str]:
        if attributes is not None:
            return [key for key in attributes
                    if key and text.startswith(key + " = ", position)]
        match = generic_key.match(text, position)
        if match is None or not text.startswith(" = ", match.end()):
            return []
        return [match.group(0)]

    @lru_cache(maxsize=None)
    def parse(position: int, remaining: int) -> tuple[tuple[tuple[str, str], ...], ...]:
        if remaining == 0:
            return ((),) if position == len(text) else ()
        results: list[tuple[tuple[str, str], ...]] = []
        for key in keys_at(position):
            value_start = position + len(key) + 3
            ends: list[tuple[int, int]] = []
            if remaining == 1:
                ends.append((len(text), len(text)))
            else:
                for separator in separators:
                    cursor = value_start
                    while True:
                        split = text.find(separator, cursor)
                        if split < 0:
                            break
                        next_position = split + len(separator)
                        if split > value_start and keys_at(next_position):
                            ends.append((split, next_position))
                        cursor = next_position
                if not ends:
                    ends.append((len(text), len(text)))
            for end, next_position in sorted(set(ends)):
                value = text[value_start:end]
                if not value or value != value.strip():
                    continue
                for rest in parse(next_position, remaining - 1):
                    candidate = ((key, value),) + rest
                    if candidate not in results:
                        results.append(candidate)
                    if len(results) > 1:
                        return tuple(results)
        return tuple(results)

    parsed = parse(0, expected_count)
    if len(parsed) != 1:
        raise ValueError("malformed or ambiguous condition list")
    return list(parsed[0])


def _condition_text(state: str, marker: str) -> str:
    lines = state.splitlines()
    prefix = marker + " "
    for line in lines:
        if line.startswith(prefix):
            text = line[len(prefix):]
            return text[:-1] if text.endswith(".") else text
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
            return text[:-1] if text.endswith(".") else text
    raise ValueError(f"condition marker not found: {marker}")


def _conditions(state: str, marker: str, prompt: Mapping[str, Any],
                records: Mapping[str, dict[str, Any]], separator: str,
                expected_count: int) -> list[tuple[str, str]]:
    text = _condition_text(state, marker)
    declared = prompt.get("constraint_attrs")
    if isinstance(declared, dict):
        if (not declared or len(declared) != expected_count
                or any(not isinstance(key, str) or not isinstance(value, str)
                       for key, value in declared.items())):
            raise ValueError("invalid structured constraint_attrs")
        parsed = _parse_conditions(text, attrs=set(declared), separators=(separator,),
                                   expected_count=expected_count)
        if len(parsed) != len(declared) or dict(parsed) != declared:
            raise ValueError("rendered constraints do not match constraint_attrs")
        return parsed
    if declared is not None and (
            not isinstance(declared, list) or len(declared) != expected_count
            or any(not isinstance(key, str) for key in declared)):
        raise ValueError("invalid constraint_attrs declaration")
    attrs = {key for row in records.values() for key in row}
    conditions = _parse_conditions(text, attrs=attrs, separators=(separator,),
                                   expected_count=expected_count)
    if declared is not None and ({key for key, _ in conditions} != set(declared)
                                 or len(conditions) != len(declared)):
        raise ValueError("constraints do not match constraint_attrs")
    return conditions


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
    conditions = _conditions(state, "Intent: pick the single item that satisfies every constraint:",
                             prompt, records, " and ", 2)
    matches = [label for label, attrs in records.items()
               if all(attrs.get(key) == value for key, value in conditions)]
    if len(matches) != 1:
        raise ValueError(f"choice gold is not unique: {matches}")
    expected = matches[0]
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
    statement = statement[len("Statement: "):]
    statement = statement[:-1] if statement.endswith(".") else statement
    negated = statement.startswith("It is false that ")
    if negated:
        statement = statement[len("It is false that "):]
    comparison = " matches more listed attributes than " in statement
    if comparison:
        left_label, remainder = statement.split(" matches more listed attributes than ", 1)
        right_label = remainder.split(":", 1)[0]
        conditions = _conditions(remainder, right_label + ":", prompt, records, " and ", 2)
        left, right = records[left_label], records[right_label]
        expected = sum(left.get(key) == value for key, value in conditions) > sum(
            right.get(key) == value for key, value in conditions)
    else:
        label = statement.split(" has ", 1)[0]
        conditions = _conditions(statement, label + " has", prompt, records, " and ", 2)
        row = records[label]
        expected = all(row.get(key) == value for key, value in conditions)
    if negated:
        expected = not expected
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
    option_count = prompt.get("option_count")
    if isinstance(option_count, bool) or not isinstance(option_count, int) or option_count <= 1:
        raise ValueError("invalid score option_count")
    conditions = _conditions(state, "Conditions:", prompt, records, "; ", option_count - 1)
    row = records[item]
    satisfied = sum(row.get(key) == value for key, value in conditions)
    total = len(conditions)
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


def _check_value(value: Any, check: Any, answer: Any) -> bool:
    if check == "exact_bool_match":
        return type(answer) is bool and answer is value
    if check == "exact_float_match":
        return (type(answer) in (int, float) and math.isfinite(float(answer))
                and round(float(answer), 4) == round(float(value), 4))
    if check == "exact_count_match":
        return type(answer) is int and answer == value
    if check == "exact_percent_match":
        return (type(answer) in (int, float) and math.isfinite(float(answer))
                and round(float(answer), 2) == round(float(value), 2))
    if check == "exact_label_match":
        return type(answer) is str and answer == value
    return False


def check_gold(question: Mapping[str, Any], answer: Any) -> bool:
    """Apply the same explicit type/rounding contract as live generation."""
    gold = question["gold"]
    if gold["kind"] != "program_gold":
        return False
    return _check_value(gold["value"], gold.get("check"), answer)


def select_generations(prompts: Iterable[Mapping[str, Any]],
                       rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Select the highest independently exact attempt, else the highest attempt."""
    prompt_by_id: dict[str, Mapping[str, Any]] = {}
    for prompt in prompts:
        prompt_id = str(prompt.get("prompt_id") or "")
        if not prompt_id or prompt_id in prompt_by_id:
            raise ValueError("prompt IDs are missing or duplicated")
        prompt_by_id[prompt_id] = prompt
    attempts: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        prompt_id = str(row.get("prompt_id") or "")
        attempt = row.get("attempt")
        if (not prompt_id or prompt_id not in prompt_by_id or isinstance(attempt, bool)
                or not isinstance(attempt, int) or attempt < 1):
            raise ValueError("generation row lacks valid prompt_id/attempt")
        expected_hash = hashlib.sha256(str(prompt_by_id[prompt_id]["state"]).encode()).hexdigest()
        if row.get("prompt_sha256") != expected_hash:
            raise ValueError(f"generation prompt hash mismatch: {prompt_id}")
        previous = attempts[prompt_id].get(attempt)
        if previous is not None:
            previous_json = json.dumps(previous, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            row_json = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if row_json != previous_json:
                raise ValueError(f"conflicting duplicate generation attempt: {prompt_id}:{attempt}")
            continue
        attempts[prompt_id][attempt] = row
    latest: dict[str, Mapping[str, Any]] = {}
    exact_ids: set[str] = set()
    exact_attempts: set[tuple[str, int]] = set()
    for prompt_id, by_attempt in attempts.items():
        prompt = prompt_by_id[prompt_id]
        expected = None
        exact_attempt_rows = []
        for attempt, row in by_attempt.items():
            if row.get("status") != "ok":
                continue
            if expected is None:
                expected = recompute_gold(prompt)
            if _check_value(expected, (prompt.get("gold") or {}).get("check"), row.get("answer")):
                exact_attempt_rows.append(row)
                exact_attempts.add((prompt_id, attempt))
        candidates = exact_attempt_rows or list(by_attempt.values())
        selected = max(candidates, key=lambda row: int(row["attempt"]))
        latest[prompt_id] = selected
        if exact_attempt_rows:
            exact_ids.add(prompt_id)
    return {"latest": latest, "exact_ids": exact_ids, "exact_attempts": exact_attempts}


def latest_generations(rows: Iterable[Mapping[str, Any]],
                       prompts: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return select_generations(prompts, rows)["latest"]


def verify_generations(prompts: list[Mapping[str, Any]], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Recompute exact/failed IDs without trusting ledger claims or flags."""
    prompt_ids = {str(row["prompt_id"]) for row in prompts}
    selection = select_generations(prompts, rows)
    latest = selection["latest"]
    if set(latest) != prompt_ids:
        raise ValueError("generation prompt ids do not match prompts.jsonl")
    exact_ids = set(selection["exact_ids"])
    failed_ids = prompt_ids - exact_ids
    return {"exact_ids": exact_ids, "failed_ids": failed_ids, "latest": latest}
