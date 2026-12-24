"""Deterministic question families with programmatic gold.

Each family fixes the question and its canonical DSL check.  The generator only
returns the declared structured answer; verification recomputes gold from the
structured records.  Independent solving, admission, deduplication, and protected
split gates are unchanged.  Family variants use the existing noul/choice/score
row types, so the universal data format does not change.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from typing import Any

from . import dsl


_SHORTEST_NAMES = 'sorted([r["name"] for r in records], key=len)'
_SHORTEST_NAME_CHECK = (
    f"{_SHORTEST_NAMES}[0] if len(records) == 1 or "
    f"len({_SHORTEST_NAMES}[0]) < len({_SHORTEST_NAMES}[1]) else 1 / 0"
)


def shortest_name(records: list[dict[str, Any]]) -> str:
    """Return the unique shortest name, rejecting empty inputs and ties."""
    if not records:
        raise ValueError("shortest_name requires at least one record")
    try:
        value = dsl.evaluate(_SHORTEST_NAME_CHECK, records)
    except dsl.DslError as exc:
        raise ValueError("shortest_name is ambiguous or invalid") from exc
    if not isinstance(value, str):
        raise ValueError("shortest_name did not produce a name")
    return value


@dataclass(frozen=True)
class Family:
    """A fixed question and canonical check for one base task type."""

    name: str
    task: str
    question: str
    check: str


FAMILIES: dict[str, Family] = {
    "shortest_name": Family(
        "shortest_name",
        "choice",
        "Which option names the listed character with the shortest name?",
        _SHORTEST_NAME_CHECK,
    ),
    "numeric_majority": Family(
        "numeric_majority",
        "noul",
        "Are there more listed characters with a numeric value than without one?",
        'sum(1 for r in records if r["numeric_value"] != None) > sum(1 for r in records if r["numeric_value"] == None)',
    ),
    "mirrored_majority": Family(
        "mirrored_majority",
        "noul",
        "Are more listed characters mirrored than not mirrored?",
        'sum(1 for r in records if r["mirrored"]) > sum(1 for r in records if not r["mirrored"])',
    ),
    "letter_fraction": Family(
        "letter_fraction",
        "score",
        "What fraction of the listed characters have a general category beginning with L?",
        'sum(1 for r in records if r["category"][0] == "L") / len(records)',
    ),
    "numeric_fraction": Family(
        "numeric_fraction",
        "score",
        "What fraction of the listed characters have a numeric value?",
        'sum(1 for r in records if r["numeric_value"] != None) / len(records)',
    ),
}


def for_task(task: str, requested: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Return requested family names compatible with a base task."""
    if task not in {"noul", "choice", "score"}:
        raise ValueError(f"unsupported base task for deterministic families: {task}")
    names = tuple(FAMILIES) if requested is None else tuple(requested)
    unknown = set(names) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown deterministic families: {sorted(unknown)}")
    incompatible = [name for name in names if FAMILIES[name].task != task]
    if incompatible:
        raise ValueError(f"families incompatible with task {task}: {incompatible}")
    return names


def _choice_options(prompt: dict[str, Any]) -> dict[str, str]:
    """Build deterministic options, including the programmatic shortest name."""
    from .prompts import option_keys

    count = int(prompt.get("option_count", 4))
    records = prompt["records"]
    if not records:
        raise ValueError("shortest_name requires at least one record")
    names = [r["name"] for r in records]
    if len(set(names)) != len(names):
        raise ValueError("shortest_name requires unique record names")
    target = shortest_name(records)
    values = [target]
    for record in sorted(records, key=lambda r: r["codepoint"]):
        name = record["name"]
        if name not in values:
            values.append(name)
        if len(values) >= count:
            break
    codepoint = 0x0041
    while len(values) < count:
        name = unicodedata.name(chr(codepoint), "")
        if name and name not in values:
            values.append(name)
        codepoint += 1
        if codepoint > 0x10FFFF:
            raise ValueError("unable to construct deterministic distractors")
    return dict(zip(option_keys(count), values[:count]))


def get_spec(prompt: dict[str, Any]) -> dict[str, Any]:
    """Recompute the fixed specification from the prompt's structured records."""
    name = prompt["family"]
    family = FAMILIES[name]
    if prompt["task"] != family.task:
        raise ValueError(f"family {name} requires task {family.task}, got {prompt['task']}")
    spec: dict[str, Any] = {"question": family.question, "check": family.check}
    if family.task == "choice":
        spec["options"] = _choice_options(prompt)
    return spec


def _validate_spec(prompt: dict[str, Any], spec: dict[str, Any]) -> None:
    """Evaluate the canonical check and validate its typed gold before planning."""
    task = prompt["task"]
    value = dsl.evaluate(spec["check"], prompt["records"])
    if task == "noul":
        if not isinstance(value, bool):
            raise ValueError(f"family {prompt['family']} did not produce a boolean gold")
    elif task == "score":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"family {prompt['family']} did not produce a finite score in 0..1")
    else:
        matches = [key for key, text in spec["options"].items() if text == value]
        if len(matches) != 1:
            raise ValueError(f"family {prompt['family']} gold must match exactly one option")


def attach(prompt: dict[str, Any], name: str) -> dict[str, Any]:
    """Attach a compatible family without consuming random state."""
    if name not in FAMILIES:
        raise ValueError(f"unknown deterministic family: {name}")
    if prompt["task"] != FAMILIES[name].task:
        raise ValueError(f"family {name} does not support task {prompt['task']}")
    prompt["family"] = name
    spec = get_spec(prompt)
    _validate_spec(prompt, spec)  # Fail before writing a plan if records cannot support it.
    return prompt


def validate_input(prompt: dict[str, Any], obj: dict[str, Any]) -> str | None:
    """Return a schema error unless the reply preserves the fixed family input."""
    try:
        spec = get_spec(prompt)
    except (KeyError, ValueError) as exc:
        return f"family_spec:{exc}"
    if obj.get("question") != spec["question"]:
        return "family_question_mismatch"
    if obj.get("check") != spec["check"]:
        return "family_check_mismatch"
    if FAMILIES[prompt["family"]].task == "choice" and obj.get("options") != spec["options"]:
        return "family_options_mismatch"
    return None


def build_generation_prompt(prompt: dict[str, Any]) -> str:
    """Ask for a structured declaration of a fixed question and canonical check."""
    from . import prompts as P

    spec = get_spec(prompt)
    task = prompt["task"]
    body = (
        "Answer the fixed deterministic question. Do not rewrite the question, options, or check expression. "
        "The declared answer is not accepted as gold; the check is evaluated over the structured records.\n"
        f"Question: {spec['question']}\n"
    )
    if task == "choice":
        body += "Options (copy exactly):\n" + json.dumps(spec["options"], ensure_ascii=False) + "\n"
        schema = (
            '{"question": "<exact fixed question>", "options": <exact options object>, '
            '"answer": "<one option key>", "check": "<exact required check>"}'
        )
    elif task == "noul":
        schema = '{"question": "<exact fixed question>", "label": true or false, "check": "<exact required check>"}'
    else:
        schema = '{"question": "<exact fixed question>", "score": <number from 0 to 1>, "check": "<exact required check>"}'
    body += f"Required check expression (copy exactly):\n{spec['check']}\n"
    body += P._DIFFICULTY_TEXT[prompt["difficulty"]] + "\n"
    return (
        P._preamble(prompt)
        + body
        + P._DSL_HELP
        + "\n\nRespond with ONLY one JSON object, no markdown:\n"
        + schema
    )
