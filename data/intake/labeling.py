"""Task-type and capability labels. ``tool_api`` is an orthogonal tag, not a type."""

from __future__ import annotations

import re
from typing import Any

from data.abilities import classify_question

_TOOL_API = re.compile(
    r"\b(api|endpoint|http[s]?|function call|tool call|json schema|openapi|rest|webhook|parameter|query string|status code)\b",
    re.IGNORECASE,
)


def label_row(rec: dict[str, Any], source_tool_api: bool) -> dict[str, Any]:
    """Return ``{task_type, ability, ability_method, ability_rule, tags, tool_api}``."""
    q = rec["question"]
    ability, method, rule = classify_question(q)
    text = f"{q.get('instructions', '')}\n{rec['state']}"
    tool = source_tool_api or bool(_TOOL_API.search(text))
    tags = ["tool_api"] if tool else []
    return {
        "task_type": q["type"],
        "ability": ability,
        "ability_method": method,
        "ability_rule": rule,
        "tags": tags,
        "tool_api": tool,
    }
