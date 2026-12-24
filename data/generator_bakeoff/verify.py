"""Parse generator output and verify it against programmatic gold.

The generator's declared label is never the gold.  The gold is the value of the
generator's own check expression run by :mod:`dsl` over the structured records.  An
item is *verified* when the declared label agrees with that value, the check is not
a constant, and (for choice) exactly one option equals the value.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from . import dsl
from .prompts import option_keys

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_HEDGE_RE = re.compile(r"\b(about|roughly|approximately|around|recent|recently|most|several|many|few)\b", re.I)
_FIELD_LEAK_RE = re.compile(r"\b(records?\[|json|installed_mib|download_mib|observes_dst|january_offset_h|july_offset_h|numeric_value|codepoint)\b", re.I)
_SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(object, strict)``.  ``strict`` means the reply was bare JSON."""
    raw = text.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass
    cleaned = _THINK_RE.sub("", raw).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start = cleaned.find("{")
    if start < 0:
        return None, False
    depth, in_str, esc = 0, False, False
    for i in range(start, len(cleaned)):
        c = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : i + 1])
                except json.JSONDecodeError:
                    return None, False
                return (obj, False) if isinstance(obj, dict) else (None, False)
    return None, False


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def values_equal(a: Any, b: Any) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    except (TypeError, ValueError):
        return _norm(a) == _norm(b)


def _uses_records(expr: str) -> bool:
    tree = ast.parse(expr.strip(), mode="eval")
    return any(isinstance(n, ast.Name) and n.id == "records" for n in ast.walk(tree))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def verify(task: str, prompt: dict[str, Any], obj: dict[str, Any] | None) -> dict[str, Any]:
    """Return a flat verification record.  ``schema_ok`` False means nothing else ran."""
    out: dict[str, Any] = {"schema_ok": False, "schema_error": None}
    if obj is None:
        out["schema_error"] = "no_json_object"
        return out
    if task == "confounders":
        return _verify_confounders(prompt, obj, out)
    if "family" in prompt:
        from . import families

        family_error = families.validate_input(prompt, obj)
        if family_error:
            out["schema_error"] = family_error
            return out
        out["family"] = prompt["family"]
    need = {"noul": ("question", "label", "check"), "choice": ("question", "options", "answer", "check"), "score": ("question", "score", "check")}[task]
    missing = [k for k in need if k not in obj]
    if missing:
        out["schema_error"] = f"missing:{','.join(missing)}"
        return out
    if not isinstance(obj["question"], str) or not obj["question"].strip() or not isinstance(obj["check"], str):
        out["schema_error"] = "bad_field_type"
        return out
    question = obj["question"].strip()
    out.update(question=question, check=obj["check"])
    if task == "noul" and not isinstance(obj["label"], bool):
        out["schema_error"] = "label_not_bool"
        return out
    if task == "score" and (isinstance(obj["score"], bool) or not isinstance(obj["score"], (int, float))):
        out["schema_error"] = "score_not_number"
        return out
    if task == "choice":
        opts = obj["options"]
        expected_keys = option_keys(int(prompt.get("option_count", 4)))
        if not isinstance(opts, dict) or set(opts) != set(expected_keys) or obj["answer"] not in opts:
            out["schema_error"] = "bad_options"
            return out
        if any(isinstance(v, (dict, list, type(None))) for v in opts.values()):
            out["schema_error"] = "bad_option_value"
            return out
        out["options"] = {k: str(opts[k]) for k in expected_keys}
        out["answer"] = obj["answer"]
    out["schema_ok"] = True
    out["hedged"] = bool(_HEDGE_RE.search(question))
    out["field_leak"] = bool(_FIELD_LEAK_RE.search(question))

    try:
        value = dsl.evaluate(obj["check"], prompt["records"])
        out["check_ok"] = True
        out["check_error"] = None
        out["complexity"] = dsl.complexity(obj["check"])
        out["structure"] = dsl.structure_signature(obj["check"])
        out["constant_check"] = not _uses_records(obj["check"])
    except dsl.DslError as exc:
        out.update(check_ok=False, check_error=str(exc)[:120], gold_verified=False)
        return out

    if task == "noul":
        out["gold"] = value if isinstance(value, bool) else None
        out["declared"] = obj["label"]
        out["gold_verified"] = isinstance(value, bool) and value == obj["label"] and not out["constant_check"]
    elif task == "score":
        ok_num = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
        out["gold"] = float(value) if ok_num else None
        out["declared"] = float(obj["score"])
        out["gold_verified"] = bool(ok_num and abs(value - obj["score"]) <= 0.005 and not out["constant_check"])
        out["gold_in_question"] = bool(ok_num and re.search(rf"(?<![\d.]){re.escape(f'{value:g}')}(?![\d])", question))
    else:
        matches = [k for k, v in out["options"].items() if values_equal(v, value)]
        out["gold"] = matches[0] if len(matches) == 1 else None
        out["declared"] = out["answer"]
        out["n_matching_options"] = len(matches)
        out["gold_verified"] = len(matches) == 1 and matches[0] == out["answer"] and not out["constant_check"]
        gold_text = out["options"][out["answer"]]
        out["gold_in_question"] = bool(len(gold_text) >= 3 and re.search(rf"\b{re.escape(gold_text)}\b", question, re.I))
        distractors = [v for k, v in out["options"].items() if k != out["answer"]]
        state_words = _words(prompt["state"])
        out["distractors_distinct"] = len({_norm(v) for v in out["options"].values()}) == len(out["options"])
        out["distractors_grounded"] = sum(1 for v in distractors if _words(v) and _words(v) <= state_words) / max(1, len(distractors))
        numeric = [_is_num(v) for v in out["options"].values()]
        out["options_same_type"] = all(numeric) or not any(numeric)
        out["gold_is_longest"] = len(gold_text) >= max(len(v) for v in out["options"].values()) and out["distractors_distinct"]
    return out


def _is_num(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


_RESTATE = {"yes", "no", "correct", "incorrect", "confirmed", "contradicted", "affirmed", "denied", "positive", "negative"}


def _verify_confounders(prompt: dict[str, Any], obj: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    from .prompts import _load_legacy_confounder_module

    legacy = _load_legacy_confounder_module()
    raw = obj.get("additional_options")
    if not isinstance(raw, dict):
        out["schema_error"] = "no_additional_options"
        return out
    out["schema_ok"] = True
    out["raw_keys"] = len(raw)
    out["exactly_three"] = len(raw) == 3
    valid = {k: v for k, v in raw.items() if isinstance(k, str) and _SNAKE_RE.match(k) and k not in ("true", "false") and isinstance(v, str) and v.strip()}
    out["n_valid"] = len(valid)
    out["all_valid"] = len(valid) == len(raw) == 3
    out["legacy_accepts"] = legacy._parse_augment_response(json.dumps(obj)) is not None
    words_per = [len(v.split()) for v in valid.values()]
    out["length_ok"] = bool(words_per) and all(5 <= w <= 15 for w in words_per)
    out["restates_binary"] = any(_norm(k) in _RESTATE or any(t in _RESTATE for t in _norm(k).split("_")) for k in valid)
    seed = prompt["seed_item"]
    ctx = _words(prompt["state"][:800] + " " + seed["instructions"])
    rel = [len((_words(v) | set(k.split("_"))) & ctx) / max(1, len(_words(v))) for k, v in valid.items()]
    out["relevance"] = sum(rel) / len(rel) if rel else 0.0
    sets = [_words(v) for v in valid.values()]
    sims = [len(a & b) / max(1, len(a | b)) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    out["max_pairwise_overlap"] = max(sims) if sims else 0.0
    out["gold_verified"] = out["all_valid"]  # label is a programmatic input, not generated
    out["options"] = {"true": "The stated condition is confirmed by the available evidence", "false": "The stated condition is contradicted by the available evidence", **valid}
    out["question"] = seed["instructions"]
    out["gold"] = "true" if seed["label"] else "false"
    return out


def score_solver_answer(task: str, item: dict[str, Any], answer: Any) -> bool | None:
    """Did an independent solver reach the programmatic gold?  ``None`` if unparseable."""
    gold = item.get("gold")
    if gold is None:
        return None
    if task == "noul":
        return answer == gold if isinstance(answer, bool) else None
    if task == "score":
        if isinstance(answer, bool) or not isinstance(answer, (int, float)):
            return None
        return abs(float(answer) - gold) <= 0.05
    return answer == gold if isinstance(answer, str) else None
