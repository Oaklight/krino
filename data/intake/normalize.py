"""Deterministic normalisation and adapters from raw rows to TypedQuestion.

An adapter maps one raw row (a dict) to a ``TypedQuestion`` using a field
mapping supplied by the operator. Nothing here guesses field names.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

from data.format import TypedQuestion

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200b\u202f\u3000]+")
_BLANKS = re.compile(r"\n{3,}")


def normalise_text(text: Any) -> str:
    """NFKC, drop control chars, unify newlines, collapse spaces, strip."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CONTROL.sub("", s)
    s = _SPACES.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return _BLANKS.sub("\n\n", s).strip()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def content_key(rec: dict[str, Any]) -> str:
    """Hash of the decision content: state, instructions, options. Not the label."""
    q = rec["question"]
    crit = q.get("criteria")
    if isinstance(crit, dict):
        crit = sorted(crit.items())
    # Normalise inside the hash so stored text can stay original (NFKC maps "x²" to "x2").
    return sha256_json([normalise_text(rec["state"]), q.get("type"), normalise_text(q.get("instructions") or ""), crit])


def norm_sha256(rec: dict[str, Any]) -> str:
    return sha256_json([content_key(rec), rec["label"]])


class AdapterError(ValueError):
    """The raw row cannot be mapped under the supplied mapping."""


def _get(row: dict[str, Any], path: str) -> Any:
    cur: Any = row
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise AdapterError(f"missing field {path!r}")
    return cur


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in {"true", "yes", "1", "entailment", "supported"}:
        return True
    if isinstance(v, str) and v.strip().lower() in {"false", "no", "0", "not_entailment", "refuted"}:
        return False
    raise AdapterError(f"not a boolean label: {v!r}")


def adapt_row(
    row: dict[str, Any],
    mapping: dict[str, Any],
    source: str,
    row_index: int,
    split: str = "unassigned",
) -> TypedQuestion:
    """Map one raw row. ``mapping['type']`` selects the task type.

    The output split is always ``unassigned``: a source's own train/test/val
    labels never become V3 splits. Global cluster-first assignment belongs to
    the registry (V2 root cause 1).

    Mapping keys: ``type``; ``state``; ``instructions`` (a literal string) or
    ``instructions_field``; for choice ``options`` (field holding a list or a
    dict) and ``label`` (an index, a key, or the option text); for noul
    ``label``; for score ``levels`` (a literal list of level names) and
    ``label``; optional ``group`` field.
    """
    kind = mapping["type"]
    state = normalise_text(_get(row, mapping["state"]))
    if "instructions_field" in mapping:
        instructions = normalise_text(_get(row, mapping["instructions_field"]))
    else:
        instructions = normalise_text(mapping["instructions"])
    if not state or not instructions:
        raise AdapterError("empty state or instructions")
    group = None
    if mapping.get("group"):
        group = f"{source}:{_get(row, mapping['group'])}"
    rid = f"{source}-{row_index:07d}"

    if kind == "noul":
        return TypedQuestion.noul(rid, state, instructions, _to_bool(_get(row, mapping["label"])), source, split, group)

    if kind == "choice":
        raw = _get(row, mapping["options"])
        if isinstance(raw, dict):
            opts = {normalise_text(k): normalise_text(v) for k, v in raw.items()}
        elif isinstance(raw, list):
            texts = [normalise_text(t) for t in raw]
            opts = {chr(65 + i): t for i, t in enumerate(texts)} if len(texts) <= 26 else {str(i): t for i, t in enumerate(texts)}
        else:
            raise AdapterError("options must be a list or dict")
        lab = _get(row, mapping["label"])
        keys = list(opts)
        if isinstance(lab, int) and not isinstance(lab, bool) and 0 <= lab < len(keys):
            label = keys[lab]
        elif isinstance(lab, str) and normalise_text(lab) in opts:
            label = normalise_text(lab)
        elif isinstance(lab, str) and normalise_text(lab) in opts.values():
            label = next(k for k, v in opts.items() if v == normalise_text(lab))
        else:
            raise AdapterError(f"label {lab!r} not resolvable in options")
        return TypedQuestion.choice(rid, state, instructions, opts, label, source, split, group)

    if kind == "score":
        levels = [normalise_text(x) for x in mapping["levels"]]
        lab = float(_get(row, mapping["label"])) + float(mapping.get("label_offset", 0))
        if not 0.0 <= lab <= len(levels) - 1:
            raise AdapterError(f"score {lab} outside 0..{len(levels) - 1}")
        return TypedQuestion.score(rid, state, instructions, levels, lab, source, split, group)

    raise AdapterError(f"unknown task type {kind!r}")


def state_sha256(state: str) -> str:
    """Eval-side state hash: NFC, casefold, non-word to space, collapse, sha256."""
    t = unicodedata.normalize("NFC", state).casefold()
    t = re.sub(r"\W+", " ", t, flags=re.UNICODE)
    return hashlib.sha256(" ".join(t.split()).encode("utf-8")).hexdigest()
