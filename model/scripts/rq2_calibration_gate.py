"""Fail-closed calibration-split provenance and leakage gate (contract v1.0).

Before any post-SFT calibrator is fitted, the calibration split must pass this
gate against every forbidden split (training, model-selection, evaluation/test):

* provenance: calibration rows carry calibration split labels
  (``calibration`` / ``calib`` / ``cal``) and required fields, bound to a
  manifest whose ``leakage_gate`` is ``PASS`` and whose recorded content digest
  matches the split source bytes.  Known quarantined V2 plan hashes and any
  manifest marked ``exploratory: true`` or non-PASS are refused.
* leakage: calibration vs each forbidden split is audited for exact id overlap
  (raw and canonical id), ``state_key`` overlap, normalised-state sha256
  overlap, token-5-gram Jaccard >= 0.80 pairs (char-5 reported for each pair),
  and exact option-text overlap.  Role texts (no/yes/true/false) are excluded
  from the option-text hard failure; any other shared option text fails.
* hygiene: duplicate option texts inside the calibration split are flagged and
  excluded from fit-eligible ids (listed explicitly); malformed or empty items,
  duplicate ids, missing required tasks or too few eligible items fail closed.

The gate never fits and never reads forbidden labels beyond audit fields; it
does not mutate inputs.  ``passed`` is true only if every required check is
clean.  Callers must call :func:`assert_gate_passed` (or check ``passed``);
post-calibration refuses any ungated or refused stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

GATE_SCHEMA = "krino.calibration_split_gate/1"
CONTRACT_VERSION = "krino.output_semantics/1.0"
POLARITY_MARK = "\nQuestion: "
OPTION_MARK = "\nDoes this option correctly answer the question?"
CALIBRATION_SPLIT_LABELS = frozenset({"calibration", "calib", "cal"})
ROLE_OPTION_TEXTS = frozenset({"no", "yes", "true", "false"})
VALID_Q_TYPES = ("noul", "choice", "score")
QUARANTINED_SOURCE_SHAS = frozenset(
    {
        "86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da",
        "cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7",
    }
)
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
LEVEL_RE = re.compile(r"Level\s*(\d+)")


class CalibrationGateError(ValueError):
    """Raised when the fail-closed calibration split gate refuses a split."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def norm_text(s: Any) -> str:
    return WS_RE.sub(" ", str(s)).strip().lower()


def norm_state_sha(state: str) -> str:
    return sha256_bytes(norm_text(state).encode("utf-8"))


def canonical_id(rid: str) -> str:
    return rid.split(":", 1)[1] if ":" in rid else rid


def split_digest(items: Sequence[Mapping[str, Any]]) -> str:
    """Content digest of one split's items (ids, states, texts, gold, type)."""
    body = []
    for it in sorted(items, key=lambda x: str(x.get("id"))):
        body.append(
            {
                "id": str(it.get("id")),
                "state": str(it.get("state")),
                "texts": [str(t) for t in it.get("texts", [])],
                "gold": int(it.get("gold", -1)),
                "q_type": str(it.get("q_type")),
            }
        )
    return sha256_bytes(canonical_json(body).encode("utf-8"))


def token5_shingles(state: str) -> set[tuple[str, ...]]:
    toks = TOKEN_RE.findall(norm_text(state))
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def char5_jaccard(a: str, b: str) -> float:
    na, nb = norm_text(a), norm_text(b)
    A = {na[i : i + 5] for i in range(max(0, len(na) - 4))}
    B = {nb[i : i + 5] for i in range(max(0, len(nb) - 4))}
    return len(A & B) / len(A | B) if A | B else 0.0


def near_duplicate_pairs(
    a_states: Mapping[str, str],
    b_states: Mapping[str, str],
    threshold: float = 0.8,
) -> dict[str, Any]:
    """Token-5-gram near-duplicate pairs between two state maps (>= threshold)."""
    b_sh = {k: token5_shingles(v) for k, v in b_states.items()}
    inv: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for bid, sh in b_sh.items():
        for gram in sh:
            inv[gram].append(bid)
    hits: list[dict[str, Any]] = []
    max_j = 0.0
    for aid, a_text in a_states.items():
        ash = token5_shingles(a_text)
        if not ash:
            continue
        counts: dict[str, int] = defaultdict(int)
        for gram in ash:
            for bid in inv.get(gram, ()):
                counts[bid] += 1
        for bid, inter in counts.items():
            bsh = b_sh[bid]
            if inter < 0.75 * min(len(ash), len(bsh)):
                continue
            j = inter / (len(ash) + len(bsh) - inter)
            if j > max_j:
                max_j = j
            if j >= threshold:
                hits.append(
                    {
                        "a": aid,
                        "b": bid,
                        "token5_jaccard": round(j, 4),
                        "char5_jaccard": round(char5_jaccard(a_text, b_states[bid]), 4),
                    }
                )
    hits.sort(key=lambda x: (-x["token5_jaccard"], x["a"], x["b"]))
    return {
        "threshold": threshold,
        "n_pairs_ge_thresh": len(hits),
        "max_jaccard": round(max_j, 4),
        "pairs": hits[:50],
    }


def _parse_prompt_text(text: str) -> tuple[str, str]:
    if not text.startswith("State: "):
        raise ValueError(f"not a judgement prompt: {text[:40]!r}")
    head, sep, rest = text[len("State: ") :].rpartition(POLARITY_MARK)
    if not sep:
        raise ValueError(f"prompt has no {POLARITY_MARK!r} marker: {text[:40]!r}")
    instructions = rest.split("\nAnswer:", 1)[0].rstrip("\n")
    return head, instructions


def _option_of(suffix: str) -> str:
    if not suffix.startswith("Option: "):
        raise ValueError(f"option suffix missing prefix: {suffix[:30]!r}")
    return suffix[len("Option: ") :].split(OPTION_MARK, 1)[0]


def parse_plan_bytes(raw: bytes, *, split: str | None = None) -> dict[str, Any]:
    """Torch-free plan parser returning items plus masked/split counts."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    split_field: str | None = None
    masked_by_split: Counter = Counter()
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = str(rec["row_id"])
        field = (
            "internal_split"
            if "internal_split" in rec
            else "split"
            if "split" in rec
            else None
        )
        if field is None:
            raise ValueError(f"plan record {rid!r} carries no split field")
        if split_field is None:
            split_field = field
        elif field != split_field:
            raise ValueError(f"plan mixes {split_field!r} and {field!r} split fields")
        grouped.setdefault(rid, []).append(rec)
        if rid not in order:
            order.append(rid)
    items: list[dict[str, Any]] = []
    available_splits: Counter = Counter()
    masked_total = 0
    for rid in order:
        unsorted = grouped[rid]
        first_seen = unsorted[0]
        rec_split_seen = str(first_seen.get(split_field or "split", "train"))
        if first_seen.get("answerable") is False:
            masked_total += 1
            masked_by_split[rec_split_seen] += 1
            available_splits[rec_split_seen] += 1
            continue
        recs = sorted(unsorted, key=lambda r: r["option_index"])
        first = recs[0]
        rec_split = str(first.get(split_field or "split", "train"))
        available_splits[rec_split] += 1
        if first.get("answerable") is False:
            masked_total += 1
            masked_by_split[rec_split] += 1
            continue
        if split is not None and rec_split != split:
            continue
        q_type = first["q_type"]
        if q_type not in VALID_Q_TYPES:
            raise ValueError(f"row {rid!r} has unknown q_type {q_type!r}")
        if len(recs) == 1 and q_type == "noul":
            state, instr = _parse_prompt_text(first["suffix"])
            texts, gold = ["no", "yes"], 1 if first["label"] == 1 else 0
        else:
            state, instr = _parse_prompt_text(first["prefix"])
            if q_type == "noul":
                gold_recs = [r for r in recs if r["label"] == 1]
                if len(gold_recs) != 1:
                    raise ValueError(f"noul row {rid!r} does not have one gold option")
                role = gold_recs[0].get("polarity") or gold_recs[0].get("option_role")
                if role not in ("true", "false"):
                    raise ValueError(f"noul row {rid!r} lacks polarity marker")
                texts, gold = ["no", "yes"], 1 if role == "true" else 0
            else:
                texts = [_option_of(r["suffix"]) for r in recs]
                golds = [i for i, r in enumerate(recs) if r["label"] == 1]
                if len(golds) != 1:
                    raise ValueError(f"row {rid!r} does not have one gold option")
                gold = golds[0]
        items.append(
            {
                "id": rid,
                "canonical_id": canonical_id(rid),
                "state": state,
                "instr": instr,
                "texts": texts,
                "gold": gold,
                "q_type": q_type,
                "source": str(first.get("source") or rid.split(":", 1)[0]),
                "split": rec_split,
                "state_key": first.get("state_key"),
                "group": first.get("group"),
                "family": first.get("family"),
            }
        )
    return {
        "items": items,
        "split_field": split_field,
        "available_splits": dict(sorted(available_splits.items())),
        "masked_total": masked_total,
        "masked_by_split": dict(sorted(masked_by_split.items())),
    }


def load_plan_bundle(
    path: str | Path,
    *,
    split: str | None,
    name: str | None = None,
    expected_sha256: str | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    actual = sha256_bytes(raw)
    label = name or p.name
    if expected_sha256 is not None and actual != expected_sha256:
        raise CalibrationGateError(
            f"plan sha mismatch for {label}: expected {expected_sha256}, got {actual}"
        )
    parsed = parse_plan_bytes(raw, split=split)
    return {
        "name": label,
        "split": split,
        "items": parsed["items"],
        "source": {"sha256": actual, "kind": "plan", "name": p.name},
        "manifest": dict(manifest) if manifest is not None else None,
        "split_sha256": split_digest(parsed["items"]),
        "split_field": parsed["split_field"],
        "available_splits": parsed["available_splits"],
        "masked_total": parsed["masked_total"],
        "masked_by_split": parsed["masked_by_split"],
    }


def load_manifest(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_item(item: dict[str, Any], role: str, reasons: list[str]) -> bool:
    rid = item.get("id")
    label = f"{role}:{rid!r}"
    ok = True
    for key in ("id", "state", "texts", "gold", "q_type", "source", "split"):
        if key not in item:
            reasons.append(f"{label} missing required field {key!r}")
            ok = False
    if not ok:
        return False
    if not isinstance(item["id"], str) or not item["id"].strip():
        reasons.append(f"{label} has empty id")
        ok = False
    if not isinstance(item["state"], str) or not item["state"].strip():
        reasons.append(f"{label} has empty state")
        ok = False
    texts = item["texts"]
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(t, str) and t.strip() for t in texts)
    ):
        reasons.append(f"{label} has invalid option texts")
        return False
    if item["q_type"] not in VALID_Q_TYPES:
        reasons.append(f"{label} has unknown q_type {item['q_type']!r}")
        ok = False
    else:
        if item["q_type"] == "noul" and list(texts) != ["no", "yes"]:
            reasons.append(f"{label} noul texts must be ['no','yes']")
            ok = False
        if item["q_type"] == "score":
            levels: list[int] = []
            for t in texts:
                m = LEVEL_RE.search(t)
                if not m:
                    reasons.append(f"{label} score option lacks Level N marker")
                    ok = False
                    break
                levels.append(int(m.group(1)))
            if ok and sorted(levels) != list(range(len(texts))):
                reasons.append(f"{label} score levels must be contiguous 0..L-1")
                ok = False
    gold = item["gold"]
    if (
        not isinstance(gold, int)
        or isinstance(gold, bool)
        or not (0 <= gold < len(texts))
    ):
        reasons.append(f"{label} gold index out of range")
        ok = False
    return ok


def _option_overlap(
    cal_items: Sequence[dict[str, Any]], other_items: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    cal_opts: dict[str, list[str]] = defaultdict(list)
    oth_opts: dict[str, list[str]] = defaultdict(list)
    for it in cal_items:
        for t in it["texts"]:
            cal_opts[norm_text(t)].append(str(it["id"]))
    for it in other_items:
        for t in it["texts"]:
            oth_opts[norm_text(t)].append(str(it["id"]))
    hits = sorted(set(cal_opts) & set(oth_opts))
    non_role = sorted(x for x in hits if x not in ROLE_OPTION_TEXTS)
    return {
        "n": len(hits),
        "examples": hits[:20],
        "non_role_n": len(non_role),
        "non_role_examples": non_role[:20],
        "role_only_n": len(hits) - len(non_role),
    }


def _compare_cal_to_other(
    cal_items: Sequence[dict[str, Any]],
    other_items: Sequence[dict[str, Any]],
    near_dup_threshold: float,
) -> dict[str, Any]:
    cal_ids = {str(i["id"]) for i in cal_items}
    oth_ids = {str(i["id"]) for i in other_items}
    id_hits = sorted(cal_ids & oth_ids)
    cal_canon = {canonical_id(str(i["id"])) for i in cal_items}
    oth_canon = {canonical_id(str(i["id"])) for i in other_items}
    canon_hits = sorted(cal_canon & oth_canon)

    cal_sk = {str(i.get("state_key")) for i in cal_items if i.get("state_key")}
    oth_sk = {str(i.get("state_key")) for i in other_items if i.get("state_key")}
    sk_hits = sorted(cal_sk & oth_sk)

    cal_state_sha = {str(i["id"]): norm_state_sha(i["state"]) for i in cal_items}
    oth_state_sha = {str(i["id"]): norm_state_sha(i["state"]) for i in other_items}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for oid, h in oth_state_sha.items():
        by_hash[h].append(oid)
    state_hits: list[list[str]] = []
    for cid, h in cal_state_sha.items():
        state_hits.extend([cid, oid] for oid in by_hash.get(h, ()))
    state_hits.sort()

    cal_states = {str(i["id"]): str(i["state"]) for i in cal_items}
    oth_states = {str(i["id"]): str(i["state"]) for i in other_items}
    near = near_duplicate_pairs(cal_states, oth_states, threshold=near_dup_threshold)
    opts = _option_overlap(cal_items, other_items)
    return {
        "id_overlap": {"n": len(id_hits), "examples": id_hits[:20]},
        "canonical_id_overlap": {"n": len(canon_hits), "examples": canon_hits[:20]},
        "state_key_overlap": {"n": len(sk_hits), "examples": sk_hits[:20]},
        "state_sha256_overlap": {"n": len(state_hits), "examples": state_hits[:20]},
        "option_text_overlap": opts,
        "token_5gram_jaccard": near,
    }


def _forbidden_failures(role: str, info: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for key, label in (
        ("id_overlap", "exact id"),
        ("canonical_id_overlap", "canonical id"),
        ("state_key_overlap", "state_key"),
        ("state_sha256_overlap", "normalised state sha256"),
    ):
        if info[key]["n"]:
            reasons.append(
                f"calibration vs {role}: {info[key]['n']} {label} overlap(s), examples {info[key]['examples'][:5]}"
            )
    near = info["token_5gram_jaccard"]
    if near["n_pairs_ge_thresh"]:
        reasons.append(
            f"calibration vs {role}: {near['n_pairs_ge_thresh']} token-5gram near-duplicate pair(s) "
            f">= {near['threshold']}, examples {near['pairs'][:5]}"
        )
    opts = info["option_text_overlap"]
    if opts["non_role_n"]:
        reasons.append(
            f"calibration vs {role}: {opts['non_role_n']} non-role option-text overlap(s), "
            f"examples {opts['non_role_examples'][:5]}"
        )
    return reasons


def _provenance_reasons(
    cal: Mapping[str, Any], require_gate_pass: bool = True
) -> tuple[list[str], dict[str, Any]]:
    reasons: list[str] = []
    source = cal.get("source") or {}
    sha = source.get("sha256") if isinstance(source, Mapping) else None
    manifest = cal.get("manifest")
    manifest_sha = (
        sha256_bytes(canonical_json(manifest).encode("utf-8"))
        if isinstance(manifest, Mapping)
        else None
    )
    info: dict[str, Any] = {
        "name": cal.get("name"),
        "source_sha256": sha,
        "manifest_sha256": manifest_sha,
        "manifest_leakage_gate": None,
        "manifest_digest_keys": {},
    }
    if not isinstance(sha, str) or len(sha) != 64:
        reasons.append("calibration source sha256 missing or malformed")
    if sha in QUARANTINED_SOURCE_SHAS:
        reasons.append(
            "calibration source is a quarantined V2-derived plan (leakage gate FAIL)"
        )
    if not isinstance(manifest, Mapping):
        reasons.append(
            "calibration manifest required (leakage_gate PASS + content digest)"
        )
        return reasons, info
    gate_val = manifest.get("leakage_gate")
    info["manifest_leakage_gate"] = gate_val
    if manifest.get("exploratory") is True:
        reasons.append("calibration manifest is marked exploratory")
    digest_keys = {
        k: manifest[k]
        for k in ("plan_sha256", "rows_sha256", "sha256")
        if isinstance(manifest.get(k), str)
    }
    info["manifest_digest_keys"] = digest_keys
    if not digest_keys:
        reasons.append("calibration manifest has no bound content digest")
    else:
        for k, v in digest_keys.items():
            if sha is not None and v != sha:
                reasons.append(
                    f"calibration manifest {k} does not match source sha256"
                )
    if require_gate_pass:
        if not isinstance(gate_val, str) or gate_val.strip().upper() != "PASS":
            reasons.append(
                f"calibration manifest leakage_gate must be PASS, got {gate_val!r}"
            )
    else:
        pass
    return reasons, info


def _split_fields(
    items: Sequence[Mapping[str, Any]], role: str, reasons: list[str]
) -> None:
    for item in items:
        if role == "calibration":
            if item.get("split") not in CALIBRATION_SPLIT_LABELS:
                reasons.append(
                    f"calibration item {item.get('id')!r} has split {item.get('split')!r}; "
                    f"expected one of {sorted(CALIBRATION_SPLIT_LABELS)}"
                )
                break
        elif item.get("split") in CALIBRATION_SPLIT_LABELS:
            reasons.append(
                f"forbidden {role} item {item.get('id')!r} carries calibration split label"
            )
            break


def audit_calibration_split(
    cal_bundle: Mapping[str, Any],
    forbidden: Mapping[str, Mapping[str, Any]],
    *,
    near_dup_threshold: float = 0.8,
    min_items_per_task: int = 1,
    required_tasks: Sequence[str] = VALID_Q_TYPES,
    require_gate_pass: bool = True,
) -> dict[str, Any]:
    """Audit calibration provenance and leakage against forbidden splits.

    Returns a deterministic report with ``passed`` and ``status``.  Never
    raises for a refused split; malformed inputs become reasons and a refused
    report.  ``assert_gate_passed`` converts a refusal to an exception.
    """
    reasons: list[str] = []
    if not isinstance(cal_bundle, Mapping):
        reasons.append("calibration bundle missing or not a mapping")
        cal_bundle = {}
    cal = dict(cal_bundle or {})
    cal_items = list(cal.get("items") or [])
    prov_reasons, prov_info = _provenance_reasons(
        cal, require_gate_pass=require_gate_pass
    )
    reasons.extend(prov_reasons)
    if not cal_items:
        reasons.append("calibration split has zero items")
    _split_fields(cal_items, "calibration", reasons)
    seen_ids: set[str] = set()
    seen_canon: set[str] = set()
    duplicate_option_ids: list[str] = []
    for item in cal_items:
        _validate_item(item, "calibration", reasons)
        rid = str(item.get("id"))
        if rid in seen_ids:
            reasons.append(f"calibration duplicate id {rid!r}")
        seen_ids.add(rid)
        cid = canonical_id(rid)
        if cid in seen_canon:
            reasons.append(f"calibration duplicate canonical id {cid!r}")
        seen_canon.add(cid)
        texts = item.get("texts") or []
        if isinstance(texts, list) and len(set(texts)) != len(texts):
            duplicate_option_ids.append(rid)
    duplicate_option_ids = sorted(set(duplicate_option_ids))
    excluded = set(duplicate_option_ids)
    cal_split_sha = split_digest(cal_items) if cal_items else None
    eligible = [i for i in cal_items if str(i.get("id")) not in excluded]
    per_task_eligible = dict(Counter(str(i.get("q_type")) for i in eligible))
    per_task_excluded = dict(
        Counter(str(i.get("q_type")) for i in cal_items if str(i.get("id")) in excluded)
    )
    for task in required_tasks:
        if per_task_eligible.get(task, 0) < min_items_per_task:
            reasons.append(
                f"calibration split has {per_task_eligible.get(task, 0)} eligible "
                f"{task} item(s), need at least {min_items_per_task}"
            )

    if "train" not in forbidden:
        reasons.append("forbidden split role 'train' is required")
    if "eval" not in forbidden and "test" not in forbidden:
        reasons.append("forbidden split role 'eval' or 'test' is required")
    forbidden_report: dict[str, Any] = {}
    for role in sorted(forbidden):
        bundle = forbidden[role] or {}
        other_items = list(bundle.get("items") or [])
        local_reasons: list[str] = []
        if not isinstance(bundle, Mapping):
            local_reasons.append(f"forbidden {role}: bundle missing")
        source = bundle.get("source") or {}
        osha = source.get("sha256")
        if not isinstance(osha, str) or len(osha) != 64:
            local_reasons.append(f"forbidden {role}: source sha256 missing or malformed")
        if not other_items:
            local_reasons.append(f"forbidden {role}: split has zero items")
        other_split_sha = split_digest(other_items) if other_items else None
        if cal_split_sha is not None and other_split_sha == cal_split_sha:
            local_reasons.append(
                f"forbidden {role}: split content digest equals calibration split digest"
            )
        for item in other_items:
            _validate_item(item, f"forbidden:{role}", local_reasons)
        _split_fields(other_items, role, local_reasons)
        checks = _compare_cal_to_other(cal_items, other_items, near_dup_threshold)
        local_reasons.extend(_forbidden_failures(role, checks))
        forbidden_report[role] = {
            "name": bundle.get("name"),
            "source_sha256": osha,
            "same_source_file_as_calibration": bool(
                osha and osha == prov_info.get("source_sha256")
            ),
            "split_sha256": other_split_sha,
            "n_items": len(other_items),
            "manifest_leakage_gate": (bundle.get("manifest") or {}).get("leakage_gate")
            if isinstance(bundle.get("manifest"), Mapping)
            else None,
            "checks": checks,
            "passed": not local_reasons,
            "reasons": local_reasons,
        }
        reasons.extend(local_reasons)

    masked_by_split = cal.get("masked_by_split") or {}
    masked_cal = sum(
        int(masked_by_split.get(label, 0)) for label in CALIBRATION_SPLIT_LABELS
    )
    report: dict[str, Any] = {
        "schema": GATE_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "status": "PASS" if not reasons else "REFUSED",
        "passed": not reasons,
        "reasons": reasons,
        "policy": {
            "near_dup_threshold": near_dup_threshold,
            "calibration_split_labels": sorted(CALIBRATION_SPLIT_LABELS),
            "role_option_texts_exempt_from_option_overlap_failure": sorted(
                ROLE_OPTION_TEXTS
            ),
            "required_forbidden_roles": ["train", "eval|test"],
            "required_tasks": list(required_tasks),
            "min_items_per_task": min_items_per_task,
            "duplicate_option_texts": "flagged, excluded from fit-eligible ids, listed",
            "manifest_requires_leakage_gate": "PASS",
            "quarantined_source_shas": sorted(QUARANTINED_SOURCE_SHAS),
        },
        "calibration": {
            **prov_info,
            "split_sha256": cal_split_sha,
            "split_field": cal.get("split_field"),
            "available_splits": cal.get("available_splits"),
            "n_items": len(cal_items),
            "masked_answerable_false": masked_cal,
            "masked_total_plan": cal.get("masked_total"),
            "duplicate_option_text_ids": duplicate_option_ids,
            "excluded_duplicate_option_ids": duplicate_option_ids,
            "per_task_counts": dict(Counter(str(i.get("q_type")) for i in cal_items)),
            "per_task_eligible": per_task_eligible,
            "per_task_excluded": per_task_excluded,
            "eligible_ids": sorted(str(i["id"]) for i in eligible),
            "n_eligible": len(eligible),
        },
        "forbidden": forbidden_report,
    }
    report["report_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    return report


def verify_report_digest(report: Mapping[str, Any]) -> bool:
    if not isinstance(report, Mapping):
        return False
    recorded = report.get("report_sha256")
    if not isinstance(recorded, str):
        return False
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    return sha256_bytes(canonical_json(body).encode("utf-8")) == recorded


def assert_gate_passed(report: Mapping[str, Any]) -> None:
    if not isinstance(report, Mapping):
        raise CalibrationGateError("calibration gate report missing")
    if report.get("schema") != GATE_SCHEMA:
        raise CalibrationGateError(
            f"unexpected gate schema {report.get('schema')!r}, need {GATE_SCHEMA!r}"
        )
    if not verify_report_digest(report):
        raise CalibrationGateError("calibration gate report digest is missing or invalid")
    if report.get("passed") is not True or report.get("status") != "PASS":
        reasons = report.get("reasons") or ["gate did not pass"]
        raise CalibrationGateError(
            "calibration split refused (fail-closed): " + "; ".join(map(str, reasons))
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal-plan", type=Path, required=True)
    p.add_argument("--cal-manifest", type=Path, required=True)
    p.add_argument("--train-plan", type=Path, required=True)
    p.add_argument("--eval-plan", type=Path, required=True)
    p.add_argument("--model-selection-plan", type=Path, default=None)
    p.add_argument("--cal-split", default="calibration")
    p.add_argument("--train-split", default="train")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--model-selection-split", default="model_selection")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--near-dup-threshold", type=float, default=0.8)
    p.add_argument("--min-items-per-task", type=int, default=1)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    def _label(path: Path) -> str:
        return f"{path.parent.name}/{path.name}"

    cal_bundle = load_plan_bundle(
        a.cal_plan,
        split=a.cal_split,
        name=_label(a.cal_plan),
        manifest=load_manifest(a.cal_manifest),
    )
    forbidden: dict[str, dict[str, Any]] = {
        "train": load_plan_bundle(
            a.train_plan, split=a.train_split, name=_label(a.train_plan)
        ),
        "eval": load_plan_bundle(
            a.eval_plan, split=a.eval_split, name=_label(a.eval_plan)
        ),
    }
    if a.model_selection_plan is not None:
        forbidden["model_selection"] = load_plan_bundle(
            a.model_selection_plan,
            split=a.model_selection_split,
            name=_label(a.model_selection_plan),
        )
    report = audit_calibration_split(
        cal_bundle,
        forbidden,
        near_dup_threshold=a.near_dup_threshold,
        min_items_per_task=a.min_items_per_task,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(
        json.dumps(
            {
                "status": report["status"],
                "passed": report["passed"],
                "reasons": report["reasons"],
                "report_sha256": report["report_sha256"],
            },
            indent=1,
        )
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
