"""Clean-row contract for position-bias training and gating (torch-free).

A rows file is flat JSONL: ``{"id", "state", "instr", "texts", "gold"}``.
A manifest sidecar binds the file to its digest and to a leakage verdict.
Training refuses a file unless the manifest carries ``leakage_gate == "PASS"``
and a matching ``rows_sha256``.  ``smoke=True`` relaxes only the PASS
requirement (and tags the result), never the V2 refusal or the digest check.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path
from typing import Any

# Canonical V2 and everything derived from it is barred (owner leakage gate).
QUARANTINE_TOKENS = ("canonical_v2", "canonical-v2", "heldout_6400", "dev_800", "dev800", "v2_derived")
V2_SOURCE_VALUES = ("v2", "canonical_v2", "canonical-v2")


class RowsRefused(ValueError):
    pass


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


REQUIRED_CHECKS = ("provenance", "split_disjoint", "exact_overlap", "near_duplicate",
                   "jevbench_overlap", "stsb_sentinels", "protected_hashes")


def _verify_leakage_report(manifest: dict[str, Any]) -> None:
    """Fail closed: a bare ``"PASS"`` string is never enough.

    The manifest must embed the independent V3 leakage report; its verdict is
    re-derived by the eval framework's ``verify_report`` (not the ``result``
    string), every required check must be ``pass``, and the report must bind a
    registry and dev set and name the batch hash.  If the verifier is not
    importable here, training is refused.
    """
    rep = manifest.get("leakage_report")
    if not isinstance(rep, dict):
        raise RowsRefused("manifest lacks an embedded leakage_report")
    if rep.get("schema") != "krino.v3.leakage_gate/1" or rep.get("result") != "PASS":
        raise RowsRefused("leakage_report schema/result is not krino.v3.leakage_gate/1 PASS")
    checks = rep.get("checks", {})
    bad = [c for c in REQUIRED_CHECKS if checks.get(c, {}).get("status") != "pass"]
    if bad:
        raise RowsRefused(f"leakage checks not pass: {bad}")
    binding = rep.get("binding", {})
    registry_bound = bool(binding.get("registry_sha256") and binding.get("dev_set_sha256")
                          and rep.get("train_batch_content_sha256"))
    expected: dict[str, str] = {}
    if not registry_bound:
        # No batch-registry document exists yet: bind on the producer file hashes instead.
        for key, mkey in (("train_file_sha256", "train_sha256"), ("dev_file_sha256", "dev_sha256")):
            if not manifest.get(mkey):
                raise RowsRefused(f"leakage_report is not registry-bound and manifest lacks {mkey}")
            expected[key] = manifest[mkey]
        if not binding.get("protected_item_hashes_sha256"):
            raise RowsRefused("leakage_report does not bind the protected hash list")
    try:
        from model.evaluation.v3_batch.leakage_gate import verify_report
    except ImportError as exc:
        raise RowsRefused("leakage verifier (v3_batch.leakage_gate) is not available; refusing") from exc
    # verify_report RETURNS the problems; an empty list is the only acceptable answer.
    problems = verify_report(rep, expected or None)
    if problems:
        raise RowsRefused(f"leakage_report does not verify: {problems}")


def load_rows(rows_path: str | Path, manifest_path: str | Path, smoke: bool = False) -> dict[str, Any]:
    """Return ``{"rows", "smoke", "rows_sha256", "manifest"}`` or raise :class:`RowsRefused`."""
    raw = Path(rows_path).read_bytes()  # one read: digest and parse the same bytes
    manifest = json.loads(Path(manifest_path).read_text())
    sha = _digest(raw)
    if manifest.get("rows_sha256") != sha:
        raise RowsRefused(f"manifest rows_sha256 does not match the rows file ({sha[:12]})")
    name = f"{rows_path} {manifest_path}".lower()
    if any(tok in name for tok in QUARANTINE_TOKENS):
        raise RowsRefused("path names a quarantined corpus")
    if manifest.get("v2_derived") or str(manifest.get("source", "")).lower() in V2_SOURCE_VALUES:
        raise RowsRefused("manifest marks the rows V2-derived")
    gate = manifest.get("leakage_gate")
    if gate != "PASS" and not smoke:
        raise RowsRefused(f"leakage_gate is {gate!r}; training needs PASS (use smoke for pipeline checks only)")
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    for r in rows:
        for key in ("id", "state", "instr", "texts", "gold"):
            if key not in r:
                raise RowsRefused(f"row {r.get('id')!r} lacks {key!r}")
        src = str(r.get("corpus", r.get("source", ""))).lower()
        if src in V2_SOURCE_VALUES or any(t in src for t in QUARANTINE_TOKENS):
            raise RowsRefused(f"row {r['id']!r} comes from a quarantined corpus")
        if not 0 <= int(r["gold"]) < len(r["texts"]):
            raise RowsRefused(f"row {r['id']!r} gold out of range")
        if len(set(r["texts"])) != len(r["texts"]):
            raise RowsRefused(f"row {r['id']!r} has duplicate candidates")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RowsRefused("duplicate row ids")
    if gate == "PASS":
        _verify_leakage_report(manifest)
    return {"rows": rows, "smoke": gate != "PASS", "rows_sha256": sha, "manifest": manifest}


def split_of(item_id: str, salt: str = "pbtrain-v1", fractions: tuple[float, float] = (0.6, 0.1)) -> str:
    """Deterministic ``train``/``val``/``test`` by id hash; the test part is the protected holdout."""
    u = (zlib.crc32(f"{salt}:{item_id}".encode()) % 10_000) / 10_000
    if u < fractions[0]:
        return "train"
    return "val" if u < fractions[0] + fractions[1] else "test"


def split_rows(rows: list[dict[str, Any]], **kw) -> dict[str, list[dict[str, Any]]]:
    """Split by ``cluster`` when a row has one, so near-duplicates never straddle train and test."""
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in rows:
        if r.get("origin_split") == "dev":  # producer dev pool: never trained on
            out["test"].append(r)
            continue
        out[split_of(str(r.get("cluster") or r["id"]), **kw)].append(r)
    return out


def option_pool(rows: list[dict[str, Any]]) -> list[str]:
    """Distinct candidate texts, for distractor growth, from the given rows only."""
    return sorted({t for r in rows for t in r["texts"] if t.strip()})
