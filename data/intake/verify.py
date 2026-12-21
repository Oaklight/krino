"""CI verifier: re-derive every gate from the files an intake run wrote.

Fail closed. Nothing is trusted from ``manifest.json`` except the declared
file digests; counts, hashes, duplicates and families are recomputed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .families import match_families
from .normalize import norm_sha256
from .quality import screen


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def verify_dir(out: Path) -> list[str]:
    """Return a list of failures; empty means every check passed."""
    errs: list[str] = []
    mpath = out / "manifest.json"
    if not mpath.exists():
        return ["manifest.json missing"]
    m = json.loads(mpath.read_text())
    for name, want in m.get("files_sha256", {}).items():
        f = out / name
        if not f.exists():
            errs.append(f"{name} missing")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != want:
            errs.append(f"{name} sha256 differs from manifest")
    if errs:
        return errs
    rows, meta = _lines(out / "rows.jsonl"), _lines(out / "meta.jsonl")
    if len(rows) != m["rows_written"] or len(meta) != len(rows):
        errs.append(f"row count mismatch: manifest={m['rows_written']} rows={len(rows)} meta={len(meta)}")
    if [r["id"] for r in rows] != [x["id"] for x in meta]:
        errs.append("rows.jsonl and meta.jsonl ids differ")
    if not m.get("gates_passed"):
        errs.append("manifest gates_passed is false")
    protected = set((out / "protected_hashes.txt").read_text().split()) if (out / "protected_hashes.txt").exists() else set()
    if not protected:
        errs.append("protected hash list is empty: protection absent")
    if m.get("canonical_v2", {}).get("used") and not m.get("migration", {}).get("owner_approval"):
        errs.append("canonical V2 rows present without recorded owner approval")
    fam_hits = [x["id"] for x in meta if x.get("benchmark_family") or match_families(x["source"], x.get("source_family"))]
    if m.get("profile") == "train_only":
        protected_fams = {"jevbench", "typed_decisions"}
        if m.get("output_tier") != "train_only_exploratory" or out.name != "train_only_exploratory":
            errs.append("train_only profile must be written to train_only_exploratory/")
        for x in meta:
            fams = {f for f in (x.get("benchmark_family") or "").split(",") if f} | match_families(x["source"], x.get("source_family"))
            if fams and not (x.get("benchmark_derived") and x.get("benchmark_family") and x.get("source_kind") == "benchmark_derivative"):
                errs.append(f"{x['id']}: benchmark-derived row is not tagged")
                break
            if fams & protected_fams:
                errs.append(f"{x['id']}: eval-reference family {sorted(fams & protected_fams)} in a train-only tier")
                break
            if x["source"] == "synthetic":
                errs.append(f"{x['id']}: synthetic row with unresolved generator terms in a train-only tier")
                break
            if x.get("usage") != "train_only_exploratory":
                errs.append(f"{x['id']}: usage tag is not train_only_exploratory")
                break
    elif fam_hits:
        errs.append(f"{len(fam_hits)} rows in a benchmark family, e.g. {fam_hits[0]}")
    by_id = {x["id"]: x for x in meta}
    for r in rows:
        q, lab = r["question"], r["label"]
        kind = r.get("label_kind")
        bad = (
            (q["type"] == "noul" and not isinstance(lab, bool))
            or (q["type"] == "score" and (isinstance(lab, bool) or not isinstance(lab, (int, float)) or (kind is not None and kind != ("level" if float(lab).is_integer() else "fractional"))))
            or (q["type"] == "choice" and (lab not in (q.get("criteria") or {}) or (kind is not None and kind != "option")))
        )
        if bad:
            errs.append(f"{r['id']}: label {lab!r} is not valid for a {q['type']} row (kind {r.get('label_kind')!r})")
            break
    for r in rows:
        h = norm_sha256(r)
        if by_id[r["id"]]["norm_sha256"] != h:
            errs.append(f"{r['id']}: norm_sha256 does not match content")
            break
        if h in protected:
            errs.append(f"{r['id']}: row hash is on the protected list")
            break
        if r.get("split") not in (None, "unassigned") and not m.get("migration"):
            errs.append(f"{r['id']}: split {r['split']!r} assigned at intake")
            break
    _, quarantined, _ = screen([dict(r) for r in rows])
    if quarantined:
        errs.append(f"{len(quarantined)} written rows fail the re-screen, e.g. {quarantined[0][1]}")
    return errs
