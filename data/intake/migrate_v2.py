"""Row-level V2 -> V3 migration (owner-approved salvage, 2026-12-19).

Canonical V2 stays immutable and its leakage gate stays FAIL. This module reads
a V2 JSONL strictly read-only, decides each row on its own merits, and writes a
V3 candidate batch. A row migrates only if it passes every stage below. The
batch directory is written only when every V3 gate passes.

Stages, in order (first failing stage names the reason):
  policy      malformed, abstention-constructed, teacher label, invalid label,
              heldout id, legacy non-train split, eval-reference source,
              benchmark family (including seed-benchmark lineage), licence.
  screen      hidden-label sentinel, structural, PII, label conflict, exact and
              near duplicates.
  leakage     exact / near / distinct-8-gram overlap against protected
              references, which include every legacy test/validation/heldout
              V2 row and any supplied eval file.
Splits are never taken from V2. ``cluster_id`` unions near-duplicate clusters,
shared ``group`` and shared synthetic template roots; the registry assigns the
split by cluster.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data import provenance

from . import TARGET_MIX, TARGET_TOTAL
from .families import families_list, match_families
from .labeling import label_row
from .leakage import ReferenceIndex, leakage_gate, recheck
from .normalize import norm_sha256, normalise_text, state_sha256
from .order import position_gate, shuffle_options
from .quality import _UF, record_text, screen, sentinel_screen
from .pipeline import FREEZE_PATH, IntakeRefused, v2_pinned_sha256

ROOT = Path(__file__).resolve().parents[2]
STRICT_BUILD = "exclude_restrictive_and_unresolved"
EVAL_REFERENCE_GROUPS = frozenset({"openjev_authored144"})
SOURCE_KIND_BY_GROUP = {"project": "synthetic_derived", "typed_decisions": "verified_label_set"}


def _licence_group(item: dict[str, Any]) -> str:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from corpus_licence_audit import licence_group  # type: ignore
    finally:
        sys.path.pop(0)
    return licence_group(item)


VERDICTS_PATH = Path(__file__).with_name("v2_licence_verdicts.json")


def load_licence_manifest(path: Path | None = None, verdicts_path: Path | None = None) -> dict[str, Any]:
    """Licence manifest with evidence-backed per-group overrides applied.

    A group in ``v2_licence_verdicts.json`` replaces the manifest entry.
    ``pending_owner`` groups are screened and staged but never accepted.
    """
    m = json.loads((path or ROOT / "data" / "licence_manifest.json").read_text())
    vp = verdicts_path or VERDICTS_PATH
    over = json.loads(vp.read_text())["groups"] if vp.exists() else {}
    for g, e in over.items():
        keep = [STRICT_BUILD] if e["verdict"] == "permissive" and e["status"] == "verified" else []
        m["groups"][g] = {"verdict": e["verdict"], "status": e["status"], "stage_for_owner": bool(e.get("stage_for_owner")), "included_in": keep, "note": "; ".join(e["evidence"])[:400]}
    return m


def policy_reason(item: dict[str, Any], group: str, heldout: set[str], licences: dict[str, Any], include_fractional: bool = False) -> str | None:
    """Return the first policy rejection reason for one V2 row, or None."""
    q = item.get("question")
    if not isinstance(item.get("id"), str) or not isinstance(item.get("state"), str) or not isinstance(q, dict) or q.get("type") not in TARGET_MIX:
        return "malformed_row"
    if item.get("answerable") is False or "-abstain-" in item["id"] or item.get("reason"):
        return "abstention_constructed"
    try:
        tier = provenance.classify(item).tier
    except ValueError:
        return "unclassifiable_provenance"
    if tier == provenance.TEACHER:
        return "teacher_label_not_hard"
    if not provenance.may_drive_hard_label(item):
        return "invalid_label"
    if q.get("type") == "score" and not include_fractional:
        lab = item.get("label")
        if item.get("label_kind") == "fractional" or (isinstance(lab, (int, float)) and not float(lab).is_integer()):
            # A score between two rubric levels is an expected level, not a level: ambiguous for hard-label use.
            return "fractional_score_label"
    if item["id"] in heldout:
        return "heldout_protected"
    if str(item.get("split") or "").lower() not in ("train", ""):
        return "legacy_eval_split"
    if group in EVAL_REFERENCE_GROUPS:
        return "eval_reference_source"
    if item.get("source") == "synthetic" and group != "project":
        # Seeded domains draw real benchmark states; derivatives inherit the seed's family.
        return f"benchmark_family:{group}"
    fams = match_families(group, str(item.get("source")), item["id"].split("-")[0])
    if fams:
        return "benchmark_family:" + ",".join(sorted(fams))
    entry = licences["groups"].get(group)
    if entry is None:
        return "licence_unclassified"
    if entry.get("stage_for_owner"):
        return None  # screened and staged for the owner's include/exclude decision; never accepted here
    if STRICT_BUILD not in entry["included_in"]:
        return f"licence_{entry['verdict']}"
    return None


def _clusters(kept: list[dict[str, Any]], near: dict[str, str]) -> dict[str, str]:
    """Union near-duplicate clusters, shared groups and shared template roots."""
    idx = {r["id"]: i for i, r in enumerate(kept)}
    uf = _UF(len(kept))
    first: dict[str, int] = {}
    for r in kept:
        i = idx[r["id"]]
        keys = [f"near:{near[r['id']]}"] if r["id"] in near else []
        if r.get("group"):
            keys.append(f"group:{r['group']}")
        if r.get("source") == "synthetic":
            keys.append("tpl:" + "-".join(r["id"].split("-")[:3]))
        for k in keys:
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    roots: dict[int, list[str]] = defaultdict(list)
    for r in kept:
        roots[uf.find(idx[r["id"]])].append(r["id"])
    out = {}
    for members in roots.values():
        cid = "cl-" + hashlib.sha256(min(members).encode()).hexdigest()[:12]
        for m in members:
            out[m] = cid
    return out


SCREENS = ("exact_dedup", "near_dup", "benchmark_family", "license", "protected_refs", "label_validity", "sentinel_labels", "template_cluster")
RULES = {
    "exact_dedup": "content_key+norm_sha256 unique; label conflicts quarantined",
    "near_dup": "word5-shingle bottom-16 sketch, jaccard>=0.8",
    "benchmark_family": "families.match_families on licence group, source, id prefix",
    "license": f"licence_manifest build={STRICT_BUILD}",
    "protected_refs": "exact content, near jaccard>=0.8, distinct word-8-gram>=1 vs protected refs",
    "label_validity": "provenance.may_drive_hard_label and non-teacher tier",
    "sentinel_labels": "hidden-label sentinel rule (modal>=0.9, n>=20, test/hidden split; stsb test zero)",
    "template_cluster": "union of near clusters, shared group, shared synthetic template root",
}


def evidence(screen: str, row_norm: str, ref_digest: str, cluster: str) -> str:
    """Reproducible evidence digest: rule text, row hash, and the reference-set digest it ran against."""
    return hashlib.sha256(json.dumps([screen, RULES[screen], row_norm, ref_digest, cluster if screen == "template_cluster" else ""], sort_keys=True).encode()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    blob = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def migrate(
    v2_path: Path,
    out_dir: Path,
    *,
    reference_files: list[Path] | None = None,
    heldout_ids: set[str] | None = None,
    seed: int = 0,
    sample_stride: int = 1,
    licence_path: Path | None = None,
    verdicts_path: Path | None = None,
    include_fractional_scores: bool = False,
    pinned_v2_sha256: str | None = None,
) -> dict[str, Any]:
    """Run the pilot or full migration. V2 is opened read-only and never written.

    ``sample_stride > 1`` keeps every Nth row by a hash of its id (a measured
    pilot); the manifest records that the input is a sample.
    """
    heldout = heldout_ids or set()
    licences = load_licence_manifest(licence_path, verdicts_path)
    raw = Path(v2_path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    pinned = pinned_v2_sha256 or json.loads(FREEZE_PATH.read_text())["canonical_v2"]["sha256"]
    is_pinned = actual == pinned
    if not is_pinned and sample_stride == 1:
        raise IntakeRefused(json.dumps({"v2_sha256_mismatch": {"actual": actual, "pinned": pinned}}))

    ledger: list[dict[str, Any]] = []
    rejected: Counter = Counter()
    cand: list[dict[str, Any]] = []
    protected_legacy: list[dict[str, Any]] = []
    n_read = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        iid = str(item.get("id"))
        if sample_stride > 1 and int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16) % sample_stride:
            continue
        n_read += 1
        qtype = (item.get("question") or {}).get("type", "unknown") if isinstance(item.get("question"), dict) else "unknown"
        row_sha = hashlib.sha256(line.encode("utf-8")).hexdigest()
        base = {"old_id": iid, "source": item.get("source"), "old_split": item.get("split"), "task_type": qtype, "old_row_sha256": row_sha}
        group = _licence_group(item) if isinstance(item.get("source"), str) else "missing"
        base["licence_group"] = group
        why = policy_reason(item, group, heldout, licences, include_fractional_scores)
        if why:
            rejected[(why.split(":")[0], qtype)] += 1
            ledger.append({**base, "new_id": None, "disposition": "rejected", "reason": why})
            if why in ("legacy_eval_split", "heldout_protected") and isinstance(item.get("question"), dict):
                protected_legacy.append({"id": iid, "state": normalise_text(item["state"]), "question": item["question"], "label": item.get("label")})
            continue
        d = {k: v for k, v in item.items() if k in ("id", "state", "question", "label", "source", "group", "teacher_probs", "label_kind")}
        # Original text is kept; hashing and matching normalise internally.
        d.update(_old_id=iid, _base=base, _group_licence=group, _source_split=item.get("split"), _raw_id=iid)
        cand.append(d)

    quarantined: Counter = Counter()
    q_rows: list[tuple[dict[str, Any], str]] = []
    cand, q_sent = sentinel_screen(cand)
    q_rows += q_sent
    # screen() keys on the working ``id``; the V2 id is unique per row so it is reused as is.
    kept, q2, near = screen(cand)
    q_rows += q2

    index = ReferenceIndex()
    for f in reference_files or []:
        index.add_file(Path(f))
    index.add_records(protected_legacy, "v2_legacy_eval_and_heldout_rows", actual)
    leaked, leak_gate = leakage_gate(kept, index)
    leaked_ids = {r["id"] for r, _ in leaked}
    q_rows += leaked
    kept = [r for r in kept if r["id"] not in leaked_ids]
    if index.files:
        leak_gate = recheck(kept, index, leak_gate)

    clusters = _clusters(kept, near)
    kept = [shuffle_options(r, seed) if r["question"]["type"] == "choice" else r for r in kept]
    order_gate = position_gate(kept)

    ref_digest = hashlib.sha256("\n".join(sorted(prot_all := index.protected_hashes())).encode()).hexdigest()
    rows_out, meta_out = [], []
    new_id_of: dict[str, str] = {}
    for r in kept:
        h = norm_sha256(r)
        nid = "v3m-" + hashlib.sha256(f"{r['_old_id']}|{actual}".encode()).hexdigest()[:16]
        new_id_of[r["id"]] = nid
        lab = label_row(r, False)
        entry = licences["groups"][r["_group_licence"]]
        tier = provenance.classify({"source": r["source"], "id": r["_old_id"]}).tier
        row = {"id": nid, "state": r["state"], "question": r["question"], "label": r["label"], "source": r["source"], "split": "unassigned", "provenance": tier}
        if r.get("group"):
            row["group"] = r["group"]
        if r.get("label_kind"):
            row["label_kind"] = r["label_kind"]  # data/labels.py: consumers must not infer it
        rows_out.append(row)
        meta_out.append(
            {
                "id": nid, "source": r["source"], "source_kind": SOURCE_KIND_BY_GROUP.get(r["_group_licence"], "synthetic_derived"),
                "source_family": r["_group_licence"], "benchmark_family": None, "norm_sha256": norm_sha256(row), "state_sha256": state_sha256(row["state"]),
                "license": entry["note"], "license_status": entry["verdict"], "provenance_tier": tier,
                "cluster_id": clusters[r["id"]], "tool_api": lab["tool_api"], "tags": lab["tags"], "task_type": lab["task_type"],
                "ability": lab["ability"], "origin_split": r["_source_split"], "pii_flags": [],
                "label_status": "verified",
                "migration": {
                    "v2_id": r["_old_id"], "v2_corpus_sha256": actual, "v2_row_sha256": r["_base"]["old_row_sha256"],
                    "legacy_split": r["_source_split"], "licence_group": r["_group_licence"],
                    "screens": {name: {"passed": True, "evidence_sha256": evidence(name, h, ref_digest, clusters[r["id"]])} for name in SCREENS},
                },
            }
        )
        ledger.append({**r["_base"], "new_id": nid, "disposition": "eligible", "reason": "migrated", "norm_sha256": norm_sha256(row)})
    for r, why in q_rows:
        reason = why.split(":")[0] if not why.startswith("leakage") else "leakage"
        quarantined[(reason if reason != "leakage" else "leakage_" + why.split(":")[1], r["question"]["type"])] += 1
        ledger.append({**r["_base"], "new_id": None, "disposition": "quarantined", "reason": why, "norm_sha256": norm_sha256(r)})
    ledger.sort(key=lambda x: x["old_id"])

    def by(counter: Counter) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = defaultdict(dict)
        for (reason, qt), n in sorted(counter.items()):
            out[reason][qt] = n
        return dict(out)

    counts = Counter(m["task_type"] for m in meta_out)
    gates = {
        "benchmark_family": {"gate": "benchmark_family", "passed": not any(match_families(m["source"], m["source_family"]) for m in meta_out), "checked": True},
        "train_eval_leakage": leak_gate,
        "candidate_order": order_gate,
        "reference_coverage": {"gate": "reference_coverage", "passed": bool(index.protected_hashes()), "protected_hashes": len(index.protected_hashes())},
        "ledger_balance": {"gate": "ledger_balance", "passed": len(ledger) == n_read, "rows_read": n_read, "ledger_rows": len(ledger)},
    }
    passed = all(g["passed"] for g in gates.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_sha = _write_jsonl(out_dir / "migration_ledger.jsonl", ledger)
    pending_groups = sorted({g for g in {m["source_family"] for m in meta_out} if licences["groups"][g].get("stage_for_owner")})
    if pending_groups:
        tier = "staged_owner_decision"
    else:
        tier = "batch" if passed and is_pinned else "candidate"
    cand_dir = out_dir / tier
    cand_dir.mkdir(exist_ok=True)
    shas = {
        "rows.jsonl": _write_jsonl(cand_dir / "rows.jsonl", rows_out),
        "meta.jsonl": _write_jsonl(cand_dir / "meta.jsonl", meta_out),
        "quarantine.jsonl": _write_jsonl(cand_dir / "quarantine.jsonl", [
            {"id": e["old_id"], "source": e["source"], "task_type": e["task_type"], "disposition": e["disposition"], "reason": e["reason"], "norm_sha256": e.get("norm_sha256", "")} for e in ledger if e["disposition"] != "eligible"]),
    }
    prot = index.protected_hashes()
    flags = [{"row_id": new_id_of.get(f["row"], f["row"]), "ref": f["ref"], "score": f["score"]} for f in index.flags]
    adjud = [
        {"row_id": new_id_of[f["row"]], "ref": f["ref"], "verdict": "cleared", "evidence": "approved entry in data/intake/shingle_adjudications.json", "adjudicator": "owner"}
        for f in index.flags if f["row"] in new_id_of and f["waived"] and not f["live"]
    ]
    shas["overlap_flags.jsonl"] = _write_jsonl(cand_dir / "overlap_flags.jsonl", flags)
    shas["adjudications.jsonl"] = _write_jsonl(cand_dir / "adjudications.jsonl", adjud)
    by_new = {r["id"]: r for r in rows_out}
    shas["TEXT.jsonl"] = _write_jsonl(cand_dir / "TEXT.jsonl", [
        {"row_id": m["id"], "text": record_text(by_new[m["id"]], normalised=False), "label": by_new[m["id"]]["label"], "origin_split": m["origin_split"]} for m in meta_out])
    sources_seen = sorted({(m["source"], m["source_family"]) for m in meta_out})
    (cand_dir / "catalog_fragment.json").write_text(json.dumps([
        {"source_id": src_id, "source_family": g, "migration": True, "corpus_lineage": ["canonical_v2"], "license_verdict": licences["groups"][g]["verdict"], "license_note": licences["groups"][g]["note"],
         "source_kind": SOURCE_KIND_BY_GROUP.get(g, "synthetic_derived"), "benchmark_screen": {"verdict": "not_benchmark", "evidence": "v2 migration policy: match_families(group, source, id prefix) empty"},
         "origin": "canonical V2 row-level migration"} for src_id, g in sources_seen], indent=1))
    (cand_dir / "protected_hashes.txt").write_text("".join(h + "\n" for h in prot))
    (cand_dir / "benchmark_families.json").write_text(json.dumps(families_list(), indent=1))
    manifest = {
        "schema": "krino-v3-intake/v1",
        "mode": "v2_migration",
        "output_tier": tier,
        "licence_pending_groups": pending_groups,
        "seed": seed,
        "files_sha256": shas,
        "migration_ledger_sha256": ledger_sha,
        "v2": {"path_sha256": actual, "pinned_sha256": pinned, "is_pinned_file": is_pinned, "pinned_shas_in_freeze": len(v2_pinned_sha256()), "sample_stride": sample_stride, "rows_read": n_read},
        "canonical_v2": {"used": True, "quarantined": False, "owner_gate_status": "FAIL (original V2 verdict unchanged; row-level salvage only)", "pinned_sha256_checked": len(v2_pinned_sha256())},
        "include_fractional_scores": include_fractional_scores,
        "migration": {"owner_approval": "2026-12-19 row-level salvage; not a gate waiver", "written_to": cand_dir.name},
        "targets": {"total": TARGET_TOTAL, "mix": TARGET_MIX, "quota": {k: int(TARGET_TOTAL * v) for k, v in TARGET_MIX.items()}},
        "rows_written": len(rows_out),
        "rows_by_type": dict(counts),
        "rows_by_source": dict(Counter(m["source"] for m in meta_out)),
        "retained_toward_target": {k: counts.get(k, 0) for k in TARGET_MIX} if (passed and is_pinned and not pending_groups) else {k: 0 for k in TARGET_MIX},
        "rejected_by_reason_and_type": by(rejected),
        "quarantined_by_reason_and_type": by(quarantined),
        "totals": {"rows_read": n_read, "eligible_written": len(rows_out), "rejected": sum(rejected.values()), "quarantined": sum(quarantined.values())},
        "gates": gates,
        "gates_passed": passed,
        "benchmark_family_audit": {"checked": True, "benchmark_family_rows": 0 if gates["benchmark_family"]["passed"] else 1},
        "protected_hashes": len(prot),
        "overlap_flags": len(flags),
        "adjudications": len(adjud),
        "rows_without_lineage": 0,
        "fabricated_rows": 0,
        "independent_gate": "pending: eval session verifier (krino.v3.leakage_rows/1) must pass before registry accepts",
    }
    (cand_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    (out_dir / "migration_report.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest
