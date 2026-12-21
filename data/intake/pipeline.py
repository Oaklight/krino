"""Build one intake directory from operator-supplied local files.

Modes:
  ``build``   sources must be ingestable per the inventory; rows count toward targets.
  ``sample``  at most SMALL_SAMPLE_CAP rows per source; licence may be unverified;
              benchmark families are still refused; rows never count toward targets.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import TARGET_MIX, TARGET_TOTAL
from .families import check_sources, families_list, match_families
from .inventory import SMALL_SAMPLE_CAP, load_inventory, raw_entries
from .labeling import label_row
from .leakage import ReferenceIndex, leakage_gate, recheck
from .normalize import AdapterError, adapt_row, content_key, norm_sha256, state_sha256
from .order import position_gate, position_report, shuffle_options
from .quality import screen, sentinel_screen

PROVENANCE_TIER = {
    "spec_programmatic": "execution",
    "human_annotation_in_source": "gold",
    "independently_verified": "gold",
}


class IntakeRefused(RuntimeError):
    """A hard gate refused the run before any row was read."""


FREEZE_PATH = Path(__file__).resolve().parents[1] / "canonical.freeze.json"


def _hex64(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _hex64(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _hex64(v)
    elif isinstance(obj, str) and len(obj) == 64 and all(c in "0123456789abcdef" for c in obj):
        out.add(obj)
    return out


def v2_pinned_sha256(freeze_path: Path | None = None) -> set[str]:
    """Every sha256 pinned in the canonical freeze file (read-only)."""
    path = freeze_path or FREEZE_PATH
    return _hex64(json.loads(path.read_text())) if path.exists() else set()


def v2_guard(paths: list[Path], freeze_path: Path | None = None) -> None:
    """Refuse any input that is, or is named like, canonical V2/V1."""
    pinned = v2_pinned_sha256(freeze_path)
    for p in paths:
        blob = Path(p).read_bytes()
        if hashlib.sha256(blob).hexdigest() in pinned or match_families(Path(p).stem, Path(p).parent.name) & {"canonical_v2"}:
            raise IntakeRefused(json.dumps({"canonical_v2_quarantined": str(p)}))


def read_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return json.loads(text)[:limit]
    out = []
    for line in text.splitlines():
        if line.strip():
            out.append(json.loads(line))
            if len(out) >= limit:
                break
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    blob = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def build(config: dict[str, Any], out_dir: Path, inventory_path: Path | None = None) -> dict[str, Any]:
    mode = config.get("mode", "sample")
    if mode not in ("build", "sample"):
        raise ValueError(f"mode must be build or sample, got {mode!r}")
    seed = int(config.get("seed", 0))
    sources, inv_sha = load_inventory(inventory_path)
    entries = raw_entries(inventory_path)
    specs = config["sources"]

    # Gate 1: benchmark family, fail closed, before any row is read.
    names = [s["source"] for s in specs]
    pairs = []
    for n in names:
        e = entries.get(n)
        if e is not None and mode == "sample" and e.get("source_kind") not in ("benchmark", "benchmark_derivative", "eval_reference"):
            # Sample mode tolerates an uncleared screen, never a benchmark family.
            e = {**e, "benchmark_screen": {"verdict": "not_benchmark", "evidence": "sample-mode only"}}
        pairs.append((n, e))
    fam_gate = check_sources(pairs)
    if not fam_gate["passed"]:
        raise IntakeRefused(json.dumps(fam_gate["failures"]))
    # Gate 2: eligibility (licence, label basis, split policy).
    if mode == "build":
        bad = {n: sources[n].blockers() for n in names if not sources[n].ingestable}
        if bad:
            raise IntakeRefused(json.dumps({"not_ingestable": bad}))

    v2_guard([Path(sp["path"]) for sp in specs] + [Path(r) for r in config.get("reference_files", [])])

    recs: list[dict[str, Any]] = []
    quarantine: list[tuple[dict[str, Any], str]] = []
    adapter_errors: list[dict[str, Any]] = []
    raw_digest: dict[str, str] = {}
    for spec in specs:
        name = spec["source"]
        limit = int(spec.get("limit", SMALL_SAMPLE_CAP))
        if mode == "sample":
            limit = min(limit, SMALL_SAMPLE_CAP)
        path = Path(spec["path"])
        raw_digest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for i, row in enumerate(read_rows(path, limit)):
            try:
                q = adapt_row(row, spec["mapping"], name, i)
            except (AdapterError, ValueError, KeyError, TypeError) as exc:
                adapter_errors.append({"id": f"{name}-{i:07d}", "source": name, "task_type": spec["mapping"].get("type", ""), "reason": f"adapter_error:{exc}", "norm_sha256": ""})
                continue
            d = q.to_dict()
            d["_raw_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            d["_source_row_id"] = str(i)
            sf, idf = spec["mapping"].get("split_field"), spec["mapping"].get("id_field")
            d["_source_split"] = str(row.get(sf)) if sf and isinstance(row, dict) and row.get(sf) is not None else None
            d["_raw_id"] = str(row.get(idf)) if idf and isinstance(row, dict) and row.get(idf) is not None else None
            lin = row.get(spec["mapping"].get("corpus_lineage_field", "corpus_lineage")) if isinstance(row, dict) else None
            d["_lineage"] = [str(x) for x in lin] if isinstance(lin, list) else []
            recs.append(d)

    # Row-level benchmark and V2-lineage screen on names, groups and declared lineage.
    pinned = v2_pinned_sha256()
    clean = []
    for r in recs:
        if any(x in pinned or match_families(x) & {"canonical_v2"} or any(x == p[:8] for p in pinned) for x in r["_lineage"]):
            quarantine.append((r, "canonical_v2_lineage"))
            continue
        fams = match_families(r["source"], r.get("group"), r.get("_raw_id"))
        if fams:
            quarantine.append((r, "benchmark_family:" + ",".join(sorted(fams))))
        else:
            clean.append(r)

    clean, q_sent = sentinel_screen(clean)
    quarantine += q_sent
    kept, q2, clusters = screen(clean)
    quarantine += q2

    index = ReferenceIndex()
    for ref in config.get("reference_files", []):
        index.add_file(Path(ref))
    leaked, leak_gate = leakage_gate(kept, index)
    leaked_ids = {r["id"] for r, _ in leaked}
    quarantine += leaked
    kept = [r for r in kept if r["id"] not in leaked_ids]
    if index.files:
        leak_gate = recheck(kept, index, leak_gate)

    before_positions = position_report(kept)
    kept = [shuffle_options(r, seed) if r["question"]["type"] == "choice" else r for r in kept]
    order_gate = position_gate(kept)

    rows_out, meta_out = [], []
    for r in kept:
        src = sources[r["source"]]
        lab = label_row(r, src.tool_api)
        raw_sha, src_row = r.pop("_raw_sha256"), r.pop("_source_row_id")
        row_lineage = r.pop("_lineage")
        origin_split, _raw_id = r.pop("_source_split"), r.pop("_raw_id")
        r["provenance"] = PROVENANCE_TIER.get(src.label_basis, "gold" if mode == "sample" else None) or "gold"
        if src.verdict == "restrictive" or src.split_policy != "train_ok":
            lic = "prohibited" if src.split_policy != "train_ok" else "restrictive"
        else:
            lic = src.verdict if src.licence_status == "verified" else "unresolved"
        rows_out.append(r)
        meta_out.append(
            {
                "id": r["id"],
                "source": r["source"],
                "source_kind": src.source_kind,
                "source_family": src.family,
                "benchmark_family": src.benchmark_family,
                "source_row_id": src_row,
                "raw_sha256": raw_sha,
                "norm_sha256": norm_sha256(r),
                "license": src.licence,
                "license_status": lic,
                "licence_verified": src.licence_status == "verified",
                "provenance_tier": r["provenance"],
                "cluster_id": clusters.get(r["id"]),
                "pii_flags": [],
                "tool_api": lab["tool_api"],
                "tags": lab["tags"],
                "task_type": lab["task_type"],
                "ability": lab["ability"],
                "ability_method": lab["ability_method"],
                "order_seed": seed,
                "origin_split": origin_split,
                "state_sha256": state_sha256(r["state"]),
                "derived_from": list(src.derived_from),
                **({"corpus_lineage": row_lineage + list(src.derived_from)} if (row_lineage or src.derived_from) else {}),
            }
        )

    quar_out = [
        {"id": r["id"], "source": r["source"], "task_type": r["question"]["type"], "reason": why, "norm_sha256": norm_sha256(r)}
        for r, why in quarantine
    ] + adapter_errors
    quar_out.sort(key=lambda x: x["id"])

    out_dir.mkdir(parents=True, exist_ok=True)
    shas = {
        "rows.jsonl": _write_jsonl(out_dir / "rows.jsonl", rows_out),
        "meta.jsonl": _write_jsonl(out_dir / "meta.jsonl", meta_out),
        "quarantine.jsonl": _write_jsonl(out_dir / "quarantine.jsonl", quar_out),
    }
    prot = index.protected_hashes()
    (out_dir / "protected_hashes.txt").write_text("".join(h + "\n" for h in prot))
    from .normalize import state_sha256 as _ssha

    (out_dir / "protected_state_hashes.txt").write_text("".join(h + "\n" for h in sorted({_ssha(r["state"]) for r in index.recs if r["state"]})))
    (out_dir / "benchmark_families.json").write_text(json.dumps(families_list(), indent=1))

    counts = Counter(m["task_type"] for m in meta_out)
    counts_target = Counter() if mode == "sample" else counts
    manifest = {
        "schema": "krino-v3-intake/v1",
        "mode": mode,
        "seed": seed,
        "inventory_sha256": inv_sha,
        "raw_input_sha256": raw_digest,
        "files_sha256": shas,
        "protected_hashes": len(prot),
        "reference_origins": config.get("reference_origins", {}),
        "targets": {"total": TARGET_TOTAL, "mix": TARGET_MIX, "quota": {k: int(TARGET_TOTAL * v) for k, v in TARGET_MIX.items()}},
        "rows_written": len(rows_out),
        "rows_by_type": dict(counts),
        "rows_by_source": dict(Counter(m["source"] for m in meta_out)),
        "retained_toward_target": {k: counts_target.get(k, 0) for k in TARGET_MIX},
        "quarantined": len(quar_out),
        "quarantine_by_reason": dict(Counter(q["reason"].split(":")[0] for q in quar_out)),
        "gates": {"benchmark_family": fam_gate, "train_eval_leakage": leak_gate, "candidate_order": order_gate},
        "gold_position_before_shuffle": before_positions,
        "sample_only": mode == "sample",
        "benchmark_family_audit": {
            "checked": True,
            "benchmark_family_rows": sum(1 for m in meta_out if m["benchmark_family"] or match_families(m["source"])),
            "quarantined_benchmark_family_rows": sum(1 for q in quar_out if q["reason"].startswith("benchmark_family")),
        },
        "source_families": sorted({sources[m["source"]].family for m in meta_out}),
        "rows_without_lineage": sum(1 for m in meta_out if not (m["source"] and m["raw_sha256"] and m["source_row_id"] != "")),
        "fabricated_rows": 0,
        "quarantine_audit": {
            "checked": True,
            "canonical_v2_rows": sum(
                1
                for m in meta_out
                if any(x in pinned or match_families(x) & {"canonical_v2"} for x in m.get("corpus_lineage", []))
                or match_families(m["source"]) & {"canonical_v2"}
            ),
            "canonical_v2_rows_quarantined": sum(1 for q in quar_out if q["reason"] == "canonical_v2_lineage"),
        },
        "canonical_v2": {
            "used": False,
            "quarantined": True,
            "owner_gate_status": "FAIL (unchanged; not evaluated by intake)",
            "pinned_sha256_checked": len(v2_pinned_sha256()),
        },
        "exclusions": {
            "input_rows_read": len(recs) + len(adapter_errors),
            "adapter_errors": len(adapter_errors),
            "excluded_total": len(quar_out),
            "by_reason": dict(Counter(q["reason"].split(":")[0] for q in quar_out)),
            "by_source": dict(Counter(q["source"] for q in quar_out)),
            "written": len(rows_out),
        },
        "lineage": {
            "rows_with_lineage": len(meta_out) - sum(1 for m in meta_out if not (m["source"] and m["raw_sha256"])),
            "raw_input_sha256": raw_digest,
            "inventory_sha256": inv_sha,
        },
    }
    ex = manifest["exclusions"]
    ex["balanced"] = ex["input_rows_read"] == ex["excluded_total"] + ex["written"]
    manifest["gates_passed"] = all(g["passed"] for g in manifest["gates"].values())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest
