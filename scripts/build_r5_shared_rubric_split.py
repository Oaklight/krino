#!/usr/bin/env python3
"""Build an R5-ready shared-rubric four-role V3 candidate (CPU-only).

This builder leaves the existing clean-V3 four-role split, plans, and gate
report untouched.  It derives a new calibration/eval allocation from the
existing calibration+eval plan bytes:

* every synthetic group (family) is assigned wholly to one role; for the four
  shared-rubric domains, families are ranked by a deterministic SHA-256 key
  and split ceil(n/2) to calibration / floor(n/2) to eval;
* all noul/choice rows of a group follow the group;
* score rows are kept only when their rubric id is the domain-wide shared
  rubric repeated across groups (the old rare per-group score rubrics cannot
  reach the R5 minimum of 200 items per scale and are excluded from this
  calibration/eval candidate);
* train and model_selection plans/manifests are copied byte-identically.

Calibration/eval manifests are written truthfully with leakage_gate
UNVERIFIED; an independent leakage/provenance audit must bind the new plan
hashes before setting PASS and rerunning the calibration gate.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.scripts import rq2_calibration_gate as gate  # noqa: E402
from model.scripts import rq2_post_calibration as pc  # noqa: E402

KEY_PREFIX = b"r5-shared-rubric-v1:"
SHARED_MIN = pc.PREREG_MIN_SCORE_SCALE_ITEMS


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _group_rank(group: str) -> str:
    return hashlib.sha256(KEY_PREFIX + group.encode("utf-8")).hexdigest()


def _load_old_items(plan_path: Path, role: str) -> list[dict]:
    return gate.parse_plan_bytes(Path(plan_path).read_bytes(), split=role)["items"]


def _shared_ids_by_family(items: list[dict]) -> dict[str, set[str]]:
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for it in items:
        if it.get("q_type") == "score":
            counts[str(it["family"])][pc.score_rubric_id(it["texts"])] += 1
    out: dict[str, set[str]] = {}
    for family, counter in sorted(counts.items()):
        eligible = {sid for sid, n in counter.items() if n >= SHARED_MIN}
        if len(eligible) != 1:
            raise SystemExit(
                f"family {family!r} has {len(eligible)} scales >= {SHARED_MIN}, expected 1"
            )
        out[family] = eligible
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-cal-plan", type=Path, required=True)
    ap.add_argument("--old-eval-plan", type=Path, required=True)
    ap.add_argument("--train-plan", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--model-selection-plan", type=Path, required=True)
    ap.add_argument("--model-selection-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--old-cal-manifest", type=Path, default=None)
    ap.add_argument("--old-eval-manifest", type=Path, default=None)
    ap.add_argument("--old-gate-report", type=Path, default=None)
    a = ap.parse_args(argv)

    old_cal_items = _load_old_items(a.old_cal_plan, "calibration")
    old_eval_items = _load_old_items(a.old_eval_plan, "eval")
    old_items = old_cal_items + old_eval_items
    shared_by_family = _shared_ids_by_family(old_items)
    score_sid = {
        str(it["id"]): pc.score_rubric_id(it["texts"])
        for it in old_items
        if it.get("q_type") == "score"
    }
    drop_score_ids = {
        str(it["id"])
        for it in old_items
        if it.get("q_type") == "score"
        and score_sid[str(it["id"])] not in shared_by_family[str(it["family"])]
    }
    group_family: dict[str, str] = {}
    for it in old_items:
        group = str(it["group"])
        fam = str(it["family"])
        if group in group_family and group_family[group] != fam:
            raise SystemExit(f"group {group!r} maps to multiple families")
        group_family[group] = fam

    groups_by_family: dict[str, list[str]] = collections.defaultdict(list)
    for group, fam in sorted(group_family.items()):
        groups_by_family[fam].append(group)
    group_role: dict[str, str] = {}
    for fam, groups in sorted(groups_by_family.items()):
        ranked = sorted(groups, key=_group_rank)
        n_cal = (len(ranked) + 1) // 2
        for idx, group in enumerate(ranked):
            group_role[group] = "calibration" if idx < n_cal else "eval"

    # Option-text overlap is judged per role: a non-role option text repeated
    # across groups that land in different roles would fail the gate.  Exclude
    # choice/noul rows carrying such a text; role words no/yes/true/false are
    # exempt exactly as in the gate.  Noul role texts are exempt, so this drops
    # choice rows only.
    text_roles: dict[str, set[str]] = collections.defaultdict(set)
    for it in old_items:
        if it.get("q_type") not in ("choice", "noul"):
            continue
        role = group_role[str(it["group"])]
        for text in it["texts"]:
            norm = gate.norm_text(text)
            if norm not in gate.ROLE_OPTION_TEXTS:
                text_roles[norm].add(role)
    conflict_option_texts = {text for text, roles in text_roles.items() if len(roles) > 1}
    drop_option_ids = {
        str(it["id"])
        for it in old_items
        if it.get("q_type") in ("choice", "noul")
        and any(
            gate.norm_text(text) not in gate.ROLE_OPTION_TEXTS
            and gate.norm_text(text) in conflict_option_texts
            for text in it["texts"]
        )
    }

    a.out_dir.mkdir(parents=True, exist_ok=True)
    plans_dir = a.out_dir / "plans"
    manifests_dir = a.out_dir / "manifests"
    reports_dir = a.out_dir / "reports"
    for d in (plans_dir, manifests_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy unchanged train/model_selection bytes exactly.
    for src, dst in (
        (a.train_plan, plans_dir / "v3_train_plan.jsonl"),
        (a.model_selection_plan, plans_dir / "v3_model_selection_plan.jsonl"),
        (a.train_manifest, manifests_dir / "train_manifest.json"),
        (a.model_selection_manifest, manifests_dir / "model_selection_manifest.json"),
    ):
        if Path(src).resolve() != Path(dst).resolve():
            shutil.copyfile(src, dst)

    out_paths = {
        "calibration": plans_dir / "v3_calibration_plan.jsonl",
        "eval": plans_dir / "v3_eval_plan.jsonl",
    }
    open_files = {role: path.open("wb") for role, path in out_paths.items()}
    stats = {
        role: {
            "rows": set(),
            "records": 0,
            "q_type_prompts": collections.Counter(),
            "groups": set(),
            "families": collections.Counter(),
            "score_scales": collections.Counter(),
            "dropped_score_rows": set(),
            "dropped_option_rows": set(),
        }
        for role in ("calibration", "eval")
    }
    try:
        for role, path in (
            ("calibration", a.old_cal_plan),
            ("eval", a.old_eval_plan),
        ):
            with Path(path).open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    group = str(rec.get("group"))
                    family = str(rec.get("family"))
                    if group not in group_role:
                        raise SystemExit(f"unknown group {group!r} in {path}")
                    rid = str(rec["row_id"])
                    new_role = group_role[group]
                    if rec.get("q_type") == "score" and rid in drop_score_ids:
                        stats[new_role]["dropped_score_rows"].add(rid)
                        continue
                    if rec.get("q_type") in ("choice", "noul") and rid in drop_option_ids:
                        stats[new_role]["dropped_option_rows"].add(rid)
                        continue
                    rec["split"] = new_role
                    if "internal_split" in rec:
                        rec["internal_split"] = new_role
                    out_files = open_files[new_role]
                    out_files.write(
                        (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                    )
                    st = stats[new_role]
                    st["records"] += 1
                    st["q_type_prompts"][str(rec["q_type"])] += 1
                    st["groups"].add(group)
                    st["families"][family] += 1
                    if rid not in st["rows"]:
                        st["rows"].add(rid)
                        if rec.get("q_type") == "score":
                            st["score_scales"][score_sid[rid]] += 1
    finally:
        for fh in open_files.values():
            fh.close()

    role_assignment = {
        "schema": "krino.r5_shared_rubric_role_assignment/1",
        "algorithm": "per-domain whole-group SHA-256 rank; ceil half calibration, floor half eval; group rows kept whole; only domain-shared score rubrics retained",
        "hash_key_prefix": KEY_PREFIX.decode(),
        "min_score_scale_items": SHARED_MIN,
        "shared_rubric_ids_by_family": {
            fam: sorted(ids) for fam, ids in sorted(shared_by_family.items())
        },
        "old_plan_sha256": {
            "calibration": _sha_file(a.old_cal_plan),
            "eval": _sha_file(a.old_eval_plan),
        },
        "group_role": dict(sorted(group_role.items())),
        "group_counts": {
            role: sum(1 for v in group_role.values() if v == role)
            for role in ("calibration", "eval")
        },
        "group_counts_by_family": {
            fam: {
                role: sum(1 for g in groups if group_role[g] == role)
                for role in ("calibration", "eval")
            }
            for fam, groups in sorted(groups_by_family.items())
        },
        "option_filter": {
            "normalization": "gate.norm_text; gate.ROLE_OPTION_TEXTS exempt",
            "conflict_option_text_count": len(conflict_option_texts),
            "dropped_rows": len(drop_option_ids),
            "dropped_row_q_types": dict(
                sorted(
                    collections.Counter(
                        str(it["q_type"])
                        for it in old_items
                        if str(it["id"]) in drop_option_ids
                    ).items()
                )
            ),
            "rule": "exclude choice/noul rows with any non-role option text appearing in groups assigned to more than one role",
        },
    }
    role_assignment_path = a.out_dir / "role_assignment_r5.json"
    role_assignment_path.write_text(
        json.dumps(role_assignment, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    ra_sha = _sha_file(role_assignment_path)
    builder_sha = _sha_file(Path(__file__))

    old_manifests = {}
    for role, path in (("calibration", a.old_cal_manifest), ("eval", a.old_eval_manifest)):
        if path is not None:
            old_manifests[role] = json.loads(Path(path).read_text(encoding="utf-8"))
    source_corpus = None
    for m in old_manifests.values():
        if m.get("source_corpus"):
            source_corpus = m["source_corpus"]
            break

    plan_info = {}
    for role in ("calibration", "eval"):
        st = stats[role]
        path = out_paths[role]
        rows = len(st["rows"])
        records = st["records"]
        plan_sha = _sha_file(path)
        plan_bytes = path.stat().st_size
        plan_info[role] = {
            "path": f"plans/{path.name}",
            "sha256": plan_sha,
            "bytes": plan_bytes,
            "records": records,
            "rows": rows,
            "groups": len(st["groups"]),
        }
        # Populate per-task row counts from parsed output plan.
        parsed = gate.parse_plan_bytes(path.read_bytes(), split=role)["items"]
        q_rows = collections.Counter(str(it["q_type"]) for it in parsed)
        scale_counts = collections.Counter(
            pc.score_rubric_id(it["texts"])
            for it in parsed
            if it.get("q_type") == "score"
        )
        plan_info[role]["q_type_rows"] = dict(sorted(q_rows.items()))
        plan_info[role]["score_scale_counts"] = dict(sorted(scale_counts.items()))
        plan_info[role]["groups_detail"] = len({str(it["group"]) for it in parsed})
        # Manifest matching the existing role-manifest schema, truthful UNVERIFIED.
        manifest = {
            "schema": "krino.calibration_role_manifest/1",
            "role": role,
            "plan_file": path.name,
            "plan_split": role,
            "plan_split_field": "split",
            "plan_rows": rows,
            "plan_records": records,
            "plan_bytes": plan_bytes,
            "plan_sha256": plan_sha,
            "plan_stats": {
                "q_type_prompts": dict(sorted(st["q_type_prompts"].items())),
                "splits": {role: records},
            },
            "source_corpus": source_corpus,
            "role_assignment": {
                "name": "role_assignment_r5.json",
                "sha256": ra_sha,
                "domains": sorted(st["families"]),
                "rows": rows,
                "groups": len(st["groups"]),
            },
            "provenance": {
                "builder": "scripts/build_r5_shared_rubric_split.py",
                "builder_sha256": builder_sha,
                "derived_from_plan_sha256": role_assignment["old_plan_sha256"],
                "source_bytes_hash": (
                    source_corpus or {}
                ).get("sha256"),
                "option_order": "preserved from verified four-role plan materializer (deterministic per-row permutation by row_id)",
                "source_original_split_ignored": True,
                "score_scope": "only domain-shared score rubrics retained; rare per-group score rubrics excluded from calibration/eval candidate",
                "option_scope": "choice/noul rows carrying non-role option texts shared across roles excluded; role words exempt",
                "train_and_model_selection": "byte-identical copies of existing plans/manifests",
                "old_gate_report_sha256": (
                    _sha_file(a.old_gate_report) if a.old_gate_report else None
                ),
            },
            "leakage_gate": "UNVERIFIED",
            "independent_leakage_report": None,
            "gate_status": "not_run",
            "note": "R5 shared-rubric allocation candidate derived from the verified clean-V3 four-role plans; final split and old gate preserved; independent leakage/provenance audit required before PASS. No calibration fit/apply has run.",
        }
        if manifest["provenance"]["old_gate_report_sha256"] is None:
            manifest["provenance"].pop("old_gate_report_sha256", None)
        (manifests_dir / f"{role}_manifest.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary = {
        "schema": "krino.r5_shared_rubric_build_manifest/1",
        "role_assignment_sha256": ra_sha,
        "plans": plan_info,
        "dropped_score_rows": sum(len(st["dropped_score_rows"]) for st in stats.values()),
        "dropped_option_rows": sum(len(st["dropped_option_rows"]) for st in stats.values()),
        "conflict_option_text_count": len(conflict_option_texts),
        "train_plan_sha256": _sha_file(plans_dir / "v3_train_plan.jsonl"),
        "model_selection_plan_sha256": _sha_file(
            plans_dir / "v3_model_selection_plan.jsonl"
        ),
        "train_manifest_sha256": _sha_file(manifests_dir / "train_manifest.json"),
        "model_selection_manifest_sha256": _sha_file(
            manifests_dir / "model_selection_manifest.json"
        ),
        "calibration_manifest_sha256": _sha_file(
            manifests_dir / "calibration_manifest.json"
        ),
        "eval_manifest_sha256": _sha_file(manifests_dir / "eval_manifest.json"),
    }
    summary_path = reports_dir / "r5_build_manifest.json"
    summary_path.write_text(
        json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
