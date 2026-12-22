#!/usr/bin/env python3
"""Generate independent shared-rubric synthetic families for R5 calibration.

CPU-only deterministic generator.  It creates new synthetic families (unique
group and family ids) for the calibration and eval roles with two shared
five-level score rubrics whose wording is identical across every generated
family and both roles.  Every family contains one noul item, one choice item,
and three score items per rubric (six score items total), so calibration and
eval get matching score scales with >= 200 eligible items per scale.

The existing clean-V3 four-role split, gate report, and training/model-selection
plans are preserved unchanged; the new candidate copies the old train and
model-selection plans/manifests byte-identically and writes new calibration/eval
plans/manifests with leakage_gate UNVERIFIED pending independent audit.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.format import TypedQuestion  # noqa: E402
from model.scripts import rq2_calibration_gate as gate  # noqa: E402
from model.scripts import rq2_post_calibration as pc  # noqa: E402
from model.src.judgement_objective import build_prompts  # noqa: E402
from model.src.plan_rows import (  # noqa: E402
    permute_options,
    source_of,
    synthetic_family,
)

RUBRICS = [
    {
        "instructions": "Rate how well the proposed operations plan satisfies the stated constraints.",
        "criteria": [
            "Invalid: violates mandatory constraints and cannot be executed",
            "Fragile: major constraint gaps require substantial rework",
            "Workable: meets mandatory constraints with limited buffer",
            "Strong: meets constraints with balanced reserves",
            "Optimal: meets constraints with full verified redundancy",
        ],
    },
    {
        "instructions": "Rate the resilience of the proposed operations plan under the stated failure conditions.",
        "criteria": [
            "Unacceptable: no reliable recovery path exists",
            "Weak: recovery depends on favorable assumptions",
            "Moderate: recovery works with known manual steps",
            "Strong: recovery works with multiple safe fallbacks",
            "Excellent: recovery works with verified redundant capacity",
        ],
    },
]

ROLE_CODES = {"calibration": "r5c", "eval": "r5e"}


def _rng_for(*parts: object) -> random.Random:
    seed = int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big"
    )
    return random.Random(seed)


def _state(code: str, tag: str, *, kind: str, extra: str) -> str:
    rng = _rng_for("r5-state", code, tag, kind)
    teams = rng.randint(3, 19)
    sites = rng.randint(4, 37)
    budget = rng.randint(1000, 99999)
    reserve = rng.randint(100, 9999)
    days = rng.randint(5, 90)
    checks = rng.randint(0, 4)
    tokens = " ".join(f"{code}{tag}audit{i:02d}" for i in range(45))
    events = "; ".join(
        f"day {rng.randint(1, 60)} at site {code}{tag}site{j} used {rng.randint(1, 99)} credits"
        for j in range(4)
    )
    return (
        f"Scenario {code}/{tag} is an independent operations review for site cluster {code}. "
        f"The proposal assigns {teams} teams across {sites} facilities, budgets {budget} credits, "
        f"keeps {reserve} credits in reserve, and has {days} days remaining. "
        f"Workstream {code}-{tag}-alpha owns {rng.randint(2, 50)} crew-hours and "
        f"{code}-{tag}-beta owns {rng.randint(2, 50)} crew-hours; "
        f"an audit found {checks} of 4 mandatory safeguards satisfied. "
        f"History records: {events}. "
        f"Record identifiers: {tokens}. "
        f"Observed note: {extra}"
    )


def _family_rows(role: str, family_index: int, n_score_per_rubric: int) -> list[TypedQuestion]:
    code = f"{ROLE_CODES[role]}{family_index:04d}"
    group = f"synthetic-{code}-0001"
    split = role
    rows: list[TypedQuestion] = []
    # One noul item (single-proposition polarity readout; no criteria).
    rng = _rng_for("r5-noul", code)
    noul_true = rng.random() < 0.35
    checks = 4 if noul_true else rng.randint(0, 3)
    noul_state = _state(
        code,
        "noul",
        kind="noul",
        extra=(
            "all mandatory safeguards are satisfied"
            if noul_true
            else f"{4 - checks} mandatory safeguards remain unsatisfied"
        ),
    )
    rows.append(
        TypedQuestion.noul(
            id=f"{code}-noul",
            state=noul_state,
            instructions="Does the proposed plan satisfy all mandatory safeguards?",
            label=noul_true,
            source="synthetic",
            split=split,
            group=group,
        )
    )
    # One choice item with four unique option texts and a deterministic label.
    rng = _rng_for("r5-choice", code)
    options = {}
    scores = {}
    descriptions = []
    for idx, key in enumerate(("alpha", "beta", "gamma", "delta")):
        margin = rng.randint(10, 99)
        delay = rng.randint(1, 9)
        cost = rng.randint(10, 99)
        score = margin - 2 * delay - cost // 10
        text = f"candidate {code} option {key} margin {margin} delay {delay} cost {cost}"
        options[key] = text
        scores[key] = score
        descriptions.append(f"{key}: margin {margin}, delay {delay}, cost {cost}")
    choice_label = max(scores, key=lambda k: (scores[k], k))
    choice_state = _state(
        code,
        "choice",
        kind="choice",
        extra="candidate evaluations are " + "; ".join(descriptions),
    )
    rows.append(
        TypedQuestion.choice(
            id=f"{code}-choice",
            state=choice_state,
            instructions="Which candidate option has the best evaluated outcome?",
            criteria=options,
            label=choice_label,
            source="synthetic",
            split=split,
            group=group,
        )
    )
    # Score rows: n_score_per_rubric per rubric, same wording across families.
    for rubric_index, rubric in enumerate(RUBRICS):
        for j in range(n_score_per_rubric):
            level = (family_index + j + rubric_index) % 5
            tag = f"score{rubric_index}-{j}"
            state = _state(
                code,
                tag,
                kind="score",
                extra=f"review outcome level {level} of 4; {4 - level} quality gates remain open",
            )
            rows.append(
                TypedQuestion.score(
                    id=f"{code}-{tag}",
                    state=state,
                    instructions=rubric["instructions"],
                    criteria=list(rubric["criteria"]),
                    label=float(level),
                    source="synthetic",
                    split=split,
                    group=group,
                )
            )
    return rows


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_role_plan(items: list[TypedQuestion], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    records = 0
    qtypes = collections.Counter()
    with path.open("wb") as out:
        for item in items:
            row_id = f"corpus:{item.id}"
            built = build_prompts(
                item,
                row_id=row_id,
                source=source_of(item, "corpus"),
                split=item.split,
                answerable=True,
            )
            if not built:
                raise SystemExit(f"item {item.id} produced no prompts")
            built = permute_options(built, row_id)
            rows += 1
            qtypes[item.question["type"]] += 1
            for prompt in built:
                rec = dataclasses.asdict(prompt)
                rec["label"] = prompt.label
                rec["family"] = synthetic_family(item)
                out.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                records += 1
    return {
        "rows": rows,
        "records": records,
        "bytes": path.stat().st_size,
        "sha256": _sha_file(path),
        "q_type_rows": dict(sorted(qtypes.items())),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--families-per-role", type=int, default=100)
    ap.add_argument("--score-rows-per-rubric", type=int, default=3)
    ap.add_argument("--old-train-plan", type=Path, required=True)
    ap.add_argument("--old-train-manifest", type=Path, required=True)
    ap.add_argument("--old-model-selection-plan", type=Path, required=True)
    ap.add_argument("--old-model-selection-manifest", type=Path, required=True)
    ap.add_argument("--old-gate-report", type=Path, required=True)
    ap.add_argument("--old-clean-v3-source", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.families_per_role * a.score_rows_per_rubric < pc.PREREG_MIN_SCORE_SCALE_ITEMS:
        raise SystemExit(
            f"families-per-role * score-rows-per-rubric must be >= {pc.PREREG_MIN_SCORE_SCALE_ITEMS}"
        )

    out = a.out_dir
    plans_dir = out / "plans"
    manifests_dir = out / "manifests"
    corpus_dir = out / "corpus"
    reports_dir = out / "reports"
    for d in (plans_dir, manifests_dir, corpus_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows_by_role: dict[str, list[TypedQuestion]] = {
        "calibration": [],
        "eval": [],
    }
    family_role: dict[str, str] = {}
    for role in ("calibration", "eval"):
        for i in range(a.families_per_role):
            rows = _family_rows(role, i, a.score_rows_per_rubric)
            rows_by_role[role].extend(rows)
            fams = {synthetic_family(r) for r in rows}
            if len(fams) != 1:
                raise SystemExit(f"family rows split across ids: {fams}")
            family_role[next(iter(fams))] = role

    corpus_path = corpus_dir / "v3_r5_generated_shared_rubric_corpus.jsonl"
    with corpus_path.open("wb") as fh:
        for role in ("calibration", "eval"):
            for item in rows_by_role[role]:
                fh.write(
                    (json.dumps(item.to_dict(), ensure_ascii=False) + "\n").encode(
                        "utf-8"
                    )
                )
    corpus_sha = _sha_file(corpus_path)
    corpus_bytes = corpus_path.stat().st_size
    corpus_rows = len(rows_by_role["calibration"]) + len(rows_by_role["eval"])

    # Copy preserved train/model-selection plans and manifests byte-identically.
    for src, dst in (
        (a.old_train_plan, plans_dir / "v3_train_plan.jsonl"),
        (a.old_model_selection_plan, plans_dir / "v3_model_selection_plan.jsonl"),
        (a.old_train_manifest, manifests_dir / "train_manifest.json"),
        (a.old_model_selection_manifest, manifests_dir / "model_selection_manifest.json"),
    ):
        if Path(src).resolve() != Path(dst).resolve():
            shutil.copyfile(src, dst)

    plan_info = {}
    for role in ("calibration", "eval"):
        info = _build_role_plan(
            rows_by_role[role], plans_dir / f"v3_{role}_plan.jsonl"
        )
        parsed = gate.parse_plan_bytes(
            (plans_dir / f"v3_{role}_plan.jsonl").read_bytes(), split=role
        )["items"]
        scales = collections.Counter(
            pc.score_rubric_id(it["texts"])
            for it in parsed
            if it.get("q_type") == "score"
        )
        info["score_scale_counts"] = dict(sorted(scales.items()))
        info["groups"] = len({str(it["group"]) for it in parsed})
        info["families"] = len({str(it.get("family")) for it in parsed})
        info["families_detail"] = sorted({str(it.get("family")) for it in parsed})[:5]
        plan_info[role] = info

    role_assignment = {
        "schema": "krino.r5_generated_shared_rubric_assignment/1",
        "method": "deterministic independent family generation; unique family/group ids per family; family entirely in one role; shared score rubric wording across all generated families",
        "families_per_role": a.families_per_role,
        "score_rows_per_rubric": a.score_rows_per_rubric,
        "family_role": dict(sorted(family_role.items())),
        "family_counts": {
            "calibration": sum(1 for v in family_role.values() if v == "calibration"),
            "eval": sum(1 for v in family_role.values() if v == "eval"),
        },
        "rubrics": [
            {
                "instructions": r["instructions"],
                "criteria": list(r["criteria"]),
                "level_count": len(r["criteria"]),
            }
            for r in RUBRICS
        ],
        "preserved_train_plan_sha256": _sha_file(
            plans_dir / "v3_train_plan.jsonl"
        ),
        "preserved_model_selection_plan_sha256": _sha_file(
            plans_dir / "v3_model_selection_plan.jsonl"
        ),
    }
    ra_path = out / "role_assignment_generated_r5.json"
    ra_path.write_text(
        json.dumps(role_assignment, indent=1, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    ra_sha = _sha_file(ra_path)
    builder_sha = _sha_file(Path(__file__))

    source_corpus = {
        "name": corpus_path.name,
        "sha256": corpus_sha,
        "bytes": corpus_bytes,
        "rows": corpus_rows,
        "generator": "scripts/build_r5_generated_shared_rubric_split.py",
        "generator_sha256": builder_sha,
        "independent": True,
    }
    for role in ("calibration", "eval"):
        info = plan_info[role]
        manifest = {
            "schema": "krino.calibration_role_manifest/1",
            "role": role,
            "plan_file": f"v3_{role}_plan.jsonl",
            "plan_split": role,
            "plan_split_field": "split",
            "plan_rows": info["rows"],
            "plan_records": info["records"],
            "plan_bytes": info["bytes"],
            "plan_sha256": info["sha256"],
            "plan_stats": {
                "q_type_prompts": dict(sorted(collections.Counter({}).items())),
                "splits": {role: info["records"]},
            },
            "source_corpus": source_corpus,
            "role_assignment": {
                "name": ra_path.name,
                "sha256": ra_sha,
                "domains": [],
                "rows": info["rows"],
                "groups": info["groups"],
            },
            "provenance": {
                "builder": "scripts/build_r5_generated_shared_rubric_split.py",
                "builder_sha256": builder_sha,
                "source_corpus_sha256": corpus_sha,
                "old_gate_report_sha256": _sha_file(a.old_gate_report),
                "old_clean_v3_source_sha256": (
                    _sha_file(a.old_clean_v3_source)
                    if a.old_clean_v3_source is not None
                    else None
                ),
                "option_order": "deterministic per-row permutation by row_id (plan_rows.permute_options)",
                "train_and_model_selection": "byte-identical copies of existing clean-V3 PASS plans/manifests",
                "independent_generated_families": True,
                "shared_score_rubrics": [r["instructions"] for r in RUBRICS],
            },
            "leakage_gate": "UNVERIFIED",
            "independent_leakage_report": None,
            "gate_status": "not_run",
            "note": "New independent generated shared-rubric families for R5; old clean-V3 split/gate/train/model_selection preserved unchanged. Independent leakage/provenance audit required before PASS. No calibration fit/apply has run.",
        }
        # Set q_type_prompts from actual plan records.
        qt = collections.Counter()
        for line in (plans_dir / f"v3_{role}_plan.jsonl").open(encoding="utf-8"):
            if line.strip():
                qt[json.loads(line)["q_type"]] += 1
        manifest["plan_stats"]["q_type_prompts"] = dict(sorted(qt.items()))
        if manifest["provenance"]["old_clean_v3_source_sha256"] is None:
            manifest["provenance"].pop("old_clean_v3_source_sha256")
        (manifests_dir / f"{role}_manifest.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary = {
        "schema": "krino.r5_generated_shared_rubric_build_manifest/1",
        "families_per_role": a.families_per_role,
        "score_rows_per_rubric": a.score_rows_per_rubric,
        "corpus": {
            "path": f"corpus/{corpus_path.name}",
            "sha256": corpus_sha,
            "bytes": corpus_bytes,
            "rows": corpus_rows,
        },
        "family_counts": {
            "calibration": a.families_per_role,
            "eval": a.families_per_role,
        },
        "plans": plan_info,
        "role_assignment_sha256": ra_sha,
        "calibration_manifest_sha256": _sha_file(
            manifests_dir / "calibration_manifest.json"
        ),
        "eval_manifest_sha256": _sha_file(manifests_dir / "eval_manifest.json"),
        "train_plan_sha256": _sha_file(plans_dir / "v3_train_plan.jsonl"),
        "train_manifest_sha256": _sha_file(manifests_dir / "train_manifest.json"),
        "model_selection_plan_sha256": _sha_file(
            plans_dir / "v3_model_selection_plan.jsonl"
        ),
        "model_selection_manifest_sha256": _sha_file(
            manifests_dir / "model_selection_manifest.json"
        ),
        "old_gate_report_sha256": _sha_file(a.old_gate_report),
    }
    (reports_dir / "r5_generated_build_manifest.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
