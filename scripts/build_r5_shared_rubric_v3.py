#!/usr/bin/env python3
"""R5 v3 builder: shared-rubric with near-dup co-location and option filtering."""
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
from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_post_calibration as pc

KEY_PREFIX = b"r5-shared-rubric-v1:"
SHARED_MIN = pc.PREREG_MIN_SCORE_SCALE_ITEMS
NEAR_DUP_COMPONENTS = [
    ["synthetic-game_strategy-0182", "synthetic-game_strategy-0198"],
    ["synthetic-game_strategy-0192", "synthetic-game_strategy-0191"],
    ["synthetic-game_strategy-0178", "synthetic-game_strategy-0194"],
    ["synthetic-education_assessment-0225", "synthetic-education_assessment-0226"],
]

def _sha_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()

def _group_rank(g: str) -> str:
    return hashlib.sha256(KEY_PREFIX+g.encode()).hexdigest()

def _load_old_items(p: Path, role: str):
    return gate.parse_plan_bytes(p.read_bytes(), split=role)["items"]

def _shared_ids_by_family(items):
    counts={}
    for it in items:
        if it.get("q_type")=="score":
            counts.setdefault(str(it["family"]), collections.Counter())[pc.score_rubric_id(it["texts"])]+=1
    out={}
    for fam,cnt in sorted(counts.items()):
        eligible={sid for sid,n in cnt.items() if n>=SHARED_MIN}
        if len(eligible)!=1:
            raise SystemExit(f"family {fam!r} has {len(eligible)} scales >= {SHARED_MIN}")
        out[fam]=eligible
    return out

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--old-cal-plan", type=Path, required=True)
    ap.add_argument("--old-eval-plan", type=Path, required=True)
    ap.add_argument("--train-plan", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--model-selection-plan", type=Path, required=True)
    ap.add_argument("--model-selection-manifest", type=Path, required=True)
    ap.add_argument("--old-cal-manifest", type=Path, default=None)
    ap.add_argument("--old-eval-manifest", type=Path, default=None)
    ap.add_argument("--old-gate-report", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--noul-choice-only", action="store_true", help="Exclude all score rows")
    a=ap.parse_args(argv)

    old_cal_items=_load_old_items(a.old_cal_plan,"calibration")
    old_eval_items=_load_old_items(a.old_eval_plan,"eval")
    old_items=old_cal_items+old_eval_items
    shared_by_family=_shared_ids_by_family(old_items)
    score_sid={str(it["id"]): pc.score_rubric_id(it["texts"]) for it in old_items if it.get("q_type")=="score"}
    drop_score_ids={str(it["id"]) for it in old_items if it.get("q_type")=="score" and score_sid[str(it["id"])] not in shared_by_family[str(it["family"])]}

    # group -> family
    group_family={}
    for it in old_items:
        g=str(it["group"]); f=str(it["family"])
        if g in group_family and group_family[g]!=f: raise SystemExit("group multi family")
        group_family[g]=f
    groups_by_family=collections.defaultdict(list)
    for g,f in sorted(group_family.items()): groups_by_family[f].append(g)
    group_role={}
    for fam, groups in sorted(groups_by_family.items()):
        ranked=sorted(groups, key=_group_rank)
        n_cal=(len(ranked)+1)//2
        for idx,g in enumerate(ranked):
            group_role[g]="calibration" if idx<n_cal else "eval"
    # co-locate near-dup components
    for comp in NEAR_DUP_COMPONENTS:
        # if any group missing (should not happen) skip
        if not all(g in group_role for g in comp): continue
        # majority vote or force to calibration
        target="calibration"
        for g in comp: group_role[g]=target

    # compute option conflict after score filtering (or noul-choice-only)
    kept_items=[]
    for it in old_items:
        rid=str(it["id"])
        if a.noul_choice_only and it.get("q_type")=="score":
            continue
        if rid in drop_score_ids:
            continue
        kept_items.append(it)
    text_roles=collections.defaultdict(set)
    for it in kept_items:
        if it.get("q_type") not in ("choice","noul"): continue
        role=group_role[str(it["group"])]
        for t in it["texts"]:
            norm=gate.norm_text(t)
            if norm in gate.ROLE_OPTION_TEXTS: continue
            text_roles[norm].add(role)
    conflict={t for t,roles in text_roles.items() if len(roles)>1}
    drop_option_ids=set()
    for it in kept_items:
        if it.get("q_type") not in ("choice","noul"): continue
        if any(gate.norm_text(t) not in gate.ROLE_OPTION_TEXTS and gate.norm_text(t) in conflict for t in it["texts"]):
            drop_option_ids.add(str(it["id"]))

    # prepare output dirs
    out=a.out_dir
    plans_dir=out/"plans"; manifests_dir=out/"manifests"; reports_dir=out/"reports"
    for d in (plans_dir, manifests_dir, reports_dir): d.mkdir(parents=True, exist_ok=True)
    for src,dst in [(a.train_plan, plans_dir/"v3_train_plan.jsonl"), (a.model_selection_plan, plans_dir/"v3_model_selection_plan.jsonl"), (a.train_manifest, manifests_dir/"train_manifest.json"), (a.model_selection_manifest, manifests_dir/"model_selection_manifest.json")]:
        if Path(src).resolve()!=Path(dst).resolve(): shutil.copyfile(src,dst)

    # role assignment file
    role_assignment={
        "schema": "krino.r5_shared_rubric_assignment_v3/1",
        "algorithm": "SHA rank per family, co-locate near-dup components, drop score rare rubrics and non-role option-conflict choice rows",
        "families_per_role": {r: sum(1 for v in group_role.values() if v==r) for r in ("calibration","eval")},
        "shared_rubric_ids_by_family": {k: sorted(v) for k,v in sorted(shared_by_family.items())},
        "near_dup_fix": NEAR_DUP_COMPONENTS,
        "option_filter": {"conflict_texts": len(conflict), "dropped_rows": len(drop_option_ids)},
        "group_role": dict(sorted(group_role.items())),
        "drop_score_ids": len(drop_score_ids),
        "drop_option_ids": len(drop_option_ids),
    }
    import json as _json
    ra_path=out/"role_assignment_r5_v3.json"
    ra_path.write_text(_json.dumps(role_assignment, indent=2, sort_keys=True))
    ra_sha=_sha_file(ra_path)
    builder_sha=_sha_file(Path(__file__))

    # Build plan files from old plans by re-streaming records
    # Need mapping row_id -> new_role and drop sets
    row_new_role={rid: group_role[grp] for grp,grp in [(g, group_family) for g in []]} # dummy
    # Actually build row_id -> drop check via old_items mapping
    rid_to_group={str(it["id"]): str(it["group"]) for it in old_items}
    rid_to_qtype={str(it["id"]): str(it["q_type"]) for it in old_items}
    # For score filtering we need score_sid already, for option filtering drop_option_ids
    out_paths={"calibration": plans_dir/"v3_calibration_plan.jsonl", "eval": plans_dir/"v3_eval_plan.jsonl"}
    open_files={r: p.open("wb") for r,p in out_paths.items()}
    stats={r: {"rows": set(), "records":0, "q_prompts": collections.Counter(), "groups": set(), "families": collections.Counter(), "score_scales": collections.Counter(), "dropped_score": set(), "dropped_option": set()} for r in ("calibration","eval")}
    try:
        for role_path in (a.old_cal_plan, a.old_eval_plan):
            with Path(role_path).open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip(): continue
                    rec=json.loads(line)
                    rid=str(rec["row_id"])
                    grp=str(rec["group"])
                    if grp not in group_role: continue
                    if rid in drop_score_ids: 
                        stats[group_role[grp]]["dropped_score"].add(rid)
                        continue
                    if rid in drop_option_ids:
                        stats[group_role[grp]]["dropped_option"].add(rid)
                        continue
                    if a.noul_choice_only and rec.get("q_type")=="score":
                        continue
                    new_role=group_role[grp]
                    rec["split"]=new_role
                    if "internal_split" in rec: rec["internal_split"]=new_role
                    open_files[new_role].write((json.dumps(rec, ensure_ascii=False)+"\n").encode())
                    st=stats[new_role]
                    st["records"]+=1
                    st["q_prompts"][str(rec["q_type"])]+=1
                    st["groups"].add(grp)
                    st["families"][str(rec["family"])]+=1
                    if rid not in st["rows"]:
                        st["rows"].add(rid)
                        if rec.get("q_type")=="score":
                            # need texts to compute rubric id; we have old_items mapping texts
                            # Use score_sid
                            st["score_scales"][score_sid.get(rid,"unknown")]+=1
    finally:
        for fh in open_files.values(): fh.close()

    # Build manifests
    old_manifests={}
    for role,path in [("calibration",a.old_cal_manifest),("eval",a.old_eval_manifest)]:
        if path: old_manifests[role]=json.loads(Path(path).read_text())
    source_corpus=None
    for m in old_manifests.values():
        if m.get("source_corpus"): source_corpus=m["source_corpus"]; break
    plan_info={}
    for role in ("calibration","eval"):
        st=stats[role]; path=out_paths[role]
        # parse to get q_type_rows
        parsed=gate.parse_plan_bytes(path.read_bytes(), split=role)["items"]
        q_rows=collections.Counter(str(it["q_type"]) for it in parsed)
        scale_counts=collections.Counter(pc.score_rubric_id(it["texts"]) for it in parsed if it.get("q_type")=="score")
        plan_info[role]={
            "path": f"plans/{path.name}",
            "sha256": _sha_file(path),
            "bytes": path.stat().st_size,
            "records": st["records"],
            "rows": len(st["rows"]),
            "groups": len(st["groups"]),
            "q_type_rows": dict(sorted(q_rows.items())),
            "score_scale_counts": dict(sorted(scale_counts.items())),
        }
        manifest={
            "schema": "krino.calibration_role_manifest/1",
            "role": role,
            "plan_file": path.name,
            "plan_split": role,
            "plan_split_field": "split",
            "plan_rows": len(st["rows"]),
            "plan_records": st["records"],
            "plan_bytes": path.stat().st_size,
            "plan_sha256": _sha_file(path),
            "plan_stats": {"q_type_prompts": dict(sorted(st["q_prompts"].items())), "splits": {role: st["records"]}},
            "source_corpus": source_corpus,
            "role_assignment": {"name": ra_path.name, "sha256": ra_sha, "rows": len(st["rows"]), "groups": len(st["groups"])},
            "provenance": {"builder": "scripts/build_r5_shared_rubric_v3.py", "builder_sha256": builder_sha, "source_corpus_sha256": source_corpus.get("sha256") if source_corpus else None, "old_gate_report_sha256": _sha_file(a.old_gate_report) if a.old_gate_report else None, "shared_score_rubrics": [list(v)[0] for v in shared_by_family.values()]},
            "leakage_gate": "UNVERIFIED",
            "independent_leakage_report": None,
            "gate_status": "not_run",
            "note": "R5 v3 candidate with near-dup co-location and non-role option filtering; independent audit required before PASS",
        }
        if manifest["provenance"]["old_gate_report_sha256"] is None:
            manifest["provenance"].pop("old_gate_report_sha256")
        (manifests_dir/f"{role}_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    summary={
        "schema": "krino.r5_v3_build_manifest/1",
        "noul_choice_only": a.noul_choice_only,
        "family_counts": {r: len([g for g,rr in group_role.items() if rr==r]) for r in ("calibration","eval")},
        "plans": plan_info,
        "role_assignment_sha256": ra_sha,
        "dropped_score_rows": len(drop_score_ids),
        "dropped_option_rows": len(drop_option_ids),
        "conflict_option_texts": len(conflict),
        "train_plan_sha256": _sha_file(plans_dir/"v3_train_plan.jsonl"),
        "train_manifest_sha256": _sha_file(manifests_dir/"train_manifest.json"),
        "model_selection_plan_sha256": _sha_file(plans_dir/"v3_model_selection_plan.jsonl"),
        "model_selection_manifest_sha256": _sha_file(manifests_dir/"model_selection_manifest.json"),
        "calibration_manifest_sha256": _sha_file(manifests_dir/"calibration_manifest.json"),
        "eval_manifest_sha256": _sha_file(manifests_dir/"eval_manifest.json"),
        "old_gate_report_sha256": _sha_file(a.old_gate_report) if a.old_gate_report else None,
    }
    (reports_dir/"r5_v3_build_manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps(summary, sort_keys=True))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
