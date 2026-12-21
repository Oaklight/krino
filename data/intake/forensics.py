"""Quantitative forensics of the V2 migration filters (read-only on V2 and on every reference).

For every V2 row this records *every* cause that applies, not only the first match:
policy causes, screen causes (sentinel, exact/near duplicate, PII, label conflict) and
leakage hits attributed to a reference class and a reference file. From that it derives
  - first-match attrition per profile (strict, train_only),
  - sole-cause counts (rows a single rule alone is keeping out: the unlock if that rule were relaxed),
  - per-reference attribution of exact/near/phrase overlaps, with examples,
  - the circular cases: rows held only by overlap with references derived from V2 itself,
  - a cross-tab against another run's first-match ledger.
Nothing is deleted or rewritten; the per-row cause table is the audit trail.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .leakage import BLOCKING_RULES, GRAM_FAIL, ReferenceIndex, attribute, decide
from .migrate_v2 import _licence_group, load_licence_manifest, policy_causes, repaired_label, split_token
from .normalize import norm_sha256, normalise_text
from .quality import screen, sentinel_screen

PROFILES = ("strict", "train_only")


def _head(cause: str) -> str:
    return cause.split(":")[0]


def run(
    v2_path: Path,
    out_dir: Path,
    *,
    reference_files: list[tuple[Path, str]],
    heldout_ids: set[str],
    other_ledger: Path | None = None,
    verdicts_path: Path | None = None,
    include_fractional: bool = False,
) -> dict[str, Any]:
    licences = load_licence_manifest(None, verdicts_path)
    items: list[dict[str, Any]] = []
    for line in Path(v2_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    n = len(items)

    base: dict[str, dict[str, Any]] = {}
    cand: list[dict[str, Any]] = []
    protected_legacy: list[dict[str, Any]] = []
    for it in items:
        iid = str(it.get("id"))
        q = it.get("question") if isinstance(it.get("question"), dict) else {}
        grp = _licence_group(it) if isinstance(it.get("source"), str) else "missing"
        rec = {"old_id": iid, "source": it.get("source"), "group": grp, "task": q.get("type", "unknown"), "legacy_split": it.get("split"), "id_split_token": split_token(iid), "causes": {}}
        for prof in PROFILES:
            rec["causes"][prof] = policy_causes(it, grp, heldout_ids, licences, include_fractional, prof)
        rec["is_reference_row"] = any(_head(c) in ("legacy_eval_split", "heldout_protected") for c in rec["causes"]["strict"]) and "malformed_row" not in rec["causes"]["strict"]
        base[iid] = rec
        if "malformed_row" in rec["causes"]["strict"]:
            continue
        if rec["is_reference_row"] and isinstance(it.get("question"), dict):
            protected_legacy.append({"id": iid, "state": normalise_text(it["state"]), "question": it["question"], "label": it.get("label")})
        d = {k: v for k, v in it.items() if k in ("id", "state", "question", "label", "source", "group", "teacher_probs", "label_kind")}
        d["label"], rep = repaired_label(it)
        d["_label_repaired"] = rep
        cand.append(d)

    # screen causes over the whole pool (pool-dependent by nature: the non-representative of a duplicate pair)
    pool, q_sent = sentinel_screen([dict(c) for c in cand])
    screen_cause: dict[str, str] = {r["id"]: why for r, why in q_sent}
    kept, q2, _near = screen([dict(c) for c in pool])
    screen_cause.update({r["id"]: why for r, why in q2})

    index = ReferenceIndex()
    for path, cls in reference_files:
        index.add_file(Path(path), origin=cls)
    index.add_records(protected_legacy, "v2_legacy_eval_and_heldout_rows", "", origin="v2_eval_split")

    leak: dict[str, dict[str, Any]] = {}
    for c in cand:
        if base[c["id"]]["is_reference_row"]:
            continue  # a held-out row is a reference, not a training candidate
        att = attribute(index, c)
        if att:
            leak[c["id"]] = att
    for iid, rec in base.items():
        att = leak.get(iid, {})
        rec["screen"] = screen_cause.get(iid)
        rec["leak"] = {
            cls: {"exact": e["exact"], "near": e["near"][0] if e["near"] else None, "gram": e["gram"][0], "gram_ref": e["gram"][1], "gram_src": e["gram"][3]}
            for cls, e in att.items()
        }
        for prof in PROFILES:
            rec[f"leak_{prof}"] = decide(att, BLOCKING_RULES[prof]) if att else None
        rec["leak_old_all_block"] = decide(att, {c: frozenset({"exact", "near", "gram"}) for c in ("independent", "v2_eval_split", "v2_derived")}) if att else None

    def all_causes(rec: dict[str, Any], prof: str) -> list[str]:
        out = list(rec["causes"][prof])
        if rec["screen"]:
            out.append(rec["screen"].split(":")[0] if not rec["screen"].startswith("leakage") else rec["screen"].split(":")[0])
        if rec[f"leak_{prof}"]:
            out.append("leakage_" + rec[f"leak_{prof}"].split(":")[1])
        return out

    report: dict[str, Any] = {"schema": "krino-v3-forensics/v1", "rows": n, "references": index.files, "reference_rows": len(index.recs)}
    for prof in PROFILES:
        first: Counter = Counter()
        anyc: Counter = Counter()
        sole: Counter = Counter()
        eligible: Counter = Counter()
        by_group_elig: Counter = Counter()
        for rec in base.values():
            cs = all_causes(rec, prof)
            if not cs:
                eligible[rec["task"]] += 1
                by_group_elig[rec["group"]] += 1
                continue
            first[(_head(cs[0]), rec["task"])] += 1
            for c in set(_head(x) for x in cs):
                anyc[(c, rec["task"])] += 1
            if len({_head(x) for x in cs}) == 1:
                sole[(_head(cs[0]), rec["task"])] += 1

        def table(c: Counter) -> dict[str, dict[str, int]]:
            t: dict[str, dict[str, int]] = defaultdict(dict)
            for (cause, task), v in sorted(c.items()):
                t[cause][task] = v
            return dict(t)

        report[prof] = {
            "pool": "all rows; duplicate screens run over the whole pool, so counts can differ slightly from a migration run",
            "eligible_by_task": dict(eligible),
            "eligible_by_group": dict(by_group_elig.most_common()),
            "first_match": table(first),
            "any_cause": table(anyc),
            "sole_cause": table(sole),
        }

    # per-reference attribution
    per_ref: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    circular: Counter = Counter()
    circular_by_group: Counter = Counter()
    for iid, rec in base.items():
        if not rec["leak"]:
            continue
        for cls, e in rec["leak"].items():
            src = e.get("gram_src") or "(content)"
            key = f"{cls}|{src}"
            if e["exact"]:
                per_ref[key]["rows_exact"] += 1
            if e["near"]:
                per_ref[key]["rows_near"] += 1
            if e["gram"] >= GRAM_FAIL:
                per_ref[key]["rows_gram_ge3"] += 1
            elif e["gram"] >= 1:
                per_ref[key]["rows_gram_1_2"] += 1
            if len(examples[key]) < 3 and (e["exact"] or e["near"] or e["gram"]):
                examples[key].append({"row": iid, "row_source": rec["source"], "exact": e["exact"], "near": e["near"], "gram_distinct": e["gram"], "ref": e["gram_ref"]})
        old, new = rec["leak_old_all_block"], rec["leak_strict"]
        if old and not new:
            circular[(rec["task"], old.split(":")[1])] += 1
            circular_by_group[rec["group"]] += 1
    report["leakage_by_reference"] = {k: dict(v) for k, v in sorted(per_ref.items())}
    report["leakage_examples"] = dict(examples)
    report["circular_released_under_strict"] = {
        "rows_blocked_only_by_v2_derived_phrase_overlap": sum(circular.values()),
        "by_task_and_old_reason": {f"{t}|{r}": v for (t, r), v in sorted(circular.items())},
        "by_licence_group": dict(circular_by_group.most_common(20)),
    }
    # leak with independent classes only (the real independent-eval protection)
    ind = Counter()
    for rec in base.values():
        e = rec["leak"].get("independent")
        if e:
            ind["rows_with_any_independent_overlap"] += 1
            if e["exact"] or e["near"] or e["gram"] >= GRAM_FAIL:
                ind["rows_blocked_by_independent"] += 1
    report["independent_protection"] = dict(ind)

    # public-split evidence on rows whose first strict cause is a benchmark family
    ev: Counter = Counter()
    for rec in base.values():
        cs = rec["causes"]["strict"]
        if cs and _head(cs[0]) == "benchmark_family":
            ev[(rec["group"], rec["id_split_token"] or "none")] += 1
    report["benchmark_family_public_split_evidence"] = {f"{g}|{t}": v for (g, t), v in sorted(ev.items())}

    # licence audit
    lic: dict[str, dict[str, Any]] = {}
    for rec in base.values():
        g = lic.setdefault(rec["group"], {"rows": 0, "non_synthetic": 0, "synthetic": 0})
        g["rows"] += 1
        g["synthetic" if rec["source"] == "synthetic" else "non_synthetic"] += 1
    for g, v in lic.items():
        e = licences["groups"].get(g) or {}
        v.update({"verdict": e.get("verdict"), "stage_for_owner": bool(e.get("stage_for_owner")), "in_strict_build": "exclude_restrictive_and_unresolved" in (e.get("included_in") or []), "evidence": e.get("note")})
    report["licence_groups"] = dict(sorted(lic.items()))

    # label forensics
    lab: Counter = Counter()
    for it, c in zip(items, cand):  # cand skips malformed rows; align by id below
        pass
    cand_by_id = {c["id"]: c for c in cand}
    for it in items:
        c = cand_by_id.get(str(it.get("id")))
        if not c:
            continue
        if c["_label_repaired"]:
            lab[("repairable_string_label", it["question"]["type"], str(it.get("source")) if it.get("source") != "synthetic" else "synthetic")] += 1
        elif it["question"]["type"] == "score" and (it.get("label_kind") == "fractional" or (isinstance(it.get("label"), (int, float)) and not float(it["label"]).is_integer())):
            lab[("fractional_not_repairable", "score", str(it.get("source")) if it.get("source") != "synthetic" else "synthetic")] += 1
    report["label_forensics"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(lab.items())}

    # cross-tab against another run's first-match ledger
    if other_ledger and Path(other_ledger).exists():
        other: dict[str, str] = {}
        for line in Path(other_ledger).read_text().splitlines():
            r = json.loads(line)
            other[r["old_id"]] = r.get("reason") or "eligible"
        cross: Counter = Counter()
        for iid, rec in base.items():
            cs = all_causes(rec, "strict")
            mine = _head(cs[0]) if cs else "eligible"
            theirs = other.get(iid, "missing")
            theirs = "eligible" if theirs in (None, "None") else theirs.split(":")[0] if not theirs.startswith("benchmark_family_seed") else "benchmark_family_seed"
            cross[(mine, theirs)] += 1
        report["crosstab_strict_vs_other_ledger"] = [{"mine": a, "other": b, "rows": v} for (a, b), v in cross.most_common(60)]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "forensic_causes.jsonl", "w") as fh:
        for iid in sorted(base):
            rec = base[iid]
            fh.write(json.dumps({"old_id": iid, "source": rec["source"], "licence_group": rec["group"], "task": rec["task"], "legacy_split": rec["legacy_split"], "id_split_token": rec["id_split_token"],
                                 "strict_causes": all_causes(rec, "strict"), "train_only_causes": all_causes(rec, "train_only"), "leak": rec["leak"]}, sort_keys=True) + "\n")
    (out_dir / "forensic_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    return report


LINEAGE_CAUSES = ("benchmark_family", "eval_family_protected", "eval_reference_source")


def reconcile(causes_jsonl: Path, sets: dict[str, list[Path]], out_dir: Path, verdicts_path: Path | None = None) -> dict[str, Any]:
    """Join another run's candidate sets (rows with ``old_id``) to the per-row cause table.

    For every set: rows per licence group with the group's verdict and evidence, the first/any/sole
    cause matrix under both profiles, and the rows whose benchmark lineage (a seed benchmark, a family
    token or an eval-reference source) puts them outside a lineage-clean tier. The exclusion list is
    written per set; nothing in any set file is modified.
    """
    licences = load_licence_manifest(None, verdicts_path)
    causes: dict[str, dict[str, Any]] = {}
    for line in Path(causes_jsonl).read_text().splitlines():
        r = json.loads(line)
        causes[r["old_id"]] = r
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema": "krino-v3-reconcile/v1", "causes_rows": len(causes), "sets": {}}
    for name, files in sets.items():
        ids: list[str] = []
        for f in files:
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    ids.append(json.loads(line)["old_id"])
        missing = [i for i in ids if i not in causes]
        first: dict[str, Counter] = {p: Counter() for p in PROFILES}
        anyc: dict[str, Counter] = {p: Counter() for p in PROFILES}
        sole: dict[str, Counter] = {p: Counter() for p in PROFILES}
        groups: Counter = Counter()
        syn_groups: Counter = Counter()
        excl: list[dict[str, Any]] = []
        for i in ids:
            c = causes.get(i)
            if not c:
                continue
            groups[c["licence_group"]] += 1
            if c["source"] == "synthetic":
                syn_groups[c["licence_group"]] += 1
            for p in PROFILES:
                cs = c[f"{p}_causes"]
                first[p][_head(cs[0]) if cs else "ELIGIBLE"] += 1
                for h in {_head(x) for x in cs}:
                    anyc[p][h] += 1
                if cs and len({_head(x) for x in cs}) == 1:
                    sole[p][_head(cs[0])] += 1
            lin = [x for x in c["strict_causes"] + c["train_only_causes"] if _head(x) in LINEAGE_CAUSES]
            if lin:
                excl.append({"old_id": i, "licence_group": c["licence_group"], "source": c["source"], "lineage_causes": sorted(set(lin))})
        table = {}
        for g, n in groups.most_common():
            e = licences["groups"].get(g) or {}
            table[g] = {"rows": n, "synthetic_rows": syn_groups.get(g, 0), "verdict": e.get("verdict"), "stage_for_owner": bool(e.get("stage_for_owner")), "evidence": e.get("note")}
        with open(out_dir / f"lineage_exclusions.{name}.jsonl", "w") as fh:
            for x in excl:
                fh.write(json.dumps(x, sort_keys=True) + "\n")
        report["sets"][name] = {
            "rows": len(ids), "duplicate_ids": len(ids) - len(set(ids)), "missing_in_cause_table": len(missing),
            "by_licence_group": table,
            "first_cause": {p: dict(first[p].most_common()) for p in PROFILES},
            "any_cause": {p: dict(anyc[p].most_common()) for p in PROFILES},
            "sole_cause": {p: dict(sole[p].most_common()) for p in PROFILES},
            "rows_with_benchmark_lineage": len(excl),
            "rows_without_benchmark_lineage": len(ids) - len(excl) - len(missing),
        }
    (out_dir / "reconciliation.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report
