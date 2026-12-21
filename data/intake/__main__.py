"""CLI: ``python -m data.intake {audit,build,report}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import report
from .families import check_sources
from .inventory import audit_table, load_inventory, raw_entries
from .pipeline import IntakeRefused, build
from .verify import verify_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data.intake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="print the source inventory audit; exit 1 if the family gate fails for any train_ok source")
    a.add_argument("--inventory", type=Path)
    b = sub.add_parser("build", help="build an intake directory from local files")
    b.add_argument("--config", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--inventory", type=Path)
    r = sub.add_parser("report", help="render a manifest")
    r.add_argument("manifest", type=Path)
    v = sub.add_parser("verify", help="CI gate: recompute every gate from an intake directory; exit 1 on any failure")
    v.add_argument("dir", type=Path)
    mg = sub.add_parser("migrate-v2", help="row-level V2 -> V3 migration pilot or full run (read-only on V2)")
    mg.add_argument("--v2", type=Path, required=True)
    mg.add_argument("--out", type=Path, required=True)
    mg.add_argument("--reference", type=Path, action="append", default=[], help="protected eval/dev/JevBench/abstention/external file (repeatable)")
    mg.add_argument("--heldout-ids", type=Path, help="JSON with an 'ids' list")
    mg.add_argument("--sample-stride", type=int, default=1, help="pilot: keep every Nth row by id hash; never writes batch/")
    mg.add_argument("--reference-v2-eval", type=Path, action="append", default=[], help="reference file that is a V2 held-out set (class v2_eval_split)")
    mg.add_argument("--reference-v2-derived", type=Path, action="append", default=[], help="reference file constructed from V2 rows, e.g. the abstention eval (class v2_derived)")
    mg.add_argument("--profile", choices=("strict", "train_only"), default="strict", help="strict: V3 candidate; train_only: exploratory train-only tier, benchmark-derived rows tagged")
    mg.add_argument("--licence-policy", choices=("commercial_safe", "research_use"), default="commercial_safe", help="commercial_safe (default): commercial-use manifest verdicts; research_use (train_only only): per-source research-use tiers from research/30")
    mg.add_argument("--seed", type=int, default=0)
    mg.add_argument("--include-fractional-scores", action="store_true", help="keep label_kind=fractional score rows (excluded by default as ambiguous)")
    fo = sub.add_parser("forensics", help="every-cause attrition and per-reference attribution over a V2 corpus (read-only)")
    fo.add_argument("--v2", type=Path, required=True)
    fo.add_argument("--out", type=Path, required=True)
    fo.add_argument("--reference", type=Path, action="append", default=[])
    fo.add_argument("--reference-v2-eval", type=Path, action="append", default=[])
    fo.add_argument("--reference-v2-derived", type=Path, action="append", default=[])
    fo.add_argument("--heldout-ids", type=Path)
    fo.add_argument("--other-ledger", type=Path, help="another run's ledger.jsonl (old_id, reason) for a first-match cross-tab")
    rc = sub.add_parser("reconcile", help="join candidate sets (rows with old_id) to a forensic cause table; writes lineage exclusions")
    rc.add_argument("--causes", type=Path, required=True, help="forensic_causes.jsonl from the forensics command")
    rc.add_argument("--set", action="append", default=[], metavar="NAME=FILE[,FILE]", help="candidate set, repeatable")
    rc.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "audit":
        sources, sha = load_inventory(args.inventory)
        entries = raw_entries(args.inventory)
        gate = check_sources((n, e) for n, e in entries.items() if e["split_policy"] == "train_ok")
        table = audit_table(sources)
        print(json.dumps({"inventory_sha256": sha, "sources": len(table), "ingestable": sum(t["ingestable"] for t in table), "benchmark_gate_on_train_ok": gate, "table": table}, indent=1))
        return 0
    if args.cmd == "build":
        try:
            m = build(json.loads(args.config.read_text()), args.out, args.inventory)
        except IntakeRefused as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        print(report.render(m))
        return 0 if m["gates_passed"] else 1
    if args.cmd == "reconcile":
        from .forensics import reconcile

        sets = {}
        for spec in args.set:
            name, _, files = spec.partition("=")
            sets[name] = [Path(f) for f in files.split(",") if f]
        rep = reconcile(args.causes, sets, args.out)
        print(json.dumps({n: {k: v[k] for k in ("rows", "rows_with_benchmark_lineage", "rows_without_benchmark_lineage", "missing_in_cause_table")} for n, v in rep["sets"].items()}, indent=1))
        return 0
    if args.cmd == "forensics":
        from .forensics import run as run_forensics

        held = set(json.loads(args.heldout_ids.read_text())["ids"]) if args.heldout_ids else set()
        refs = [(p, "independent") for p in args.reference] + [(p, "v2_eval_split") for p in args.reference_v2_eval] + [(p, "v2_derived") for p in args.reference_v2_derived]
        rep = run_forensics(args.v2, args.out, reference_files=refs, heldout_ids=held, other_ledger=args.other_ledger)
        print(json.dumps({k: rep[k] for k in ("rows", "reference_rows", "independent_protection", "circular_released_under_strict")}, indent=1))
        return 0
    if args.cmd == "migrate-v2":
        from .migrate_v2 import migrate

        held = set(json.loads(args.heldout_ids.read_text())["ids"]) if args.heldout_ids else set()
        classes = {**{str(p): "v2_eval_split" for p in args.reference_v2_eval}, **{str(p): "v2_derived" for p in args.reference_v2_derived}}
        refs = list(args.reference) + list(args.reference_v2_eval) + list(args.reference_v2_derived)
        try:
            m = migrate(args.v2, args.out, reference_files=refs, heldout_ids=held, seed=args.seed, sample_stride=args.sample_stride, include_fractional_scores=args.include_fractional_scores, profile=args.profile, reference_classes=classes, licence_policy=args.licence_policy)
        except IntakeRefused as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({k: m[k] for k in ("totals", "rejected_by_reason_and_type", "quarantined_by_reason_and_type", "gates_passed", "protected_hashes")}, indent=1))
        return 0 if m["gates_passed"] else 1
    if args.cmd == "verify":
        errs = verify_dir(args.dir)
        print(json.dumps({"dir": str(args.dir), "passed": not errs, "failures": errs}, indent=1))
        return 1 if errs else 0
    print(report.render(json.loads(args.manifest.read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
