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
    if args.cmd == "verify":
        errs = verify_dir(args.dir)
        print(json.dumps({"dir": str(args.dir), "passed": not errs, "failures": errs}, indent=1))
        return 1 if errs else 0
    print(report.render(json.loads(args.manifest.read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
