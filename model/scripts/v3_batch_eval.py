"""CLI for the V3 batch evaluation framework.  Torch-free; it launches no training.

Usage::

    python -m model.scripts.v3_batch_eval plan --spec SPEC.json \\
        [--registry REGISTRY.json] --out MANIFEST.json
    python -m model.scripts.v3_batch_eval decide --manifest MANIFEST.json \\
        --predictions PRED.jsonl --runs RUNS.jsonl [--sealed-ids IDS.txt] --out REPORT.json

``plan`` without ``--registry`` writes an unbound manifest; ``decide`` will not
promote from one.  ``decide`` reads development-split predictions only and
refuses the whole file if any row is from another split.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from model.evaluation.v3_batch.common import V3BatchError
from model.evaluation.v3_batch.decision import decide
from model.evaluation.v3_batch.design import build_design
from model.evaluation.v3_batch.ingest import (
    load_forbidden_ids,
    load_predictions,
    load_run_records,
)
from model.evaluation.v3_batch.manifest import build_manifest
from model.evaluation.v3_batch.registry_contract import parse_registry
from model.evaluation.v3_batch.spec import load_spec


def _commit(explicit: str | None) -> str:
    if explicit:
        return explicit
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def _write(path: str, doc: object) -> None:
    Path(path).write_text(
        json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser(
        "plan", help="validate a spec and write the experiment manifest"
    )
    plan.add_argument("--spec", required=True)
    plan.add_argument("--registry")
    plan.add_argument("--code-commit")
    plan.add_argument("--out", required=True)
    dec = sub.add_parser(
        "decide", help="ingest dev-split results and decide each candidate arm"
    )
    dec.add_argument("--manifest", required=True)
    dec.add_argument("--predictions", required=True)
    dec.add_argument("--runs", required=True)
    dec.add_argument(
        "--leakage-report",
        help="report from v3_leakage_gate; without a bound PASS no arm can be promoted",
    )
    dec.add_argument("--sealed-ids")
    dec.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            spec = load_spec(args.spec)
            registry = None
            if args.registry:
                registry = parse_registry(
                    json.loads(Path(args.registry).read_text(encoding="utf-8")), spec
                )
            design = build_design(spec, registry)
            manifest = build_manifest(spec, design, registry, _commit(args.code_commit))
            _write(args.out, manifest)
            print(
                f"manifest {manifest['manifest_sha256']} bound={manifest['registry_bound']} arms={len(design.arms)} candidates={len(design.candidates)}"
            )
        else:
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            forbidden = (
                load_forbidden_ids(args.sealed_ids) if args.sealed_ids else frozenset()
            )
            leak = (
                json.loads(Path(args.leakage_report).read_text(encoding="utf-8"))
                if args.leakage_report
                else None
            )
            report = decide(
                manifest,
                load_predictions(args.predictions, forbidden),
                load_run_records(args.runs),
                leakage_report=leak,
            )
            _write(args.out, report)
            print(json.dumps(report["summary"]))
    except V3BatchError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
