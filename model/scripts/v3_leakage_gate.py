"""Run the independent V3 leakage gate.  Exits 1 unless the result is PASS (a CI gate).

Usage::

    python -m model.scripts.v3_leakage_gate --rows ROWS.jsonl --spec SPEC.json \\
        --registry REGISTRY.json --jevbench-reference REF.jsonl \\
        [--protected-state-hashes S.txt] [--protected-item-hashes I.txt] \\
        [--adjudication LEDGER.json] \\
        [--expect-protected-item-sha256 HEX] [--expect-protected-state-sha256 HEX] [--tighten near_jaccard=0.6] --out REPORT.json

``ROWS.jsonl`` is ``krino.v3.leakage_rows/1``.  ``REF.jsonl`` has ``id`` and
``text`` per line.  The ledger maps ``"<row_id>|<reference_id>"`` to
``{decision: adjudicated_clear, reviewer, evidence_sha256}``.  Criteria can be
tightened with ``--tighten``; a looser value is refused.

The report is bound to the registry manifest and dev set named by the spec, so
``v3_batch_eval decide`` accepts it only for that experiment.  Corpus-scale
runs (hundreds of thousands of rows) belong on the designated CPU host.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from model.evaluation.v3_batch.common import V3BatchError
from model.evaluation.v3_batch.hash_audit import digest
from model.evaluation.v3_batch.leakage_gate import load_rows, run_gate
from model.evaluation.v3_batch.registry_contract import parse_registry
from model.evaluation.v3_batch.spec import load_spec


def _hash_list(path: str | None) -> set[str]:
    if not path:
        return set()
    return {
        ln.strip().lower()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rows", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--jevbench-reference", required=True)
    ap.add_argument("--protected-state-hashes")
    ap.add_argument("--protected-item-hashes")
    ap.add_argument("--adjudication")
    ap.add_argument("--tighten", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--expect-protected-item-sha256", metavar="HEX")
    ap.add_argument("--expect-protected-state-sha256", metavar="HEX")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        spec = load_spec(args.spec)
        registry = parse_registry(
            json.loads(Path(args.registry).read_text(encoding="utf-8")), spec
        )
        reference = [
            (str(r["id"]), str(r["text"]))
            for r in (
                json.loads(x)
                for x in Path(args.jevbench_reference)
                .read_text(encoding="utf-8")
                .splitlines()
                if x.strip()
            )
        ]
        ledger = (
            json.loads(Path(args.adjudication).read_text(encoding="utf-8"))
            if args.adjudication
            else {}
        )
        criteria = {
            k: float(v) for k, v in (item.split("=", 1) for item in args.tighten)
        }
        state_list = _hash_list(args.protected_state_hashes)
        item_list = _hash_list(args.protected_item_hashes)
        for kind, listed, want in (
            ("item", item_list, args.expect_protected_item_sha256),
            ("state", state_list, args.expect_protected_state_sha256),
        ):
            if want is not None and digest(listed) != want.lower():
                raise V3BatchError(
                    f"protected {kind} hash list digest {digest(listed)} is not the expected {want.lower()}"
                )
        report = run_gate(
            load_rows(args.rows),
            denylist=spec.benchmark_denylist,
            protected_state_hashes=state_list,
            protected_item_hashes=item_list,
            jevbench_reference=reference,
            ledger=ledger,
            criteria=criteria,
            binding={
                "registry_sha256": registry.sha256,
                "dev_set_sha256": spec.dev_set_sha256,
                "protected_item_hashes_sha256": digest(item_list),
                "protected_state_hashes_sha256": digest(state_list),
            },
        )
    except (V3BatchError, OSError, KeyError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    bad = {
        n: c["violations"] for n, c in report["checks"].items() if c["status"] != "pass"
    }
    print(
        f"{report['result']} {report['report_sha256']} failed_checks={json.dumps(bad, sort_keys=True)}"
    )
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
