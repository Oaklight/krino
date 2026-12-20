"""Audit V3 item hashes and protected-list coverage (read-only; writes one report).

Subcommands:

``selfcheck``  recompute intake's ``norm_sha256`` for staged rows and compare.
``generated``  hash generated rows, count protected-list hits and overlaps.
``trace``      attribute every hash on the protected list to a source file.
``gap``        list V2 heldout/legacy rows missing from the list and check candidate overlap.

Exit codes: 0 audit clean, 1 a finding (mismatch, hit, residual hashes or a
coverage gap), 2 usage or input error.  Reports carry input sha256 values and
the intake hash definition, never absolute paths.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from model.evaluation.v3_batch import hash_audit as ha


def _named(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"expected NAME=PATH, got {item!r}")
        out[name] = path
    return out


def _v2_sources(corpus: str, heldout_ids: str) -> dict[str, list[dict]]:
    """V2 rows protected by id (heldout manifest) or by a non-train legacy split."""
    held = set(json.loads(Path(heldout_ids).read_text(encoding="utf-8"))["ids"])
    by_id: list[dict] = []
    by_split: list[dict] = []
    for r in ha.read_jsonl(corpus):
        if r.get("id") in held:
            by_id.append(r)
        if str(r.get("split") or "").lower() not in ("train", ""):
            by_split.append(r)
    return {"v2_heldout_by_id": by_id, "v2_legacy_nontrain_split": by_split}


def _v2_gap_rows(corpus: str, heldout_ids: str) -> Iterator[tuple[str, dict]]:
    held = set(json.loads(Path(heldout_ids).read_text(encoding="utf-8"))["ids"])
    for r in ha.read_jsonl(corpus):
        if r.get("id") in held:
            yield "heldout_id", r
        elif str(r.get("split") or "").lower() not in ("train", ""):
            yield "legacy_split", r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck")
    s.add_argument("--rows", required=True)
    s.add_argument("--meta", required=True)
    s.add_argument("--out", required=True)
    g = sub.add_parser("generated")
    g.add_argument("--rows", required=True)
    g.add_argument("--protected", required=True)
    g.add_argument("--against", action="append", default=[], metavar="NAME=ROWS.jsonl")
    g.add_argument("--out", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--protected", required=True)
    t.add_argument("--source", action="append", default=[], metavar="NAME=PATH")
    t.add_argument("--v2-corpus")
    t.add_argument("--heldout-ids")
    t.add_argument("--out", required=True)
    p = sub.add_parser("gap")
    p.add_argument("--protected", required=True)
    p.add_argument("--v2-corpus", required=True)
    p.add_argument("--heldout-ids", required=True)
    p.add_argument(
        "--candidates", action="append", default=[], metavar="NAME=ROWS.jsonl"
    )
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    body: dict[str, Any]
    try:
        if args.cmd == "selfcheck":
            claimed = {str(m["id"]): m["norm_sha256"] for m in ha.read_jsonl(args.meta)}
            body = {
                "command": "selfcheck",
                "inputs": {
                    "rows": ha.file_sha256(args.rows),
                    "meta": ha.file_sha256(args.meta),
                },
                **ha.selfcheck(ha.read_jsonl(args.rows), claimed),
            }
            finding = body["mismatched"] > 0 or body["missing_claim"] > 0
        elif args.cmd == "generated":
            protected = ha.load_hash_list(args.protected)
            other = {}
            inputs = {
                "rows": ha.file_sha256(args.rows),
                "protected": ha.file_sha256(args.protected),
            }
            for name, path in _named(args.against).items():
                other[name] = {ha.item_sha256(r) for r in ha.read_jsonl(path)}
                inputs[name] = ha.file_sha256(path)
            body = {
                "command": "generated",
                "inputs": inputs,
                **ha.audit_generated(ha.read_jsonl(args.rows), protected, other),
            }
            finding = (
                body["protected_hit_count"] > 0
                or body["unhashable"] > 0
                or any(v for k, v in body.items() if k.startswith("overlap_with_"))
            )
        elif args.cmd == "gap":
            protected = ha.load_hash_list(args.protected)
            inputs = {
                "protected": ha.file_sha256(args.protected),
                "v2_corpus": ha.file_sha256(args.v2_corpus),
                "heldout_ids": ha.file_sha256(args.heldout_ids),
            }
            cands = {}
            for name, path in _named(args.candidates).items():
                cands[name] = list(ha.read_jsonl(path))
                inputs[name] = ha.file_sha256(path)
            body = {
                "command": "gap",
                "inputs": inputs,
                **ha.protection_gap(
                    _v2_gap_rows(args.v2_corpus, args.heldout_ids), protected, cands
                ),
            }
            touched = any(
                v for o in body["candidate_overlap"].values() for v in o.values()
            )
            finding = body["gap_rows"] > 0 or touched
        else:
            protected = ha.load_hash_list(args.protected)
            inputs = {"protected": ha.file_sha256(args.protected)}
            sources: dict[str, Iterable[Mapping[str, Any]]] = {}
            for name, path in _named(args.source).items():
                sources[name] = list(ha.read_jsonl(path))
                inputs[name] = ha.file_sha256(path)
            if bool(args.v2_corpus) != bool(args.heldout_ids):
                raise ValueError("--v2-corpus and --heldout-ids go together")
            if args.v2_corpus:
                sources.update(_v2_sources(args.v2_corpus, args.heldout_ids))
                inputs["v2_corpus"] = ha.file_sha256(args.v2_corpus)
                inputs["heldout_ids"] = ha.file_sha256(args.heldout_ids)
            body = {
                "command": "trace",
                "inputs": inputs,
                **ha.attribute_protected(protected, sources),
            }
            gaps = sum(
                v["source_hashes_absent_from_list"] for v in body["sources"].values()
            )
            body["coverage_gap_hashes"] = gaps
            finding = body["residual"] > 0 or gaps > 0
        body["finding"] = bool(finding)
        report = ha.seal(body)
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"{'FINDING' if finding else 'CLEAN'} {args.cmd} {report['report_sha256']}")
    return 1 if finding else 0


if __name__ == "__main__":
    sys.exit(main())
