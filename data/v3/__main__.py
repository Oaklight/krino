"""CLI: ``python -m data.v3 <command>``. Stdlib only; never touches V2 plans."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from data.v3 import recipe as R
from data.v3 import registry as G


def _lines(path: str | None) -> list[str]:
    if not path:
        return []
    return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _emit(obj: Any, out: str | None) -> None:
    text = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if out:
        with open(out, "x", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def _manifest(path: str) -> dict[str, Any]:
    m = R.load_json(path)
    errs = G.verify_manifest(m)
    if errs:
        raise G.RegistryError(f"{path}: " + "; ".join(errs))
    return m


def _check_denylist(recipe: dict[str, Any], path: str | None) -> None:
    if not path:
        return
    theirs = {R._norm_family(x) for x in R.load_json(path)}
    ours = {R._norm_family(x) for x in recipe["benchmark_exclusion"]["denylist_families"]}
    if theirs != ours:
        raise G.RegistryError(
            f"denylist mismatch: only intake={sorted(theirs - ours)} only recipe={sorted(ours - theirs)}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data.v3")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate-recipe")
    p.add_argument("recipe")
    p.add_argument("--catalog")
    p.add_argument("--denylist", help="intake benchmark_families.json; must match the recipe")

    p = sub.add_parser("allocate")
    p.add_argument("--recipe", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--denylist")
    p.add_argument("--out")
    p.add_argument("--strict", action="store_true", help="exit 2 if any shortfall")

    p = sub.add_parser("build-batch")
    p.add_argument("--recipe", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--batch-id", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--intake", help="intake dir: rows.jsonl, meta.jsonl, quarantine.jsonl")
    g.add_argument("--rows", help="native registry rows JSONL")
    p.add_argument("--out", required=True)

    p = sub.add_parser("verify")
    p.add_argument("manifest", nargs="+")

    p = sub.add_parser("screen")
    p.add_argument("manifest")
    p.add_argument("--recipe", required=True)
    p.add_argument("--protected-hashes")
    p.add_argument("--known-manifest", action="append", default=[])
    p.add_argument(
        "--allow-unprotected",
        action="store_true",
        help="screen with no protected hashes; the manifest records unprotected=true",
    )
    p.add_argument("--overlap-flags", help='JSONL {"row_id","ref","score"} from shingle/LSH matching')
    p.add_argument("--adjudications", help='JSONL {"row_id","ref","verdict","evidence","adjudicator"}')
    p.add_argument("--out", required=True)

    p = sub.add_parser("transition")
    p.add_argument("manifest")
    p.add_argument("--to", required=True, choices=G.ROW_STATES)
    p.add_argument("--reason", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rows-file", help="one row_id per line")
    g.add_argument("--all-in-state", choices=G.ROW_STATES)
    p.add_argument("--out", required=True)

    p = sub.add_parser("split")
    p.add_argument("manifest")
    p.add_argument("--recipe", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--known-manifest", action="append", default=[], help="earlier batches whose splits are inherited")
    p.add_argument("--out", required=True)

    p = sub.add_parser("check-split")
    p.add_argument("manifest", nargs="+")
    p.add_argument("--catalog", required=True)
    p.add_argument("--protected-hashes")

    p = sub.add_parser("ci-gate", help="fail-closed exact/near-dup, leakage and split gate")
    p.add_argument("--recipe", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--protected-hashes")
    p.add_argument("manifest", nargs="*")

    p = sub.add_parser("migration-ledger", help="old->new id ledger for V2-derived rows")
    p.add_argument("--out")
    p.add_argument("manifest", nargs="+")

    p = sub.add_parser("export-leakage-rows", help="join clusters/splits with text for the leakage gate")
    p.add_argument("--catalog", required=True)
    p.add_argument("--text", required=True, help='JSONL {"row_id","text","label","origin_split"}')
    p.add_argument("--assignment")
    p.add_argument("--out", required=True)
    p.add_argument("manifest", nargs="+")

    p = sub.add_parser("progress")
    p.add_argument("--recipe", required=True)
    p.add_argument("--plan")
    p.add_argument("manifest", nargs="*")

    p = sub.add_parser("select")
    p.add_argument("--recipe", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--out")
    p.add_argument("manifest", nargs="+")

    p = sub.add_parser("export-eval", help="emit krino.v3.batch_registry/1 for the evaluation agent")
    p.add_argument("--recipe", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--batch-role", action="append", required=True, metavar="ID=ROLE")
    p.add_argument("--assignment", required=True, help='JSONL {"row_id","batch_id"}')
    p.add_argument("--token-counts", required=True, help='JSONL {"row_id","tokens"} from the spec tokenizer')
    p.add_argument("--tokenizer-id", required=True)
    p.add_argument("--tokenizer-revision", required=True)
    p.add_argument("--protected-hashes")
    p.add_argument("--out")
    p.add_argument("manifest", nargs="+")

    p = sub.add_parser("report", help="exact exclusion counts and lineage over manifests")
    p.add_argument("--recipe", required=True)
    p.add_argument("--out")
    p.add_argument("manifest", nargs="+")

    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (R.RecipeError, G.RegistryError, FileExistsError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _run(a: argparse.Namespace) -> int:
    if a.cmd == "validate-recipe":
        rec = R.load_recipe(a.recipe)
        _check_denylist(rec, a.denylist)
        if a.catalog:
            errs = R.validate_catalog(R.load_json(a.catalog), rec)
            if errs:
                raise R.RecipeError("; ".join(errs))
        print(f"ok recipe_sha256={R.sha256_json(rec)}")
        return 0
    if a.cmd == "verify":
        bad = 0
        for p in a.manifest:
            errs = G.verify_manifest(R.load_json(p))
            print(f"{'FAIL' if errs else 'ok'} {p}" + "".join(f"\n  {e}" for e in errs))
            bad += bool(errs)
        return 1 if bad else 0
    if a.cmd == "allocate":
        rec = R.load_recipe(a.recipe)
        _check_denylist(rec, a.denylist)
        plan = R.allocate(rec, R.load_json(a.catalog))
        _emit(plan, a.out)
        return 2 if a.strict and plan["shortfall_total"] else 0
    if a.cmd == "build-batch":
        rec = R.load_recipe(a.recipe)
        cat = R.load_json(a.catalog)
        if a.intake:
            rows, quar = G.read_intake_dir(a.intake)
        else:
            rows, quar = [G.normalise_row(r) for r in G.read_jsonl(a.rows)], []
        m = G.new_batch(a.batch_id, rec, cat, rows, quar)
        G.write_manifest(m, a.out)
        print(f"wrote {a.out} sha256={m['manifest_sha256']} counts={m['counts']['by_state']}")
        return 0
    if a.cmd == "screen":
        rec = R.load_recipe(a.recipe)
        known = [
            r["content_sha256"]
            for p in a.known_manifest
            for r in _manifest(p)["rows"]
            if r["state"] == "accepted"
        ]
        m = G.screen(
            _manifest(a.manifest),
            rec,
            _lines(a.protected_hashes),
            known,
            allow_unprotected=a.allow_unprotected,
            overlap_flags=G.read_jsonl(a.overlap_flags) if a.overlap_flags else [],
            adjudications=G.read_jsonl(a.adjudications) if a.adjudications else [],
        )
        G.write_manifest(m, a.out)
        print(f"wrote {a.out} sha256={m['manifest_sha256']} counts={m['counts']['by_state']}")
        return 0
    if a.cmd == "transition":
        m = _manifest(a.manifest)
        ids = (
            _lines(a.rows_file)
            if a.rows_file
            else [r["row_id"] for r in m["rows"] if r["state"] == a.all_in_state]
        )
        out = G.transition(m, ids, a.to, a.reason)
        G.write_manifest(out, a.out)
        print(f"wrote {a.out} sha256={out['manifest_sha256']} moved={len(ids)}")
        return 0
    if a.cmd == "split":
        out = G.assign_split(
            _manifest(a.manifest),
            R.load_recipe(a.recipe),
            R.load_json(a.catalog),
            [_manifest(p) for p in a.known_manifest],
        )
        G.write_manifest(out, a.out)
        print(f"wrote {a.out} sha256={out['manifest_sha256']}")
        return 0
    if a.cmd == "check-split":
        errs = G.check_split(
            [_manifest(p) for p in a.manifest], R.load_json(a.catalog), _lines(a.protected_hashes)
        )
        for e in errs:
            print(f"FAIL {e}")
        print("ok" if not errs else f"{len(errs)} violation(s)")
        return 1 if errs else 0
    if a.cmd == "ci-gate":
        errs = G.ci_gate(
            R.load_recipe(a.recipe),
            R.load_json(a.catalog),
            [_manifest(p) for p in a.manifest],
            _lines(a.protected_hashes),
        )
        for e in errs:
            print(f"FAIL {e}")
        print("ci-gate: ok" if not errs else f"ci-gate: FAIL ({len(errs)})")
        return 1 if errs else 0
    if a.cmd == "migration-ledger":
        _emit(G.migration_ledger([_manifest(p) for p in a.manifest]), a.out)
        return 0
    if a.cmd == "export-leakage-rows":
        rows = G.leakage_rows(
            R.load_json(a.catalog),
            [_manifest(p) for p in a.manifest],
            {t["row_id"]: t for t in G.read_jsonl(a.text)},
            {x["row_id"]: x["batch_id"] for x in G.read_jsonl(a.assignment)} if a.assignment else None,
        )
        with open(a.out, "x", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n")
        print(f"wrote {a.out} rows={len(rows)}")
        return 0
    if a.cmd == "progress":
        plan = R.load_json(a.plan) if a.plan else None
        _emit(G.progress(R.load_recipe(a.recipe), [_manifest(p) for p in a.manifest], plan), None)
        return 0
    if a.cmd == "select":
        res = G.select(R.load_recipe(a.recipe), R.load_json(a.plan), [_manifest(p) for p in a.manifest])
        _emit(res, a.out)
        return 0
    if a.cmd == "report":
        _emit(G.exclusion_report([_manifest(p) for p in a.manifest], R.load_recipe(a.recipe)), a.out)
        return 0
    if a.cmd == "export-eval":
        roles = dict(x.split("=", 1) for x in a.batch_role)
        doc = G.export_eval(
            R.load_recipe(a.recipe),
            R.load_json(a.catalog),
            [_manifest(p) for p in a.manifest],
            roles,
            {r["row_id"]: r["batch_id"] for r in G.read_jsonl(a.assignment)},
            {r["row_id"]: r["tokens"] for r in G.read_jsonl(a.token_counts)},
            {"id": a.tokenizer_id, "revision": a.tokenizer_revision},
            _lines(a.protected_hashes),
        )
        _emit(doc, a.out)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
