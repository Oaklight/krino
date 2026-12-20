"""Auditable Canonical V2 -> V3 migration pilot (V2 is read only; its FAIL and pin are untouched).

Row-level screens in a fixed precedence, one reason per row, every row ledgered with old id, new id,
source, task, content sha and state (eligible / rejected / quarantined):

  invalid_label -> stsb sentinel -> constant-label sentinel -> benchmark family -> public eval split
  -> protected exact / near / shingle (heldout ids and clusters included) -> label conflict
  -> exact duplicate -> near duplicate -> license.

License is evaluated last, and only a supplied verdict file can resolve it.  Rows that pass every
other screen but lack a verdict are counted as ``eligible_pending_license``; nothing is invented.
A batch is written only if the independent V3 gate passes on the admitted rows; pending rows stay staged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.intake.normalize import content_key, sha256_json
from data.v3 import gates as G

V2_SHA = "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
# Licence verdicts.  Only "permissive" admits a row.  "restrictive" (non-commercial, credentialed,
# no-derivatives) rejects it.  "conditional" (share-alike or other terms that need an owner policy) and
# "unresolved" (or no verdict) keep it pending.  Nothing is inferred.
SEVERITY = {"permissive": 0, "unresolved": 1, "conditional": 2, "restrictive": 3}
GENERATED_SOURCES = {"synthetic", "typed_decisions"}  # text written by an LLM: the generator's terms also apply


def seed_source(row: dict[str, Any]) -> str | None:
    """Benchmark a synthetic row's state was copied from (None for pure-generation domains)."""
    from data.synthetic_templates import DOMAIN_TEMPLATES
    if str(row["source"]) != "synthetic":
        return None
    parts = str(row["id"]).split("-")
    return (DOMAIN_TEMPLATES.get(parts[1]) or {}).get("seed_source") if len(parts) > 2 else None


def license_key(row: dict[str, Any]) -> str:
    """Verdict key for a row: ``synthetic`` rows are keyed by seed domain, read from the id."""
    src = str(row["source"])
    if src == "synthetic":
        parts = str(row["id"]).split("-")
        if len(parts) > 2 and parts[1]:
            return f"synthetic:{parts[1]}"
    return src


def resolve_license(row: dict[str, Any], licenses: dict[str, str]) -> tuple[str, str]:
    """Worst of the seed/source verdict and, for LLM-written sources, the generator-terms verdict."""
    key = license_key(row)
    seed = licenses.get(key, licenses.get(str(row["source"]), "unresolved"))
    verdicts = {key: seed}
    if str(row["source"]) in GENERATED_SOURCES:
        verdicts["_generator_terms"] = licenses.get("_generator_terms", "unresolved")
    bad = {k: (v if v in SEVERITY else "unresolved") for k, v in verdicts.items()}
    worst_key = max(bad, key=lambda k: SEVERITY[bad[k]])
    return bad[worst_key], worst_key


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def label_ok(row: dict[str, Any]) -> str | None:
    q, lab = row["question"], row.get("label")
    if row.get("provenance") != "gold" or row.get("answerable") is False:
        return "invalid_label:not_gold_or_unanswerable"
    t = q.get("type")
    if t == "noul":
        return None if isinstance(lab, bool) else "invalid_label:noul_not_bool"
    if t == "choice":
        return None if isinstance(q.get("criteria"), dict) and lab in q["criteria"] else "invalid_label:choice_not_option"
    if t == "score":
        c = q.get("criteria")
        ok = isinstance(c, list) and isinstance(lab, (int, float)) and not isinstance(lab, bool) \
            and abs(lab - round(lab)) < 1e-9 and 0 <= round(lab) < len(c)
        return None if ok else "invalid_label:score_not_level"
    return "invalid_label:unknown_type"


def read_rows(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def screen(corpus: Path, protected: dict[str, Path], heldout: Path | None, licenses: dict[str, str],
           adjudicated: dict[str, str], seed: str, eval_fraction: float, log=print) -> dict[str, Any]:
    t0 = time.time()
    fams = G.families()
    ref, shg, pinfo = G.load_protected(protected)
    shg.adjudicated = {int(k, 16): v for k, v in adjudicated.items()}
    held_ids: set[str] = set()
    held_clusters: set[tuple[str, str]] = set()
    if heldout:
        h = json.loads(heldout.read_text())
        held_ids = set(h["ids"])
        held_clusters = {(c["source"], c["group"]) for c in h["clusters"]}
    log(f"protected loaded: {[(p['name'], p['rows']) for p in pinfo]} in {time.time() - t0:.0f}s")
    const_groups = G.constant_label_groups(read_rows(corpus))
    ledger: dict[str, dict[str, Any]] = {}
    survivors: list[dict[str, Any]] = []
    n = 0
    for row in read_rows(corpus):
        n += 1
        rid = str(row["id"])
        ent = {"old_id": rid, "source": row["source"], "task": row["question"]["type"], "legacy_split": row.get("split"),
               "state": "rejected", "reason": None, "new_id": None}
        ledger[rid] = ent
        why = None
        state = "rejected"
        c = G.canon(row)
        c["label"] = row.get("label")
        if (why := label_ok(row)):
            pass
        elif (why := G.sentinel_gate(row)):
            state = "quarantined"
        elif (G.public_split_token(rid) and (row["source"], G.public_split_token(rid)) in const_groups):
            why, state = "constant_label_sentinel", "quarantined"
        elif (why := G.source_split_gate(row, fams)):
            state = "quarantined"
        elif (seed_src := seed_source(row)) and (fam := G.benchmark_hit(seed_src, fams)):
            why, state = f"benchmark_family_seed:{fam}", "quarantined"  # state text is copied verbatim from the seed
        elif rid in held_ids or (row["source"], row.get("group")) in held_clusters:
            why, state = "protected_heldout_id_or_cluster", "quarantined"
        else:
            hit = ref.check(c)
            if hit:
                why, state = f"protected_{hit[0]}", "quarantined"
            else:
                sh = shg.check(c)
                if sh:
                    why, state = f"{sh[0]}", "quarantined"
        ent["reason"], ent["state"] = why, state if why else "pending"
        if not why:
            ent["content_key"] = content_key(c)
            survivors.append({"row": row, "canon": c})
        if n % 20000 == 0:
            log(f"screened {n} rows, survivors {len(survivors)}, {time.time() - t0:.0f}s")
    # label conflicts: same content, different labels -> quarantine every member
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in survivors:
        by_key[ledger[s["row"]["id"]]["content_key"]].append(s)
    conflict = {k for k, v in by_key.items() if len({json.dumps(x["row"]["label"]) for x in v}) > 1}
    kept: list[dict[str, Any]] = []
    for s in survivors:
        e = ledger[str(s["row"]["id"])]
        if e["content_key"] in conflict:
            e["state"], e["reason"] = "quarantined", "label_conflict"
        else:
            kept.append(s)
    # exact + near duplicates, deterministic candidate order independent of file order
    kept.sort(key=lambda s: hashlib.sha256(f"{seed}|{s['row']['id']}".encode()).hexdigest())
    idx = G.CandidateIndex()
    final: list[dict[str, Any]] = []
    for i, s in enumerate(kept):
        e = ledger[str(s["row"]["id"])]
        hit = idx.check(s["canon"])
        if hit:
            e["state"], e["reason"] = "rejected", f"{hit[0]}_of:{hit[1]}"
            continue
        idx.add(s["canon"])
        final.append(s)
        if i % 20000 == 0:
            log(f"dedup {i}/{len(kept)} kept {len(final)} {time.time() - t0:.0f}s")
    # license last
    eligible, pending, lic_rejected = [], [], Counter()
    for s in final:
        e = ledger[str(s["row"]["id"])]
        verdict, why = resolve_license(s["row"], licenses)
        if verdict == "permissive":
            e["state"], e["reason"] = "eligible", None
            eligible.append(s)
        elif verdict == "restrictive":
            e["state"], e["reason"] = "rejected", f"license_restrictive:{why}"
            lic_rejected[why] += 1
        else:
            e["state"], e["reason"] = "eligible_pending_license", f"license_{verdict}:{why}"
            pending.append(s)
    # global cluster split on eligible rows; ids and clusters assigned here, never from the legacy split
    out_rows = []
    for s in eligible:
        r = s["row"]
        cid = G.cluster_id(r)
        sha = ledger[str(r["id"])]["content_key"]
        new_id = "v3m-" + hashlib.sha256(f"{r['id']}|{sha}".encode()).hexdigest()[:14]
        ledger[str(r["id"])]["new_id"] = new_id
        out_rows.append({"id": new_id, "old_id": r["id"], "source": r["source"], "task_type": r["question"]["type"],
                         "state": r["state"], "question": r["question"], "label": r["label"], "cluster_id": cid,
                         "split": G.global_split(cid, seed, eval_fraction), "content_sha256": sha,
                         "provenance": "v2_migrated", "legacy_split": r.get("split")})
    return {"ledger": ledger, "rows": out_rows, "pending": len(pending), "license_rejected": dict(lic_rejected), "protected": pinfo, "n_rows": n,
            "elapsed_s": round(time.time() - t0), "const_groups": sorted(map(list, const_groups))}


def v3_gate(rows: list[dict[str, Any]], protected: dict[str, Path], adjudicated: dict[str, str], pending: int) -> dict[str, Any]:
    """Independent re-check on the output, with fresh indexes and no state shared with ``screen``."""
    res: dict[str, Any] = {"gate": "v3_migration", "rows": len(rows), "checks": {}}
    fams = G.families()
    ref, shg, _ = G.load_protected(protected)
    shg.adjudicated = {int(k, 16): v for k, v in adjudicated.items()}
    bad: dict[str, list[str]] = defaultdict(list)
    idx = G.CandidateIndex()
    for r in rows:
        c = G.canon(r)
        if G.source_split_gate(r, fams) or G.sentinel_gate(r):
            bad["source_gate"].append(r["id"])
        if ref.check(c):
            bad["protected_exact_or_near"].append(r["id"])
        if shg.check(c):
            bad["protected_shingle"].append(r["id"])
        hit = idx.check(c)
        if hit:
            bad[hit[0]].append(r["id"])
        else:
            idx.add(c)
    errs = G.check_global_disjoint(rows)
    if errs:
        bad["split_not_disjoint"] = errs[:20]
    res["checks"] = {k: len(v) for k, v in bad.items()}
    res["examples"] = {k: v[:5] for k, v in bad.items()}
    res["pending_license_rows"] = pending
    res["passed"] = bool(rows) and not bad
    res["note"] = "vacuous (no eligible rows)" if not rows else ""
    return res


def summarise(ledger: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_state_reason_task: dict[str, Counter] = defaultdict(Counter)
    by_source: dict[str, Counter] = defaultdict(Counter)
    for e in ledger.values():
        reason = (e["reason"] or "").split(":")[0]
        key = f"{e['state']}|{reason or 'ok'}"
        by_state_reason_task[key][e["task"]] += 1
        by_source[e["source"]][e["state"]] += 1
    return {"by_state_reason_task": {k: {**dict(v), "total": sum(v.values())} for k, v in sorted(by_state_reason_task.items())},
            "by_source_state": {k: dict(v) for k, v in sorted(by_source.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--protected", action="append", default=[], help="name=path (jsonl/json)")
    ap.add_argument("--heldout")
    ap.add_argument("--licenses", help="json {source: verdict}; absent means all unresolved")
    ap.add_argument("--assume-generator-terms", choices=sorted(SEVERITY),
                    help="PROVISIONAL what-if for the unresolved generator-terms verdict. The output is marked provisional, "
                         "written as rows.provisional.jsonl, and is not an accepted batch.")
    ap.add_argument("--adjudicated", help="json {shingle_hash_hex: reason}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first N rows of the corpus by sha order")
    a = ap.parse_args(argv)
    corpus = Path(a.corpus)
    digest = sha_file(corpus)
    if digest != V2_SHA:
        raise SystemExit(f"corpus sha256 {digest} is not the pinned canonical V2 {V2_SHA}")
    recipe = json.loads(G.RECIPE.read_text())
    seed, frac = recipe["split"]["seed"], float(recipe["split"]["eval_fraction"])
    protected = {kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in a.protected}
    if not protected:
        raise SystemExit("no protected references given: refusing to screen against nothing")
    licenses = json.loads(Path(a.licenses).read_text()) if a.licenses else {}
    if a.assume_generator_terms:
        licenses["_generator_terms"] = a.assume_generator_terms
    adjud = json.loads(Path(a.adjudicated).read_text()) if a.adjudicated else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = screen(corpus, protected, Path(a.heldout) if a.heldout else None, licenses, adjud, seed, frac)
    gate = v3_gate(res["rows"], protected, adjud, res["pending"])
    summ = summarise(res["ledger"])
    (out / "ledger.jsonl").write_text("".join(json.dumps({k: v for k, v in e.items() if k != "content_key"}) + "\n"
                                              for e in sorted(res["ledger"].values(), key=lambda e: e["old_id"])))
    wrote = False
    # admitted rows are written as soon as the independent gate passes; pending rows stay staged, not admitted
    if gate["passed"]:
        (out / ("rows.provisional.jsonl" if a.assume_generator_terms else "rows.jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res["rows"]))
        wrote = True
    man = {"schema": "v2-to-v3-migration/v1", "v2_corpus_sha256": digest, "v2_rows": res["n_rows"], "v2_status": "FAIL (unchanged)",
           "recipe_sha256": hashlib.sha256(G.RECIPE.read_bytes()).hexdigest(), "split_seed": seed, "eval_fraction": frac,
           "protected_references": res["protected"], "heldout_manifest_sha256": sha_file(Path(a.heldout)) if a.heldout else None,
           "license_verdicts_supplied": len(licenses), "adjudicated_shingles": len(adjud),
           "constant_label_groups": res["const_groups"], "eligible": len(res["rows"]), "eligible_pending_license": res["pending"],
           "license_rejected": res["license_rejected"], "gate": gate, "batch_written": wrote, "elapsed_s": res["elapsed_s"], "summary": summ,
           "ledger_sha256": sha_file(out / "ledger.jsonl"), "provisional_assumption": {"_generator_terms": a.assume_generator_terms} if a.assume_generator_terms else None,
           "accepted": bool(wrote and not a.assume_generator_terms),
           "rows_sha256": sha_file(out / ("rows.provisional.jsonl" if a.assume_generator_terms else "rows.jsonl")) if wrote else None}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("v2_rows", "eligible", "eligible_pending_license", "batch_written")} | {"gate_passed": gate["passed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
