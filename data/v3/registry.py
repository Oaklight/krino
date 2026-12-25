"""Immutable batch manifests, row lifecycle, screening, cluster-first split.

A manifest stores ids and hashes only, never row text. Its sha256 covers the
canonical JSON of everything except ``manifest_sha256`` itself. Any change
(transition, screening, split) writes a NEW manifest whose ``parent_sha256``
names the old one. Writers refuse to overwrite an existing file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.v3.recipe import (
    ROW_STATES,
    SCHEMA_VERSION,
    SPLITS,
    TASK_TYPES,
    benchmark_gate,
    source_tasks,
    migration_gate,
    quarantine_gate,
    canonical_json,
    order_key,
    sha256_json,
    task_quotas,
    validate_catalog,
)

TRANSITIONS = {
    "candidate": {"accepted", "quarantined", "rejected"},
    "quarantined": {"accepted", "rejected"},
    "accepted": {"quarantined", "rejected"},
    "rejected": set(),
}


class RegistryError(ValueError):
    """Invalid manifest, transition or split request."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file; blank lines are skipped."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def content_hash(rec: Mapping[str, Any]) -> str:
    """Resolve the content identity: norm_sha256, content_sha256 or hash(content)."""
    for k in ("norm_sha256", "content_sha256"):
        if rec.get(k):
            return str(rec[k])
    if "content" in rec:
        return hashlib.sha256(canonical_json(rec["content"]).encode()).hexdigest()
    raise RegistryError(f"row {rec.get('row_id') or rec.get('id')}: no content hash")


def normalise_row(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Map an intake or native record onto the registry row shape."""
    tags = list(rec.get("tags") or [])
    if rec.get("tool_api") and "tool_api" not in tags:
        tags.append("tool_api")
    row = {
        "row_id": str(rec.get("row_id") or rec["id"]),
        "source_id": str(rec.get("source_id") or rec["source"]),
        "task_type": rec["task_type"],
        "content_sha256": content_hash(rec),
        "tags": sorted(set(tags)),
        "state": "candidate",
    }
    for k in ("cluster_id", "benchmark_family", "provenance_tier", "source_row_id", "raw_sha256"):
        if rec.get(k):
            row[k] = str(rec[k])
    for k in (
        "seed_scenario",
        "internal_research_authorization",
        "public_release",
        "research_use_tier",
        "upstream_dataset",
        "derivation_recipe",
        "license_key",
        "generator_authorization"
    ):
        if rec.get(k) is not None:
            row[k] = rec[k]
    if rec.get("label_sentinel") or str(rec.get("label_status", "verified")) != "verified":
        row["label_sentinel"] = True
    if isinstance(rec.get("migration"), dict):
        row["migration"] = rec["migration"]
    if rec.get("corpus_lineage"):
        row["corpus_lineage"] = [str(x) for x in rec["corpus_lineage"]]
    if rec.get("fabricated"):
        row["fabricated"] = True
    return row


def read_intake_dir(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read an intake directory; return (candidate rows, quarantined rows)."""
    d = Path(path)
    meta = {m["id"]: m for m in read_jsonl(d / "meta.jsonl")}
    rows = []
    for r in read_jsonl(d / "rows.jsonl"):
        if r["id"] not in meta:
            raise RegistryError(f"rows.jsonl id {r['id']} has no meta.jsonl entry")
        rows.append(normalise_row({**meta[r["id"]], "id": r["id"]}))
    quarantined = []
    if (d / "quarantine.jsonl").exists():
        for q in read_jsonl(d / "quarantine.jsonl"):
            unhashed = not (q.get("norm_sha256") or q.get("content_sha256") or "content" in q)
            if unhashed:
                # Excluded before normalisation, so no content hash exists; use a
                # per-id placeholder that cannot collide with real content.
                q = {**q, "norm_sha256": hashlib.sha256(f"unhashed|{q['id']}".encode()).hexdigest()}
            row = normalise_row(q)
            if unhashed:
                row["content_unhashed"] = True
            row["state"] = "quarantined"
            row["reason"] = f"intake:{q.get('reason', 'unspecified')}"
            quarantined.append(row)
    return rows, quarantined


def _counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    by_state = {s: 0 for s in ROW_STATES}
    by_task = {t: 0 for t in TASK_TYPES}
    by_source: dict[str, int] = {}
    for r in rows:
        by_state[r["state"]] += 1
        by_task[r["task_type"]] += 1
        by_source[r["source_id"]] = by_source.get(r["source_id"], 0) + 1
    return {"by_state": by_state, "by_task": by_task, "by_source": dict(sorted(by_source.items()))}


def seal(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute derived fields and the manifest hash in place."""
    manifest["rows"] = sorted(manifest["rows"], key=lambda r: r["row_id"])
    manifest["row_count"] = len(manifest["rows"])
    manifest["counts"] = _counts(manifest["rows"])
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


def new_batch(
    batch_id: str,
    recipe: Mapping[str, Any],
    catalog: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    quarantined: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build a sealed candidate manifest; unknown sources are an error.

    A row of a source that fails the benchmark gate, or a row that itself
    names a benchmark family, is quarantined at build time (fail closed).
    """
    errs = validate_catalog(catalog, recipe)
    if errs:
        raise RegistryError("; ".join(errs))
    by_id = {s["source_id"]: s for s in catalog["sources"]}
    allowed = set(recipe["license_policy"]["allowed_verdicts"])
    out: dict[str, Any] = {}
    for r in quarantined:
        # Rows intake already excluded: kept for audit counts, never candidates, so
        # their source need not be in the catalog (it often is a benchmark source).
        r = dict(r)
        if r["row_id"] in out:
            raise RegistryError(f"duplicate row_id {r['row_id']}")
        r["state"] = "quarantined"
        out[r["row_id"]] = r
    for r in rows:
        r = dict(r)
        src = by_id.get(r["source_id"])
        if src is None:
            raise RegistryError(f"row {r['row_id']}: unknown source {r['source_id']}")
        if r["task_type"] not in source_tasks(src):
            raise RegistryError(f"row {r['row_id']}: task_type differs from its source")
        if r["row_id"] in out:
            raise RegistryError(f"duplicate row_id {r['row_id']}")
        why = None
        qwhy = quarantine_gate(src, recipe)
        if not qwhy and r.get("corpus_lineage"):
            qwhy = quarantine_gate({**src, "corpus_lineage": r["corpus_lineage"]}, recipe)
        if qwhy:
            r["state"], r["reason"] = "quarantined", f"quarantined_corpus_gate:{qwhy}"
            out[r["row_id"]] = r
            continue
        mwhy = migration_gate(r, src, recipe)
        if mwhy:
            r["state"], r["reason"] = "quarantined", f"migration_gate:{mwhy}"
            out[r["row_id"]] = r
            continue
        if r.get("label_sentinel"):
            r["state"], r["reason"] = "quarantined", "label_sentinel"
            out[r["row_id"]] = r
            continue
        if r.get("benchmark_family"):
            why = f"benchmark_family:{r['benchmark_family']}"
        else:
            why = benchmark_gate(src, recipe, by_id)
        if why:
            r["state"], r["reason"] = "quarantined", f"benchmark_gate:{why}"
        elif src.get("role", "train") != "train":
            r["state"], r["reason"] = "quarantined", "role=eval_only"
        elif src["license"]["verdict"] not in allowed:
            r["state"], r["reason"] = "quarantined", f"license={src['license']['verdict']}"
        out[r["row_id"]] = r
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "v3_batch_manifest",
        "batch_id": batch_id,
        "recipe_sha256": sha256_json(recipe),
        "catalog_sha256": sha256_json(catalog),
        "parent_sha256": None,
        "changes": [],
        "screening": None,
        "rows": list(out.values()),
    }
    return seal(manifest)


def verify_manifest(m: Mapping[str, Any]) -> list[str]:
    """Return integrity problems; empty means the manifest is sound."""
    errs = []
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    if m.get("manifest_sha256") != sha256_json(body):
        errs.append("manifest_sha256 does not match content")
    ids = [r["row_id"] for r in m["rows"]]
    if len(ids) != len(set(ids)):
        errs.append("duplicate row_id")
    if m.get("row_count") != len(ids):
        errs.append("row_count mismatch")
    for r in m["rows"]:
        if r["state"] not in ROW_STATES:
            errs.append(f"{r['row_id']}: bad state {r['state']}")
        if r["task_type"] not in TASK_TYPES:
            errs.append(f"{r['row_id']}: bad task_type")
        if r.get("split") and r["state"] != "accepted":
            errs.append(f"{r['row_id']}: split on a non-accepted row")
        if r.get("split") and r["split"] not in SPLITS:
            errs.append(f"{r['row_id']}: bad split")
        if r["state"] in ("quarantined", "rejected") and not r.get("reason"):
            errs.append(f"{r['row_id']}: {r['state']} without reason")
    if m.get("counts") != _counts(m["rows"]):
        errs.append("counts mismatch")
    return errs


def write_manifest(m: Mapping[str, Any], path: str | Path) -> Path:
    """Write a manifest; refuse to overwrite and refuse an unsound manifest."""
    errs = verify_manifest(m)
    if errs:
        raise RegistryError("; ".join(errs))
    p = Path(path)
    with open(p, "x", encoding="utf-8") as f:
        f.write(json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return p


def _child(m: Mapping[str, Any]) -> dict[str, Any]:
    child = json.loads(json.dumps(m))
    child["parent_sha256"] = m["manifest_sha256"]
    child["changes"] = []
    return child


def transition(
    m: Mapping[str, Any],
    row_ids: Sequence[str],
    to_state: str,
    reason: str,
) -> dict[str, Any]:
    """Move rows to ``to_state`` along the allowed edges; return a new manifest."""
    if not reason:
        raise RegistryError("a reason is required")
    if to_state not in ROW_STATES:
        raise RegistryError(f"unknown state {to_state}")
    child = _child(m)
    index = {r["row_id"]: r for r in child["rows"]}
    for rid in row_ids:
        r = index.get(rid)
        if r is None:
            raise RegistryError(f"unknown row {rid}")
        if to_state not in TRANSITIONS[r["state"]]:
            raise RegistryError(f"{rid}: {r['state']} -> {to_state} is not allowed")
        if to_state == "accepted" and not r.get("cluster_id"):
            raise RegistryError(f"{rid}: screening (cluster_id) is required before accept")
        child["changes"].append({"row_id": rid, "from": r["state"], "to": to_state, "reason": reason})
        r["state"], r["reason"] = to_state, reason
        if to_state != "accepted":
            r.pop("split", None)
    return seal(child)


def _find(parent: dict[str, str], x: str) -> str:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def screen(
    m: Mapping[str, Any],
    recipe: Mapping[str, Any],
    protected_hashes: Iterable[str] = (),
    known_hashes: Iterable[str] = (),
    cluster_method: str = "intake_cluster_id+exact",
    allow_unprotected: bool = False,
    overlap_flags: Sequence[Mapping[str, Any]] = (),
    adjudications: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Assign clusters, reject exact duplicates, quarantine protected overlap.

    Exact dedup keeps the row first in candidate order and rejects the rest.
    ``known_hashes`` are content hashes of rows already accepted in other
    batches. Near-duplicate clusters are kept whole, so they stay together in
    the split. A cluster that holds a protected hash is quarantined whole.
    """
    protected = set(protected_hashes)
    if not protected and not allow_unprotected:
        raise RegistryError(
            "no protected hashes given: screening would protect nothing "
            "(pass a real list, or allow_unprotected=True to record an unprotected batch)"
        )
    known = set(known_hashes)
    verdict: dict[tuple[str, str], Mapping[str, Any]] = {}
    for a in adjudications:
        if a.get("verdict") not in ("overlap", "cleared"):
            raise RegistryError(f"adjudication for {a.get('row_id')}: verdict must be overlap|cleared")
        if a["verdict"] == "cleared" and not (a.get("evidence") and a.get("adjudicator")):
            raise RegistryError(f"adjudication for {a['row_id']}: cleared needs evidence and adjudicator")
        verdict[(a["row_id"], a["ref"])] = a
    flagged_bad: dict[str, str] = {}
    cleared = 0
    for f in overlap_flags:
        v = verdict.get((f["row_id"], f["ref"]))
        if v is None:
            flagged_bad.setdefault(f["row_id"], "unadjudicated_overlap_flag")
        elif v["verdict"] == "overlap":
            flagged_bad[f["row_id"]] = "adjudicated_overlap"
        else:
            cleared += 1
    seed = recipe["candidate_order"]["seed"]
    child = _child(m)
    rows = child["rows"]
    parent = {r["row_id"]: r["row_id"] for r in rows}
    first_by_hash: dict[str, str] = {}
    by_label: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: (order_key(seed, r["source_id"], r["row_id"]), r["row_id"])):
        h = r["content_sha256"]
        if h in first_by_hash:
            parent[_find(parent, r["row_id"])] = _find(parent, first_by_hash[h])
        else:
            first_by_hash[h] = r["row_id"]
        label = r.get("cluster_id")
        if label:
            if label in by_label:
                parent[_find(parent, r["row_id"])] = _find(parent, by_label[label])
            else:
                by_label[label] = r["row_id"]
    members: dict[str, list[str]] = {}
    for r in rows:
        members.setdefault(_find(parent, r["row_id"]), []).append(r["row_id"])
    cid = {}
    for root, ids in members.items():
        name = "c:" + hashlib.sha256("|".join(sorted(ids)).encode()).hexdigest()[:16]
        for i in ids:
            cid[i] = name
    poisoned = {
        cid[r["row_id"]]
        for r in rows
        if r["content_sha256"] in protected or r["row_id"] in flagged_bad
    }
    kept_hash: set[str] = set()
    for r in sorted(rows, key=lambda r: (order_key(seed, r["source_id"], r["row_id"]), r["row_id"])):
        r["cluster_id"] = cid[r["row_id"]]
        if r["state"] != "candidate":
            continue
        h = r["content_sha256"]
        if r["cluster_id"] in poisoned:
            new = "quarantined"
            why = flagged_bad.get(r["row_id"], "protected_overlap")
        elif h in known:
            new, why = "rejected", "duplicate_of_accepted_in_other_batch"
        elif h in kept_hash:
            new, why = "rejected", "exact_duplicate"
        else:
            kept_hash.add(h)
            continue
        child["changes"].append({"row_id": r["row_id"], "from": "candidate", "to": new, "reason": why})
        r["state"], r["reason"] = new, why
    child["screening"] = {
        "exact_dedup": True,
        "cluster_method": cluster_method,
        "protected_hash_count": len(protected),
        "unprotected": not protected,
        "protected_hashes_sha256": hashlib.sha256("\n".join(sorted(protected)).encode()).hexdigest(),
        "known_hash_count": len(known),
        "overlap_flag_count": len(overlap_flags),
        "overlap_cleared": cleared,
        "adjudications_sha256": sha256_json(sorted(adjudications, key=lambda a: (a["row_id"], a["ref"]))),
    }
    return seal(child)


def _split_unit(seed: str, cluster_id: str) -> float:
    return int(hashlib.sha256(f"{seed}|{cluster_id}".encode()).hexdigest()[:8], 16) / 2**32


def assign_split(
    m: Mapping[str, Any],
    recipe: Mapping[str, Any],
    catalog: Mapping[str, Any],
    known: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Cluster-first split of accepted rows; existing splits are immutable.

    A cluster holding any row of an ``eval_only`` source goes whole to
    ``protected_eval``. Every other cluster goes whole to ``eval`` or ``train``
    by a seeded hash of its cluster id.
    """
    from fractions import Fraction

    spl = recipe["split"]
    frac = float(Fraction(str(spl["eval_fraction"])))
    role = {s["source_id"]: s.get("role", "train") for s in catalog["sources"]}
    child = _child(m)
    acc = [r for r in child["rows"] if r["state"] == "accepted"]
    if any(not r.get("cluster_id") for r in acc):
        raise RegistryError("accepted rows without cluster_id; run screen first")
    protected = {r["cluster_id"] for r in acc if role.get(r["source_id"]) == "eval_only"}
    existing: dict[str, str] = {}
    for r in acc:
        if r.get("split"):
            existing.setdefault(r["cluster_id"], r["split"])
    # Global key: the smallest content hash in the cluster, so identical content
    # lands on the same side in any batch, whatever its batch-local cluster id.
    key = {}
    for r in acc:
        key[r["cluster_id"]] = min(key.get(r["cluster_id"], r["content_sha256"]), r["content_sha256"])
    prior: dict[str, str] = {}
    for km in known:
        for r in km["rows"]:
            if r["state"] == "accepted" and r.get("split"):
                if prior.setdefault(r["content_sha256"], r["split"]) != r["split"]:
                    raise RegistryError(f"known manifests disagree on {r['content_sha256'][:12]}")
    for r in acc:
        c = r["cluster_id"]
        inherited = {prior[x["content_sha256"]] for x in acc if x["cluster_id"] == c and x["content_sha256"] in prior}
        if len(inherited) > 1:
            raise RegistryError(f"cluster {c} touches several earlier splits {sorted(inherited)}")
        if c in protected:
            want = "protected_eval"
        elif c in existing:
            want = existing[c]
        elif inherited:
            want = inherited.pop()
        else:
            want = "eval" if _split_unit(spl["seed"], key[c]) < frac else "train"
        if r.get("split") and r["split"] != want:
            raise RegistryError(f"{r['row_id']}: split is immutable ({r['split']} -> {want})")
        if not r.get("split"):
            r["split"] = want
            child["changes"].append({"row_id": r["row_id"], "split": want})
    return seal(child)


def check_split(
    manifests: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, Any],
    protected_hashes: Iterable[str] = (),
) -> list[str]:
    """Check split invariants across batches; empty means all hold."""
    errs: list[str] = []
    protected = set(protected_hashes)
    role = {s["source_id"]: s.get("role", "train") for s in catalog["sources"]}
    cluster_splits: dict[str, set[str]] = {}
    hash_splits: dict[str, set[str]] = {}
    for m in manifests:
        for r in m["rows"]:
            if r["state"] != "accepted":
                continue
            sp = r.get("split")
            if not sp:
                errs.append(f"{r['row_id']}: accepted without split")
                continue
            cluster_splits.setdefault(r.get("cluster_id", r["row_id"]), set()).add(sp)
            hash_splits.setdefault(r["content_sha256"], set()).add(sp)
            if sp == "train":
                if role.get(r["source_id"]) == "eval_only":
                    errs.append(f"{r['row_id']}: eval_only source in train")
                if r["content_sha256"] in protected:
                    errs.append(f"{r['row_id']}: protected hash in train")
    for c, s in cluster_splits.items():
        if len(s) > 1:
            errs.append(f"cluster {c} spans {sorted(s)}")
    for h, s in hash_splits.items():
        if len(s) > 1:
            errs.append(f"content {h[:12]} spans {sorted(s)}")
    return errs


def progress(
    recipe: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report effective eligible rows against the target, without extrapolation.

    Effective eligible = accepted and not protected_eval (train, eval or
    not yet split). Nothing else counts.
    """
    quotas = task_quotas(recipe)
    eff = {t: 0 for t in TASK_TYPES}
    per_source: dict[str, int] = {}
    tagged: dict[str, int] = {}
    for m in manifests:
        for r in m["rows"]:
            if r["state"] == "accepted" and r.get("split") != "protected_eval":
                eff[r["task_type"]] += 1
                per_source[r["source_id"]] = per_source.get(r["source_id"], 0) + 1
                for t in r.get("tags", []):
                    tagged[t] = tagged.get(t, 0) + 1
    over = []
    if plan:
        for t in plan["tasks"].values():
            for sid, spec in t["sources"].items():
                if per_source.get(sid, 0) > spec["cap"]:
                    over.append(sid)
    return {
        "target_rows": recipe["target_rows"],
        "effective_eligible": sum(eff.values()),
        "by_task": {t: {"quota": quotas[t], "have": eff[t]} for t in TASK_TYPES},
        "tagged_rows": tagged,
        "sources_over_cap": sorted(over),
        "complete": all(eff[t] >= quotas[t] for t in TASK_TYPES),
    }


def select(
    recipe: Mapping[str, Any],
    plan: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Pick accepted, non-protected rows per source in candidate order, up to the plan."""
    seed = recipe["candidate_order"]["seed"]
    pool: dict[str, list[Mapping[str, Any]]] = {}
    for m in manifests:
        for r in m["rows"]:
            if r["state"] == "accepted" and r.get("split") != "protected_eval":
                pool.setdefault(r["source_id"], []).append(r)
    chosen, short = [], {}
    for task, t in plan["tasks"].items():
        for sid, spec in t["sources"].items():
            rows = sorted(pool.get(sid, []), key=lambda r: (order_key(seed, sid, r["row_id"]), r["row_id"]))
            take = rows[: spec["rows"]]
            chosen += [r["row_id"] for r in take]
            if len(take) < spec["rows"]:
                short[sid] = spec["rows"] - len(take)
    return {"selected": chosen, "shortfall_by_source": short, "selected_rows": len(chosen)}


EVAL_SCHEMA = "krino.v3.batch_registry/1"


def batch_content_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Digest of a batch: the sorted (row_id, content hash) pairs."""
    return sha256_json(sorted([r["row_id"], r["content_sha256"]] for r in rows))


def export_eval(
    recipe: Mapping[str, Any],
    catalog: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
    batch_roles: Mapping[str, str],
    assignment: Mapping[str, str],
    token_counts: Mapping[str, int],
    tokenizer: Mapping[str, str],
    protected_hashes: Iterable[str] = (),
) -> dict[str, Any]:
    """Build the ``krino.v3.batch_registry/1`` document for the evaluation agent.

    ``assignment`` maps row_id to an evaluation batch id and is an explicit
    input; the registry never guesses membership. Only accepted rows in the
    ``train`` split can be assigned. Token counts come from the caller's
    tokenizer, because the registry stores no row text. A missing count, an
    unknown row or a role mismatch raises, so nothing is padded or guessed.
    Audit fields are recomputed from the rows, not asserted.
    """
    by_src = {s["source_id"]: s for s in catalog["sources"]}
    all_rows = {}
    for m in manifests:
        for r in m["rows"]:
            if r["row_id"] in all_rows:
                raise RegistryError(f"row_id {r['row_id']} appears in more than one manifest")
            all_rows[r["row_id"]] = r
    eval_hashes = {
        r["content_sha256"] for r in all_rows.values() if r["state"] == "accepted" and r.get("split") == "eval"
    }
    prot_hashes = {
        r["content_sha256"]
        for r in all_rows.values()
        if r["state"] == "accepted" and r.get("split") == "protected_eval"
    } | set(protected_hashes)
    members: dict[str, list[Mapping[str, Any]]] = {b: [] for b in batch_roles}
    for rid, bid in sorted(assignment.items()):
        if bid not in members:
            raise RegistryError(f"row {rid}: unknown batch {bid}")
        r = all_rows.get(rid)
        if r is None:
            raise RegistryError(f"row {rid}: not in any manifest")
        if r["state"] != "accepted" or r.get("split") != "train":
            raise RegistryError(f"row {rid}: only accepted train-split rows can be batched")
        if rid not in token_counts:
            raise RegistryError(f"row {rid}: no token count (registry will not guess)")
        members[bid].append(r)
    docs = []
    hashes = {b: {r["content_sha256"] for r in rs} for b, rs in members.items()}
    for bid, role in batch_roles.items():
        rs = members[bid]
        for r in rs:
            if role in TASK_TYPES and r["task_type"] != role:
                raise RegistryError(f"row {r['row_id']}: task {r['task_type']} in {role} batch {bid}")
            if role == "tool_api" and "tool_api" not in r.get("tags", []):
                raise RegistryError(f"row {r['row_id']}: untagged row in tool_api batch {bid}")
        v2_hits: list[str] = []
        for r in rs:
            src = by_src[r["source_id"]]
            qw = quarantine_gate(
                {
                    **src,
                    "corpus_lineage": [
                        *r.get("corpus_lineage", []),
                        *src.get("corpus_lineage", []),
                        src.get("source_family") or src["source_id"],
                    ],
                },
                recipe,
            )
            if qw:
                v2_hits.append(r["row_id"])
                raise RegistryError(f"row {r['row_id']}: quarantined corpus in export ({qw})")
        rows = {t: sum(1 for r in rs if r["task_type"] == t) for t in TASK_TYPES}
        tokens = {
            t: sum(int(token_counts[r["row_id"]]) for r in rs if r["task_type"] == t) for t in TASK_TYPES
        }
        gate_bad = sum(
            1
            for r in rs
            if r.get("benchmark_family") or benchmark_gate(by_src[r["source_id"]], recipe, by_src)
        )
        docs.append(
            {
                "batch_id": bid,
                "role": role,
                "content_sha256": batch_content_sha256(rs),
                "eligible_rows": len(rs),
                "rows": rows,
                "tokens": tokens,
                "tool_api_rows": sum(1 for r in rs if "tool_api" in r.get("tags", [])),
                "source_families": sorted(
                    {by_src[r["source_id"]].get("source_family") or r["source_id"] for r in rs}
                ),
                "benchmark_family_audit": {"checked": True, "benchmark_family_rows": gate_bad},
                "lineage": {
                    "rows_without_lineage": sum(1 for r in rs if not r.get("source_row_id")),
                    "synthetic_without_source_lineage": sum(
                        1
                        for r in rs
                        if by_src[r["source_id"]].get("source_kind") == "synthetic_derived"
                        and (not r.get("source_row_id") or not by_src[r["source_id"]].get("derived_from"))
                    ),
                },
                "quarantine_audit": {
                    "checked": True,
                    "canonical_v2_rows": len(v2_hits),
                    "v2_migrated_rows": sum(1 for r in rs if r.get("migration")),
                },
                "fabricated_rows": sum(1 for r in rs if r.get("fabricated")),
                "overlap": {
                    "eval_rows": sum(1 for r in rs if r["content_sha256"] in eval_hashes),
                    "protected_eval_rows": sum(1 for r in rs if r["content_sha256"] in prot_hashes),
                    "other_batches": {
                        o: len(hashes[bid] & hashes[o]) for o in sorted(batch_roles) if o != bid
                    },
                },
            }
        )
    return {"schema": EVAL_SCHEMA, "tokenizer": dict(tokenizer), "batches": docs}


def exclusion_report(
    manifests: Sequence[Mapping[str, Any]], recipe: Mapping[str, Any]
) -> dict[str, Any]:
    """Exact exclusion counts and lineage coverage across manifests.

    Counts are over the rows in the given manifests only. Nothing is
    extrapolated, and an empty input gives zeros.
    """
    by_reason: dict[str, int] = {}
    by_gate: dict[str, int] = {}
    by_task_state: dict[str, dict[str, int]] = {t: {s: 0 for s in ROW_STATES} for t in TASK_TYPES}
    reason_by_task: dict[str, dict[str, int]] = {t: {} for t in TASK_TYPES}
    mig_states = {s: 0 for s in ROW_STATES}
    per_source: dict[str, dict[str, int]] = {}
    states = {s: 0 for s in ROW_STATES}
    no_lineage = 0
    for m in manifests:
        for r in m["rows"]:
            states[r["state"]] += 1
            by_task_state[r["task_type"]][r["state"]] += 1
            if r.get("migration"):
                mig_states[r["state"]] += 1
            ps = per_source.setdefault(r["source_id"], {s: 0 for s in ROW_STATES})
            ps[r["state"]] += 1
            if not r.get("source_row_id"):
                no_lineage += 1
            if r["state"] in ("quarantined", "rejected"):
                reason = r["reason"]
                by_reason[reason] = by_reason.get(reason, 0) + 1
                rt = reason_by_task[r["task_type"]]
                rt[reason] = rt.get(reason, 0) + 1
                gate = reason.split(":", 1)[0].split("=", 1)[0]
                by_gate[gate] = by_gate.get(gate, 0) + 1
    return {
        "recipe_sha256": sha256_json(recipe),
        "canonical_v2_leakage_gate": recipe["quarantined_corpora"]["leakage_gate_status"],
        "manifests": [{"batch_id": m["batch_id"], "manifest_sha256": m["manifest_sha256"]} for m in manifests],
        "rows_total": sum(states.values()),
        "by_state": states,
        "excluded_by_gate": dict(sorted(by_gate.items())),
        "excluded_by_reason": dict(sorted(by_reason.items())),
        "by_task_and_state": by_task_state,
        "excluded_by_reason_and_task": {t: dict(sorted(v.items())) for t, v in reason_by_task.items()},
        "v2_migration_rows_by_state": mig_states,
        "per_source": dict(sorted(per_source.items())),
        "rows_without_lineage": no_lineage,
        "unprotected_screens": [
            m["batch_id"] for m in manifests if (m.get("screening") or {}).get("unprotected")
        ],
    }


def ci_gate(
    recipe: Mapping[str, Any],
    catalog: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
    protected_hashes: Iterable[str] = (),
) -> list[str]:
    """Fail-closed CI gate over manifests; an empty list means every check held.

    Covers: manifest hashes and recipe pin, accepted rows only from sources that
    pass every gate, no sentinel or benchmark-tagged accepted row, screening
    evidence (exact dedup on, protected hashes present) for every manifest with
    accepted rows, no content hash accepted twice (exact duplicate, also across
    manifests), and split invariants including cluster purity.
    """
    errs: list[str] = []
    if not manifests:
        return ["no manifests given (fail closed)"]
    by_src = {s["source_id"]: s for s in catalog["sources"]}
    allowed = set(recipe["license_policy"]["allowed_verdicts"])
    rsha = sha256_json(recipe)
    seen: dict[str, str] = {}
    for m in manifests:
        bid = m.get("batch_id", "?")
        errs += [f"{bid}: {e}" for e in verify_manifest(m)]
        if m.get("recipe_sha256") != rsha:
            errs.append(f"{bid}: built under a different recipe")
        acc = [r for r in m["rows"] if r["state"] == "accepted"]
        scr = m.get("screening")
        if acc:
            if not scr or not scr.get("exact_dedup"):
                errs.append(f"{bid}: accepted rows without exact-dedup screening")
            elif scr.get("unprotected") or not scr.get("protected_hash_count"):
                errs.append(f"{bid}: accepted rows screened with no protected hashes")
        for r in acc:
            src = by_src.get(r["source_id"])
            who = f"{bid}/{r['row_id']}"
            if src is None:
                errs.append(f"{who}: unknown source")
                continue
            ref = {**src, "corpus_lineage": [*src.get("corpus_lineage", []), *r.get("corpus_lineage", [])]}
            for gate, why in (
                ("quarantined_corpus", quarantine_gate(ref, recipe)),
                ("benchmark", benchmark_gate(src, recipe, by_src)),
            ):
                if why:
                    errs.append(f"{who}: accepted despite {gate} gate ({why})")
            mw = migration_gate(r, src, recipe)
            if mw:
                errs.append(f"{who}: accepted despite migration gate ({mw})")
            if r.get("benchmark_family"):
                errs.append(f"{who}: accepted with benchmark_family {r['benchmark_family']}")
            if r.get("label_sentinel"):
                errs.append(f"{who}: accepted with a sentinel label")
            if src["license"]["verdict"] not in allowed:
                errs.append(f"{who}: accepted with license {src['license']['verdict']}")
            if src.get("role", "train") != "train" and r.get("split") != "protected_eval":
                errs.append(f"{who}: eval_only source outside protected_eval")
            h = r["content_sha256"]
            if h in seen:
                errs.append(f"{who}: exact duplicate of {seen[h]}")
            else:
                seen[h] = who
    errs += check_split(manifests, catalog, protected_hashes)
    return errs


def migration_ledger(manifests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Old-to-new id ledger for V2-derived rows, with reason, hashes and counts.

    The ledger is derived from the manifests only, sorted by new id, and
    carries its own sha256 so a run can be reproduced and compared.
    """
    rows = []
    for m in manifests:
        for r in m["rows"]:
            mig = r.get("migration")
            if not mig:
                continue
            rows.append(
                {
                    "v2_id": mig["v2_id"],
                    "v3_id": r["row_id"],
                    "source_id": r["source_id"],
                    "task_type": r["task_type"],
                    "state": r["state"],
                    "reason": r.get("reason"),
                    "content_sha256": r["content_sha256"],
                    "v2_row_sha256": mig["v2_row_sha256"],
                    "v2_corpus_sha256": mig["v2_corpus_sha256"],
                    "legacy_split": mig.get("legacy_split"),
                    "v3_split": r.get("split"),
                    "batch_manifest_sha256": m["manifest_sha256"],
                }
            )
    rows.sort(key=lambda x: x["v3_id"])
    counts: dict[str, dict[str, int]] = {}
    for x in rows:
        c = counts.setdefault(x["task_type"], {s: 0 for s in ROW_STATES})
        c[x["state"]] += 1
    return {"kind": "v3_migration_ledger", "rows": rows, "counts_by_task": counts, "row_count": len(rows), "ledger_sha256": sha256_json(rows)}


LEAKAGE_ROWS_SCHEMA = "krino.v3.leakage_rows/1"


def leakage_rows(
    catalog: Mapping[str, Any],
    manifests: Sequence[Mapping[str, Any]],
    texts: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Join registry clusters and splits with intake text for the independent leakage gate.

    ``texts`` maps row_id to ``{text, label, origin_split}``. Only accepted rows
    are emitted, and a missing text raises. ``protected_eval`` maps to pool
    ``eval``. The registry never invents text or labels.
    """
    by_src = {s["source_id"]: s for s in catalog["sources"]}
    out = []
    for m in manifests:
        for r in m["rows"]:
            if r["state"] != "accepted":
                continue
            t = texts.get(r["row_id"])
            if t is None or "text" not in t:
                raise RegistryError(f"row {r['row_id']}: no text for the leakage gate")
            sp = r.get("split")
            if sp is None:
                raise RegistryError(f"row {r['row_id']}: accepted without split")
            src = by_src[r["source_id"]]
            row = {
                "schema": LEAKAGE_ROWS_SCHEMA,
                "row_id": r["row_id"],
                "pool": "train" if sp == "train" else "eval",
                "split": sp,
                "cluster_id": r["cluster_id"],
                "source_id": r["source_id"],
                "source_family": src.get("source_family") or r["source_id"],
                "origin_split": t.get("origin_split"),
                "label": t.get("label"),
                "text": t["text"],
                "item_sha256": r["content_sha256"],
            }
            if t.get("state_sha256"):
                row["state_sha256"] = t["state_sha256"]
            if sp == "train" and assignment and r["row_id"] in assignment:
                row["batch"] = assignment[r["row_id"]]
            out.append(row)
    return sorted(out, key=lambda x: x["row_id"])
