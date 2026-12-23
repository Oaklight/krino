"""CLI for the sharded V3 generation runner.

    python -m data.generator_bakeoff.scale_cli plan  --out DIR --per-task choice=400,noul=160,score=160 --shards 8 --prefix x
    python -m data.generator_bakeoff.scale_cli run   --prompts FILE --dir DIR --workers 64 [--shard I --shards N]
    python -m data.generator_bakeoff.scale_cli merge --dirs D0 D1 ... --out DIR

``plan`` and ``run`` import ``data.v3.gen_stage`` (the production stage) for prompt text, routing and
the tunnel transport; ``merge`` and the runner itself do not.  The API key is read from the
``LLM_API_KEY`` environment variable only.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from . import prompts as P
from . import scale
from . import sources as S


def source_identity(domain: str, record: dict[str, Any]) -> str:
    normalized = dict(record)
    if domain == "zone":
        normalized["year"] = normalized.get("year", S.YEAR)
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

DOMAIN_WEIGHTS = {"pkg": 0.55, "unicode": 0.40, "zone": 0.05}  # zone has only ~330 distinct records


def build_scale_prompts(per_task: dict[str, int], seed: int, prefix: str, G: Any, *, domains_to_use: dict[str, float] | None = None, generators: tuple[str, ...] | None = None, solvers: tuple[str, ...] | None = None, generation_effort: str | None = None, exclude_prompts: list[Path] | None = None, pool_size: int = 2500, zone_year: int = S.YEAR) -> list[dict[str, Any]]:
    """Like ``gen_stage.build_stage_prompts`` for a larger set, with ids that cannot collide.

    Domain mix is weighted toward the domains with many distinct records; sources are
    drawn without replacement while the pool lasts, so repeated sources are the exception.
    """
    rng = random.Random(seed)
    domain_weights = domains_to_use or DOMAIN_WEIGHTS
    excluded = {domain: set() for domain in domain_weights}
    for path in exclude_prompts or []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            domain = old.get("domain")
            if domain in excluded:
                excluded[domain].update(source_identity(domain, r) for r in old.get("records", []))
    pools = {}
    for domain in domain_weights:
        if domain == "pkg":
            pool = S.load_pkg_pool(rng, 6000)
        elif domain == "unicode":
            pool = S.load_unicode_pool(rng, pool_size)
        else:
            pool = S.load_zone_pool(rng, 100000, year=zone_year)
        pools[domain] = [r for r in pool if source_identity(domain, r) not in excluded[domain]]
    cursor = {d: 0 for d in pools}
    used_records = {d: set() for d in pools}
    weights = G.routing_weights(generators)
    domains = list(domain_weights)
    prompts: list[dict[str, Any]] = []
    for task, n in per_task.items():
        gens = G._assign(n, weights[task], rng)
        cum, acc = [], 0.0
        for d in domains:
            acc += domain_weights[d]
            cum.append(acc)
        for i in range(n):
            u = (i + 0.5) / n
            domain = next(d for d, c in zip(domains, cum) if u * cum[-1] <= c + 1e-9)
            size = "long" if (i // 3) % 2 else "short"
            diff = "hard" if (i // 6) % 2 else "easy"
            k = P.N_RECORDS[size]
            pool = pools[domain]
            if len(pool) < k or cursor[domain] + k > len(pool):
                raise ValueError(f"insufficient fresh {domain} records for {per_task}; expand the source pool")
            start = cursor[domain]
            cursor[domain] += k
            selected_records = pool[start:start + k]
            identities = [source_identity(domain, r) for r in selected_records]
            if len(set(identities)) != len(identities) or used_records[domain].intersection(identities):
                raise ValueError(f"source record reuse detected in {domain} at prompt {i}")
            used_records[domain].update(identities)
            option_count = 4
            if task == "choice" and generators and len(generators) == 1:
                option_count = (4, 8, 32)[i % 3]
            p = {"prompt_id": f"{task}:{domain}-{size}-{diff}-{prefix}{i:05d}", "task": task, "source_id": f"{domain}-{prefix}{i:05d}",
                 "domain": domain, "size": size, "difficulty": diff, "instr_len": "short" if i % 2 == 0 else "long",
                 "state": S.render_state(domain, selected_records, size, rng), "records": selected_records,
                 "fields": P._field_names(domain), "generator": gens[i], "option_count": option_count,
                 "generation_effort": generation_effort}
            if task == "noul":
                p["want_label"] = bool(i % 2)
            prompts.append(p)
    wraps = {d: len(used_records[d]) - cursor[d] for d in pools}
    if any(wraps.values()):
        raise ValueError(f"source pool reuse is forbidden: {wraps}")
    build_scale_prompts.last_pool_sizes = {d: len(p) for d, p in pools.items()}  # type: ignore[attr-defined]
    build_scale_prompts.last_excluded = {d: len(v) for d, v in excluded.items()}  # type: ignore[attr-defined]
    solver_models = [m for m in (solvers or generators or G.ACTIVE) if m != "muse-spark-open"]
    rng.shuffle(prompts)
    for j, p in enumerate(sorted(prompts, key=lambda p: p["prompt_id"])):
        others = [m for m in solver_models if m != p["generator"]] or solver_models
        p["solver"] = others[j % len(others)]
    build_scale_prompts.last_wraps = wraps  # type: ignore[attr-defined]
    return sorted(prompts, key=lambda p: p["prompt_id"])


def _parse_per_task(s: str) -> dict[str, int]:
    return {k: int(v) for k, v in (kv.split("=") for kv in s.split(","))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--out", required=True)
    pl.add_argument("--per-task", required=True)
    pl.add_argument("--shards", type=int, required=True)
    pl.add_argument("--seed", type=int, default=20261221)
    pl.add_argument("--prefix", default="x")
    pl.add_argument("--alcf-only", action="store_true", help="Exclude unresolved pkg and route only confirmed ALCF generators")
    pl.add_argument("--generator", action="append", default=[], help="Restrict generation to this approved ALCF model (repeatable)")
    pl.add_argument("--solver", action="append", default=[], help="Restrict independent solving to this approved ALCF model (repeatable)")
    pl.add_argument("--generation-effort", choices=["high"], help="Request high reasoning effort for nemochonk-flash generation")
    pl.add_argument("--exclude-prompts", action="append", default=[], help="Prior prompts.jsonl whose source records must not be reused")
    pl.add_argument("--pool-size", type=int, default=2500)
    pl.add_argument("--zone-year", type=int, default=S.YEAR)
    pl.add_argument("--gateway-evidence", help="Existing gateway listing binding ALCF model hosting")
    rn = sub.add_parser("run")
    rn.add_argument("--prompts", required=True)
    rn.add_argument("--dir", required=True)
    rn.add_argument("--workers", type=int, default=32)
    rn.add_argument("--initial-per-model", type=int, default=8)
    rn.add_argument("--max-per-model", type=int, default=32)
    rn.add_argument("--timeout", type=float, default=150.0)
    rn.add_argument("--executor-workers", type=int, default=0, help="Explicit HTTP executor size; required above 32 workers")
    rn.add_argument("--admission-manifest", help="Pinned owner decision required before any generation call")
    rn.add_argument("--require-alcf-plan", action="store_true", help="Refuse non-ALCF models or unresolved source domains")
    rn.add_argument("--gateway-evidence", help="Existing gateway listing binding ALCF model hosting")
    rn.add_argument("--backfill-legacy-fingerprints", action="store_true", help="Backfill missing fingerprints only from fully recomputed current requests")
    rn.add_argument("--shard", type=int)
    rn.add_argument("--shards", type=int, default=1)
    mg = sub.add_parser("merge")
    mg.add_argument("--dirs", nargs="+", required=True)
    mg.add_argument("--out", required=True)
    mg.add_argument("--admission-manifest", help="Pinned owner decision for merged evidence")
    mg.add_argument("--gateway-evidence", help="Gateway listing for merged evidence")
    a = ap.parse_args(argv)

    if a.cmd == "merge":
        from data.v3.admission import (
            decision_record,
            require_pinned_decision,
            validate_gateway_evidence,
        )
        if not a.admission_manifest or not a.gateway_evidence:
            raise SystemExit("merge requires --admission-manifest and --gateway-evidence")
        policy_path = Path(a.admission_manifest)
        policy = json.loads(policy_path.read_text())
        if policy != decision_record():
            raise SystemExit("admission manifest does not match the pinned ALCF owner decision")
        require_pinned_decision(policy)
        gateway = validate_gateway_evidence(Path(a.gateway_evidence))
        out = Path(a.out)
        stats = scale.merge_ledgers([Path(d) for d in a.dirs], out)
        prompt_files = sorted(out.glob("prompts*.jsonl"))
        shard_evidence_path = out / "generation_admission_evidence.json"
        shard_evidence = json.loads(shard_evidence_path.read_text()) if shard_evidence_path.exists() else {}
        evidence = {"prompts_sha256": hashlib.sha256(b"".join(path.read_bytes() for path in prompt_files)).hexdigest(),
                    "ledger_sha256": hashlib.sha256((out / "calls.jsonl").read_bytes()).hexdigest(),
                    "owner_decision_canonical_sha256": __import__("data.v3.admission", fromlist=["canonical_decision_sha256"]).canonical_decision_sha256(policy),
                    "owner_decision_file_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                    "gateway_evidence": gateway,
                    "merge": shard_evidence.get("merge", {"shard_directories": [str(Path(d)) for d in a.dirs]}),
                    "evidence_provenance": "cli-validated-merged-evidence/v1"}
        (out / "generation_admission_evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(json.dumps(stats))
        return 0

    from data.v3 import gen_stage as G

    if a.cmd == "plan":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        from data.v3.admission import (
            ALCF_DOMAIN_WEIGHTS,
            ALCF_GENERATORS,
            validate_gateway_evidence,
        )
        if a.alcf_only:
            if not a.gateway_evidence:
                raise SystemExit("--gateway-evidence is required for --alcf-only")
            validate_gateway_evidence(Path(a.gateway_evidence))
        allowed = tuple(a.generator) if a.generator else tuple(sorted(ALCF_GENERATORS)) if a.alcf_only else None
        solver_allowed = tuple(a.solver) if a.solver else allowed
        if allowed and not set(allowed) <= ALCF_GENERATORS:
            raise SystemExit("all --generator values must be confirmed ALCF generators")
        if solver_allowed and not set(solver_allowed) <= ALCF_GENERATORS:
            raise SystemExit("all --solver values must be confirmed ALCF generators")
        if a.generation_effort and allowed != ("nemochonk-flash",):
            raise SystemExit("--generation-effort high requires --generator nemochonk-flash only")
        domain_weights = ALCF_DOMAIN_WEIGHTS if a.alcf_only else None
        prompts = build_scale_prompts(_parse_per_task(a.per_task), a.seed, a.prefix, G, domains_to_use=domain_weights, generators=allowed, solvers=solver_allowed, generation_effort=a.generation_effort, exclude_prompts=[Path(x) for x in a.exclude_prompts], pool_size=a.pool_size, zone_year=a.zone_year)
        shards = scale.split_shards(prompts, a.shards)
        for i, sh in enumerate(shards):
            d = out / f"shard-{i:03d}-of-{a.shards:03d}"
            d.mkdir(exist_ok=True)
            (d / "prompts.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in sh))
        man = {"n_prompts": len(prompts), "shards": a.shards, "per_shard": [len(s) for s in shards], "seed": a.seed, "prefix": a.prefix,
               "by_task_generator": {f"{t}/{g}": n for (t, g), n in sorted(Counter((p["task"], p["generator"]) for p in prompts).items())},
               "by_domain": dict(Counter(p["domain"] for p in prompts)), "pool_records_reused": build_scale_prompts.last_wraps,  # type: ignore[attr-defined]
               "alcf_only": a.alcf_only, "generators": sorted({p["generator"] for p in prompts}), "solvers": sorted({p["solver"] for p in prompts}),
               "generation_effort": a.generation_effort, "fresh_pool_sizes": build_scale_prompts.last_pool_sizes,  # type: ignore[attr-defined]
               "excluded_prior_records": build_scale_prompts.last_excluded,  # type: ignore[attr-defined]
               "zone_year": a.zone_year, "gateway_evidence": validate_gateway_evidence(Path(a.gateway_evidence)) if a.gateway_evidence else None,
               "prompt_ids_sha256": hashlib.sha256("\n".join(p["prompt_id"] for p in prompts).encode()).hexdigest()}
        (out / "plan.json").write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(man))
        return 0

    from data.v3.admission import (
        decision_record,
        require_pinned_decision,
        validate_gateway_evidence,
    )
    if not a.admission_manifest:
        raise SystemExit("--admission-manifest is required before generation")
    policy_path = Path(a.admission_manifest)
    import json as _json
    policy = _json.loads(policy_path.read_text())
    if policy != decision_record():
        raise SystemExit("admission manifest does not match the pinned ALCF owner decision")
    require_pinned_decision(policy)
    gateway_evidence = validate_gateway_evidence(Path(a.gateway_evidence)) if a.gateway_evidence else None
    if a.require_alcf_plan and gateway_evidence is None:
        raise SystemExit("--gateway-evidence is required with --require-alcf-plan")
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set (pass it through the environment; it is never written to disk)")
    prompt_bytes = Path(a.prompts).read_bytes()
    prompts = [json.loads(l) for l in prompt_bytes.splitlines() if l.strip()]
    if a.require_alcf_plan:
        from data.v3.admission import (
            ALCF_DOMAIN_WEIGHTS,
            ALCF_GENERATORS,
            validate_gateway_evidence,
        )
        if gateway_evidence is None:
            raise SystemExit("--gateway-evidence is required with --require-alcf-plan")
        bad = [p["prompt_id"] for p in prompts if p.get("domain") not in ALCF_DOMAIN_WEIGHTS
               or p.get("generator") not in ALCF_GENERATORS or p.get("solver") not in ALCF_GENERATORS]
        if bad:
            raise SystemExit(f"non-ALCF or unresolved-source prompts refused: {bad[:5]}")
    if a.shard is not None:
        prompts = [p for p in prompts if scale.shard_of(p["prompt_id"], a.shards) == a.shard]
        prompt_bytes = b"".join((json.dumps(p, ensure_ascii=False) + "\n").encode() for p in prompts)
    if a.workers > 32 and not a.executor_workers:
        raise SystemExit("--executor-workers is required above 32 workers")
    tc = G.TunnelGatewayClient(key)
    metrics = scale.Metrics()
    client = scale.ScaleClient(tc._post, workers=a.workers, initial_per_model=a.initial_per_model, max_per_model=a.max_per_model,
                               timeout_s=a.timeout, metrics=metrics)
    tc._timeout = a.timeout
    spec = scale.Spec(G.gen_text, G.P_MAX, backfill_legacy=a.backfill_legacy_fingerprints)
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    ledger_files = sorted(Path(a.dir).glob("calls*.jsonl"))
    run_evidence = {"prompts_sha256": __import__("hashlib").sha256(prompt_bytes).hexdigest(),
                    "ledger_sha256": __import__("hashlib").sha256(b"".join(p.read_bytes() for p in ledger_files)).hexdigest() if ledger_files else None,
                    "owner_decision_canonical_sha256": __import__("data.v3.admission", fromlist=["canonical_decision_sha256"]).canonical_decision_sha256(policy),
                    "owner_decision_file_sha256": __import__("hashlib").sha256(policy_path.read_bytes()).hexdigest(),
                    "gateway_evidence": gateway_evidence}
    (Path(a.dir) / "generation_admission_evidence.json").write_text(json.dumps(run_evidence, indent=2, sort_keys=True) + "\n")
    shard = "all" if a.shard is None else f"{a.shard}/{a.shards}"
    async def run_with_executor():
        if a.executor_workers:
            from concurrent.futures import ThreadPoolExecutor
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=a.executor_workers) as executor:
                loop.set_default_executor(executor)
                return await scale.run_shard(prompts, Path(a.dir), client, spec, shard=shard)
        return await scale.run_shard(prompts, Path(a.dir), client, spec, shard=shard)
    res = asyncio.run(run_with_executor())
    ledger_files = sorted(Path(a.dir).glob("calls*.jsonl"))
    run_evidence["ledger_sha256"] = __import__("hashlib").sha256(b"".join(p.read_bytes() for p in ledger_files)).hexdigest()
    (Path(a.dir) / "generation_admission_evidence.json").write_text(json.dumps(run_evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("shard", "prompts_total", "prompts_done", "prompts_failed", "gold_verified_items", "requests_total",
                                           "requests_per_s_overall", "gold_verified_per_min_overall", "elapsed_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
