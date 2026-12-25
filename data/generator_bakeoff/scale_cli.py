"""CLI for the sharded V3 generation runner.

    python -m data.generator_bakeoff.scale_cli plan  --out DIR --per-task choice=400,noul=160,score=160 --shards 8 --prefix x
    python -m data.generator_bakeoff.scale_cli run   --prompts FILE --dir DIR --workers 64 [--shard I --shards N]
    python -m data.generator_bakeoff.scale_cli merge --dirs D0 D1 ... --out DIR --admission-manifest FILE --gateway-evidence FILE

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


def build_scale_prompts(per_task: dict[str, int], seed: int, prefix: str, G: Any, *, domains_to_use: dict[str, float] | None = None, generators: tuple[str, ...] | None = None, solvers: tuple[str, ...] | None = None, generation_effort: str | None = None, exclude_prompts: list[Path] | None = None, pool_size: int = 2500, zone_year: int = S.YEAR, families: dict[str, tuple[str, ...]] | None = None) -> list[dict[str, Any]]:
    """Like ``gen_stage.build_stage_prompts`` for a larger set, with ids that cannot collide.

    Domain mix is weighted toward the domains with many distinct records; sources are
    drawn without replacement while the pool lasts, so repeated sources are the exception.
    """
    domain_weights = domains_to_use or DOMAIN_WEIGHTS
    if families is not None and domain_weights != {"unicode": 1.0}:
        raise ValueError("family plans require domains_to_use unicode=1.0 because every current family uses Unicode fields")
    rng = random.Random(seed)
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
            if families is not None and task in families:
                from . import families as deterministic_families

                names = deterministic_families.for_task(task, families[task])
                if not names:
                    raise ValueError(f"no deterministic family configured for task {task}")
                deterministic_families.attach(p, names[i % len(names)])
            prompts.append(p)
    wraps = {d: len(used_records[d]) - cursor[d] for d in pools}
    if any(wraps.values()):
        raise ValueError(f"source pool reuse is forbidden: {wraps}")
    build_scale_prompts.last_pool_sizes = {d: len(p) for d, p in pools.items()}  # type: ignore[attr-defined]
    build_scale_prompts.last_excluded = {d: len(v) for d, v in excluded.items()}  # type: ignore[attr-defined]
    solver_models = [m for m in (solvers or generators or G.ACTIVE) if m != "muse-spark-open"]
    rng.shuffle(prompts)
    for j, p in enumerate(sorted(prompts, key=lambda p: p["prompt_id"])):
        others = [m for m in solver_models if m != p["generator"]]
        if p.get("family") and not others:
            raise ValueError(f"family prompt {p['prompt_id']} requires an independent solver distinct from {p['generator']}")
        p["solver"] = others[j % len(others)] if others else solver_models[j % len(solver_models)]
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
    pl.add_argument("--family", action="append", default=[], metavar="TASK=NAME[,NAME...]", help="Attach deterministic families; repeatable per base task")
    pl.add_argument("--domains", help="Comma-separated domain weights, for example unicode=1.0; required for family plans")
    pl.add_argument("--zone-year", type=int, default=S.YEAR)
    pl.add_argument("--gateway-evidence", help="Existing gateway listing binding ALCF model hosting")
    pl.add_argument("--reserve-ledger", help="Shared reservation ledger; defaults to KRINO_RESERVATION_LEDGER")
    pl.add_argument("--reservation-owner", default=os.environ.get("KRINO_PRODUCER_OWNER", "scale-cli-planner"))
    pl.add_argument("--reservation-phase", default="generation")
    rn = sub.add_parser("run")
    rn.add_argument("--prompts", required=True)
    rn.add_argument("--dir", required=True)
    rn.add_argument("--workers", type=int, default=32)
    rn.add_argument("--initial-per-model", type=int, default=8)
    rn.add_argument("--max-per-model", type=int, default=32)
    rn.add_argument("--timeout", type=float, default=150.0)
    rn.add_argument("--shared-rate-file", help="cross-process token-bucket state; defaults to KRINO_SHARED_RATE_FILE")
    rn.add_argument("--no-shared-limiter", action="store_true", help="offline fake transport only; refuses real gateway use")
    rn.add_argument("--shared-rate-per-s", type=float, default=18.0, help="aggregate requests/s enforced by the shared bucket")
    rn.add_argument("--shared-rate-burst", type=float, default=None, help="bucket burst size; defaults to the rate")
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
        if not a.admission_manifest or not a.gateway_evidence:
            raise SystemExit("merge requires --admission-manifest and --gateway-evidence")
        stats = scale.merge_ledgers(
            [Path(path) for path in a.dirs],
            Path(a.out),
            policy_path=Path(a.admission_manifest),
            gateway_path=Path(a.gateway_evidence),
        )
        print(json.dumps(stats))
        return 0

    from data.v3 import gen_stage as G

    if a.cmd == "plan":
        out = Path(a.out)
        from data.v3.admission import (
            ALCF_DOMAIN_WEIGHTS,
            ALCF_GENERATORS,
            CLEARED_SOURCES,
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
        if a.domains:
            try:
                domain_weights = {item.split("=", 1)[0]: float(item.split("=", 1)[1]) for item in a.domains.split(",")}
            except (IndexError, ValueError) as exc:
                raise SystemExit("--domains must be comma-separated DOMAIN=WEIGHT entries") from exc
            if not domain_weights or any(weight <= 0 for weight in domain_weights.values()):
                raise SystemExit("--domains requires positive weights")
            unknown = set(domain_weights) - {"pkg", "unicode", "zone"}
            if unknown:
                raise SystemExit(f"unknown domains: {sorted(unknown)}")
            if a.alcf_only:
                uncleared = set(domain_weights) - set(CLEARED_SOURCES)
                if uncleared:
                    raise SystemExit(f"--alcf-only cannot select unresolved domains: {sorted(uncleared)}")
        family_map: dict[str, tuple[str, ...]] = {}
        for assignment in a.family:
            task, separator, names = assignment.partition("=")
            if not separator or task not in {"noul", "choice", "score"} or not names:
                raise SystemExit("--family must be TASK=NAME[,NAME...] with task noul, choice, or score")
            if task in family_map:
                raise SystemExit(f"duplicate --family task: {task}")
            family_map[task] = tuple(names.split(","))
        if family_map and domain_weights != {"unicode": 1.0}:
            raise SystemExit("family plans require --domains unicode=1.0 because every current family uses Unicode fields")
        prompts = build_scale_prompts(_parse_per_task(a.per_task), a.seed, a.prefix, G, domains_to_use=domain_weights, generators=allowed, solvers=solver_allowed, generation_effort=a.generation_effort, exclude_prompts=[Path(x) for x in a.exclude_prompts], pool_size=a.pool_size, zone_year=a.zone_year, families=family_map or None)
        shards = scale.split_shards(prompts, a.shards)
        out.mkdir(parents=True, exist_ok=True)
        for i, sh in enumerate(shards):
            d = out / f"shard-{i:03d}-of-{a.shards:03d}"
            d.mkdir(exist_ok=True)
            (d / "prompts.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in sh))
        man = {"n_prompts": len(prompts), "shards": a.shards, "per_shard": [len(s) for s in shards], "seed": a.seed, "prefix": a.prefix,
               "by_task_generator": {f"{t}/{g}": n for (t, g), n in sorted(Counter((p["task"], p["generator"]) for p in prompts).items())},
               "by_domain": dict(Counter(p["domain"] for p in prompts)), "pool_records_reused": build_scale_prompts.last_wraps,  # type: ignore[attr-defined]
               "alcf_only": a.alcf_only, "generators": sorted({p["generator"] for p in prompts}), "solvers": sorted({p["solver"] for p in prompts}),
               "generation_effort": a.generation_effort, "families": {task: list(names) for task, names in family_map.items()}, "domains_to_use": domain_weights, "fresh_pool_sizes": build_scale_prompts.last_pool_sizes,  # type: ignore[attr-defined]
               "excluded_prior_records": build_scale_prompts.last_excluded,  # type: ignore[attr-defined]
               "zone_year": a.zone_year, "gateway_evidence": validate_gateway_evidence(Path(a.gateway_evidence)) if a.gateway_evidence else None,
               "prompt_ids_sha256": hashlib.sha256("\n".join(p["prompt_id"] for p in prompts).encode()).hexdigest()}
        ledger_path = a.reserve_ledger or os.environ.get("KRINO_RESERVATION_LEDGER")
        if ledger_path:
            from data.v3.shared_ledger import ReservationLedger
            prompt_ids = [p["prompt_id"] for p in prompts]
            exclusions = [{"path": str(x), "sha256": hashlib.sha256(x.read_bytes()).hexdigest()}
                          for x in (Path(p) for p in a.exclude_prompts)]
            exclusions_sha256 = hashlib.sha256(json.dumps(exclusions, sort_keys=True).encode()).hexdigest()
            reservation = ReservationLedger(ledger_path).reserve(
                round=a.prefix, prefix=a.prefix, prompt_ids_sha256=man["prompt_ids_sha256"],
                models=sorted({p["generator"] for p in prompts} | {p["solver"] for p in prompts}),
                owner=a.reservation_owner, prompts=len(prompts), shards=a.shards,
                exclusions_sha256=exclusions_sha256, phase=a.reservation_phase)
            man["reservation"] = reservation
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
    if a.backfill_legacy_fingerprints and gateway_evidence is None:
        raise SystemExit("--gateway-evidence is required for legacy backfill")
    if a.require_alcf_plan and gateway_evidence is None:
        raise SystemExit("--gateway-evidence is required with --require-alcf-plan")
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set (pass it through the environment; it is never written to disk)")
    source_bytes = Path(a.prompts).read_bytes()
    prompt_bytes = scale.normalize_jsonl_bytes(source_bytes, source=a.prompts)
    source_lines = source_bytes.splitlines()
    prompts = [json.loads(line) for line in prompt_bytes.decode().splitlines()]
    if len(source_lines) != len(prompts):
        raise SystemExit("blank JSONL lines are not supported for exact shard evidence")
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
        selected = [(line, prompt) for line, prompt in zip(source_lines, prompts)
                    if scale.shard_of(prompt["prompt_id"], a.shards) == a.shard]
        prompts = [prompt for _, prompt in selected]
        prompt_bytes = b"".join(line + b"\n" for line, _ in selected)
    if not prompts:
        raise SystemExit("no prompts selected; refusing to start an empty generation run")
    if a.workers > 32 and not a.executor_workers:
        raise SystemExit("--executor-workers is required above 32 workers")
    rate_file = a.shared_rate_file or os.environ.get("KRINO_SHARED_RATE_FILE")
    if a.no_shared_limiter and rate_file:
        raise SystemExit("--no-shared-limiter cannot be combined with a shared rate file")
    offline_fake = os.environ.get("KRINO_OFFLINE_FAKE_TRANSPORT") == "1"
    if not a.no_shared_limiter and not rate_file and not offline_fake:
        raise SystemExit("shared limiter is required for generation; set KRINO_SHARED_RATE_FILE or --shared-rate-file")
    tc = G.TunnelGatewayClient(key, shared_rate_file=rate_file if not offline_fake else None,
                               shared_rate_per_s=a.shared_rate_per_s, shared_rate_burst=a.shared_rate_burst,
                               no_shared_limiter=a.no_shared_limiter or offline_fake)
    metrics = scale.Metrics()
    # The transport owns the single shared gate; ScaleClient must not charge it again.
    gate = None
    client = scale.ScaleClient(tc._post, workers=a.workers, initial_per_model=a.initial_per_model, max_per_model=a.max_per_model,
                               timeout_s=a.timeout, metrics=metrics, gate=gate, transport_limiter_owned=True)
    tc._timeout = a.timeout
    spec = scale.Spec(G.gen_text, G.P_MAX, backfill_legacy=a.backfill_legacy_fingerprints)
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    prompt_path = Path(a.dir) / "prompts.jsonl"
    if prompt_path.exists() and hashlib.sha256(prompt_path.read_bytes()).hexdigest() != hashlib.sha256(prompt_bytes).hexdigest():
        raise SystemExit("run directory already contains different prompt bytes")
    prompt_path.write_bytes(prompt_bytes)
    ledger_files = sorted(Path(a.dir).glob("calls*.jsonl"))
    run_evidence = {"prompts_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                    "ledger_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in ledger_files)).hexdigest() if ledger_files else None,
                    "owner_decision_canonical_sha256": __import__("data.v3.admission", fromlist=["canonical_decision_sha256"]).canonical_decision_sha256(policy),
                    "owner_decision_file_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                    "gateway_evidence": gateway_evidence}
    evidence_path = Path(a.dir) / "generation_admission_evidence.json"
    if a.backfill_legacy_fingerprints and ledger_files:
        assert gateway_evidence is not None
        if not evidence_path.is_file():
            raise SystemExit("legacy backfill requires existing generation evidence")
        previous_evidence = json.loads(evidence_path.read_text())
        previous_report = previous_evidence.pop("legacy_backfill", None)
        previous_provenance = previous_evidence.pop("ledger_backfill", None)
        previous_ledger_hash = previous_evidence.pop("ledger_sha256", None)
        current_ledger_hash = run_evidence["ledger_sha256"]
        current_binding = {k: v for k, v in run_evidence.items() if k != "ledger_sha256"}
        if previous_evidence != current_binding:
            raise SystemExit("existing generation evidence differs from the current run binding")
        if previous_report is not None or previous_provenance is not None:
            if not isinstance(previous_report, dict) or not isinstance(previous_provenance, dict):
                raise SystemExit("existing legacy backfill evidence is incomplete")
            if previous_ledger_hash != current_ledger_hash or previous_report.get("ledger_sha256") != current_ledger_hash or previous_provenance.get("after_sha256") != current_ledger_hash:
                raise SystemExit("existing legacy backfill evidence does not match the current ledger")
            if previous_report.get("backfilled") != previous_provenance.get("records_backfilled") or previous_report.get("already_verified") != previous_provenance.get("records_already_verified"):
                raise SystemExit("existing legacy backfill counts are inconsistent")
        backfill = scale.backfill_ledger_fingerprints(
            prompts, ledger_files, spec, evidence_path, prompt_bytes,
            owner_decision_canonical_sha256=run_evidence["owner_decision_canonical_sha256"],
            owner_decision_file_sha256=run_evidence["owner_decision_file_sha256"],
            gateway_evidence=gateway_evidence,
        )
        if backfill["backfilled"] == 0:
            # A no-op resume preserves settled evidence. With no prior report,
            # the pre-run evidence already has the current ledger hash.
            run_evidence = json.loads(evidence_path.read_text())
        else:
            run_evidence = json.loads(evidence_path.read_text())
            run_evidence["legacy_backfill"] = backfill
            evidence_path.write_text(json.dumps(run_evidence, indent=2, sort_keys=True) + "\n")
    else:
        evidence_path.write_text(json.dumps(run_evidence, indent=2, sort_keys=True) + "\n")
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
    final_ledger_hash = hashlib.sha256(b"".join(p.read_bytes() for p in ledger_files)).hexdigest()
    run_evidence = json.loads(evidence_path.read_text())
    if run_evidence["ledger_sha256"] != final_ledger_hash:
        run_evidence["ledger_sha256"] = final_ledger_hash
        evidence_path.write_text(json.dumps(run_evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("shard", "prompts_total", "prompts_done", "prompts_failed", "gold_verified_items", "requests_total",
                                           "requests_per_s_overall", "gold_verified_per_min_overall", "elapsed_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
