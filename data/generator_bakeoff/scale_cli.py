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

DOMAIN_WEIGHTS = {"pkg": 0.55, "unicode": 0.40, "zone": 0.05}  # zone has only ~330 distinct records


def build_scale_prompts(per_task: dict[str, int], seed: int, prefix: str, G: Any) -> list[dict[str, Any]]:
    """Like ``gen_stage.build_stage_prompts`` for a larger set, with ids that cannot collide.

    Domain mix is weighted toward the domains with many distinct records; sources are
    drawn without replacement while the pool lasts, so repeated sources are the exception.
    """
    rng = random.Random(seed)
    pools = {"pkg": S.load_pkg_pool(rng, 6000), "zone": S.load_zone_pool(rng, 500), "unicode": S.load_unicode_pool(rng, 2500)}
    cursor = {d: 0 for d in pools}
    weights = G.routing_weights()
    domains = list(DOMAIN_WEIGHTS)
    prompts: list[dict[str, Any]] = []
    for task, n in per_task.items():
        gens = G._assign(n, weights[task], rng)
        cum, acc = [], 0.0
        for d in domains:
            acc += DOMAIN_WEIGHTS[d]
            cum.append(acc)
        for i in range(n):
            u = (i + 0.5) / n
            domain = next(d for d, c in zip(domains, cum) if u * cum[-1] <= c + 1e-9)
            size = "long" if (i // 3) % 2 else "short"
            diff = "hard" if (i // 6) % 2 else "easy"
            k = P.N_RECORDS[size]
            pool = pools[domain]
            start = cursor[domain] % max(1, len(pool) - k)
            cursor[domain] += k
            p = {"prompt_id": f"{task}:{domain}-{size}-{diff}-{prefix}{i:05d}", "task": task, "source_id": f"{domain}-{prefix}{i:05d}",
                 "domain": domain, "size": size, "difficulty": diff, "instr_len": "short" if i % 2 == 0 else "long",
                 "state": S.render_state(domain, pool[start:start + k], size, rng), "records": pool[start:start + k],
                 "fields": P._field_names(domain), "generator": gens[i]}
            if task == "noul":
                p["want_label"] = bool(i % 2)
            prompts.append(p)
    # a domain whose pool wrapped reuses records: report it, do not hide it
    wraps = {d: max(0, cursor[d] - len(pools[d])) for d in pools}
    solvers = [m for m in G.ACTIVE if m != "muse-spark-open"]
    rng.shuffle(prompts)
    for j, p in enumerate(sorted(prompts, key=lambda p: p["prompt_id"])):
        others = [m for m in solvers if m != p["generator"]]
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
    rn = sub.add_parser("run")
    rn.add_argument("--prompts", required=True)
    rn.add_argument("--dir", required=True)
    rn.add_argument("--workers", type=int, default=32)
    rn.add_argument("--initial-per-model", type=int, default=8)
    rn.add_argument("--max-per-model", type=int, default=64)
    rn.add_argument("--timeout", type=float, default=150.0)
    rn.add_argument("--shard", type=int)
    rn.add_argument("--shards", type=int, default=1)
    mg = sub.add_parser("merge")
    mg.add_argument("--dirs", nargs="+", required=True)
    mg.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "merge":
        print(json.dumps(scale.merge_ledgers([Path(d) for d in a.dirs], Path(a.out))))
        return 0

    from data.v3 import gen_stage as G

    if a.cmd == "plan":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        prompts = build_scale_prompts(_parse_per_task(a.per_task), a.seed, a.prefix, G)
        shards = scale.split_shards(prompts, a.shards)
        for i, sh in enumerate(shards):
            d = out / f"shard-{i:03d}-of-{a.shards:03d}"
            d.mkdir(exist_ok=True)
            (d / "prompts.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in sh))
        man = {"n_prompts": len(prompts), "shards": a.shards, "per_shard": [len(s) for s in shards], "seed": a.seed, "prefix": a.prefix,
               "by_task_generator": {f"{t}/{g}": n for (t, g), n in sorted(Counter((p["task"], p["generator"]) for p in prompts).items())},
               "by_domain": dict(Counter(p["domain"] for p in prompts)), "pool_records_reused": build_scale_prompts.last_wraps,  # type: ignore[attr-defined]
               "prompt_ids_sha256": hashlib.sha256("\n".join(p["prompt_id"] for p in prompts).encode()).hexdigest()}
        (out / "plan.json").write_text(json.dumps(man, indent=1) + "\n")
        print(json.dumps(man))
        return 0

    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set (pass it through the environment; it is never written to disk)")
    prompts = [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    if a.shard is not None:
        prompts = [p for p in prompts if scale.shard_of(p["prompt_id"], a.shards) == a.shard]
    tc = G.TunnelGatewayClient(key)
    metrics = scale.Metrics()
    client = scale.ScaleClient(tc._post, workers=a.workers, initial_per_model=a.initial_per_model, max_per_model=a.max_per_model,
                               timeout_s=a.timeout, metrics=metrics)
    tc._timeout = a.timeout
    spec = scale.Spec(G.gen_text, G.P_MAX)
    shard = "all" if a.shard is None else f"{a.shard}/{a.shards}"
    res = asyncio.run(scale.run_shard(prompts, Path(a.dir), client, spec, shard=shard))
    print(json.dumps({k: res[k] for k in ("shard", "prompts_total", "prompts_done", "prompts_failed", "gold_verified_items", "requests_total",
                                           "requests_per_s_overall", "gold_verified_per_min_overall", "elapsed_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
