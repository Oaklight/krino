"""V3 generated-question stage: build prompts, generate with free models, gate, shuffle, emit rows.

Questions come from five free generators (``data.v3.generators.ACTIVE``); gold is always
the value of a program (the check expression) evaluated over source records, never a
model's judgement.  Teacher soft labels are a separate step (``teacher_label``).

Routing rule (fixed before any stage call, from bakeoff note 71 numbers): a model is eligible
for a task if final-verified >= 0.75 and solver agreement >= 0.8; weight is proportional to
confirmed yield, capped at 0.4.  ``muse-spark-open`` is below the verified gate on every task.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import time
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import sources as S
from data.generator_bakeoff import verify as V
from data.generator_bakeoff.client import GatewayClient
from data.v3 import gates as VG
from data.v3 import option_shuffle as OS
from data.v3.gateway import GATEWAY_HOST, TunnelTransport
from data.v3.generators import ACTIVE, require_active_generator

SEED = 20261220
POLICY = "gen-stage/v2-alcf"
# (final_verified, confirmed_yield) from research/71 (n = 24 per model per task).
BAKEOFF = {
    "choice": {"inkling-2-small": (0.88, 0.88), "ergo": (0.75, 0.75), "nemochonk-flash": (0.75, 0.75),
               "nemochonk-nano": (0.67, 0.67), "muse-spark-open": (0.29, 0.29)},
    "noul": {"inkling-2-small": (0.96, 0.96), "ergo": (1.0, 1.0), "nemochonk-flash": (1.0, 0.92),
             "nemochonk-nano": (0.92, 0.83), "muse-spark-open": (0.50, 0.50)},
    "score": {"inkling-2-small": (0.96, 0.96), "ergo": (0.83, 0.83), "nemochonk-flash": (0.75, 0.71),
              "nemochonk-nano": (0.88, 0.79), "muse-spark-open": (0.29, 0.29)},
}
VERIFIED_MIN, CAP = 0.75, 0.40
PROMPTS_PER_TASK = {"choice": 120, "noul": 48, "score": 48}
QUOTAS = {"choice": 45, "noul": 30, "score": 25}
TARGET_QUOTAS = {"choice": 9000, "noul": 6000, "score": 5000}
NEAR_DUP_JACCARD = 0.7


def routing_weights(generators: tuple[str, ...] | None = None) -> dict[str, dict[str, float]]:
    out = {}
    for task, table in BAKEOFF.items():
        active = generators or ACTIVE
        elig = {m: y for m, (v, y) in table.items() if m in active and v >= VERIFIED_MIN}
        if not elig:
            raise ValueError(f"no verified bakeoff routing entry for {task} generators {active}")
        names = sorted(elig)
        if len(names) == 1:
            out[task] = {names[0]: 1.0}
            continue
        if len(names) == 2:
            # The 0.4 cap cannot hold for two models; use an explicit even split.
            out[task] = {names[0]: 0.5, names[1]: 0.5}
            continue
        w = {m: elig[m] / sum(elig.values()) for m in names}
        for _ in range(10):
            over = {m for m, x in w.items() if x > CAP}
            if not over:
                break
            free = {m: x for m, x in w.items() if m not in over}
            spare = sum(w[m] - CAP for m in over)
            tot = sum(free.values())
            if not free or tot <= 0:
                raise ValueError(f"cannot redistribute capped routing weights for {task}: {w}")
            w = {**{m: CAP for m in over}, **{m: x + spare * x / tot for m, x in free.items()}}
        total = sum(w.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"routing weights do not sum to one for {task}: {w}")
        rounded = {m: round(x / total, 4) for m, x in w.items()}
        rounded_total = sum(rounded.values())
        out[task] = {m: x / rounded_total for m, x in rounded.items()}
    return out


def _assign(n: int, weights: dict[str, float], rng: random.Random) -> list[str]:
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"routing weights must sum to one, got {total}")
    raw = {m: n * w for m, w in weights.items()}
    cnt = {m: int(math.floor(x)) for m, x in raw.items()}
    for m in sorted(raw, key=lambda m: (-(raw[m] - cnt[m]), m))[: n - sum(cnt.values())]:
        cnt[m] += 1
    seq = [m for m, c in sorted(cnt.items()) for _ in range(c)]
    rng.shuffle(seq)
    if len(seq) != n:
        raise ValueError(f"assignment returned {len(seq)} models for {n} prompts")
    return seq


def build_stage_prompts(seed: int = SEED, per_task: dict[str, int] | None = None, tag: str = "") -> list[dict[str, Any]]:
    """Needs the local pacman db, zoneinfo and unicodedata, so run it where those exist."""
    rng = random.Random(seed)
    pools = {"pkg": S.load_pkg_pool(rng, 500), "zone": S.load_zone_pool(rng, 500), "unicode": S.load_unicode_pool(rng, 500)}
    cursor = {d: 0 for d in pools}
    weights = routing_weights()
    prompts: list[dict[str, Any]] = []
    for task, n in (per_task or PROMPTS_PER_TASK).items():
        gens = _assign(n, weights[task], rng)
        for i in range(n):
            domain = S.DOMAINS[i % 3]
            size = "long" if (i // 3) % 2 else "short"
            diff = "hard" if (i // 6) % 2 else "easy"
            k = P.N_RECORDS[size]
            pool = pools[domain]
            start = cursor[domain] % max(1, len(pool) - k)
            cursor[domain] += k
            records = pool[start:start + k]
            p = {"prompt_id": f"{task}:{domain}-{size}-{diff}-{tag}{i:03d}", "task": task, "source_id": f"{domain}-{tag}{i:03d}",
                 "domain": domain, "size": size, "difficulty": diff, "instr_len": "short" if i % 2 == 0 else "long",
                 "state": S.render_state(domain, records, size, rng), "records": records, "fields": P._field_names(domain),
                 "generator": gens[i]}
            if task == "noul":
                p["want_label"] = bool(i % 2)
            prompts.append(p)
    solvers = [m for m in ACTIVE if m != "muse-spark-open"]
    for j, p in enumerate(prompts):
        others = [m for m in solvers if m != p["generator"]]
        p["solver"] = others[j % len(others)]
    return prompts


def gen_text(p: dict[str, Any]) -> str:
    text = P.build_generation_prompt(p)
    if p["task"] == "noul" and not p.get("family"):
        text += f"\nThe correct answer to your question must be {'true' if p['want_label'] else 'false'}."
    return text


# ------------------------------------------------------------------------- transport / generation


class TunnelGatewayClient(GatewayClient):
    """Bakeoff client whose HTTP goes through the loopback tunnel, never through system DNS."""

    def __init__(self, api_key: str, **kw: Any) -> None:
        super().__init__(f"https://{GATEWAY_HOST}/v1/chat/completions", api_key, **kw)
        self._tt = TunnelTransport()

    def _post(self, body: bytes) -> dict[str, Any]:
        r = self._tt.post(self._url, {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}, body, self._timeout)
        if r.status != 200:
            raise urllib.error.HTTPError(self._url, r.status, "gateway", {}, None)  # type: ignore[arg-type]
        return json.loads(r.body)


class AdaptiveGate:
    """In-flight limit that doubles from ``start`` to ``cap`` while the recent window is healthy
    (error rate < 2%, p95 latency within 2x of the first window) and halves on backpressure."""

    def __init__(self, start: int, cap: int, window: int = 60) -> None:
        self.limit, self.start, self.cap, self.window = start, start, cap, window
        self.inflight = 0
        self.cond = asyncio.Condition()
        self.recent: list[tuple[bool, float, str | None]] = []
        self.base_p95: float | None = None
        self.history: list[tuple[float, int]] = [(time.time(), start)]

    async def acquire(self) -> None:
        async with self.cond:
            await self.cond.wait_for(lambda: self.inflight < self.limit)
            self.inflight += 1

    async def release(self, ok: bool, latency: float, err: str | None) -> None:
        async with self.cond:
            self.inflight -= 1
            self.recent.append((ok, latency, err))
            if len(self.recent) >= self.window:
                w, self.recent = self.recent, []
                errs = [e for o, _, e in w if not o]
                lat = sorted(l for o, l, _ in w if o) or [0.0]
                p95 = lat[max(0, int(0.95 * len(lat)) - 1)]
                if self.base_p95 is None:
                    self.base_p95 = max(p95, 1.0)
                back = [e for e in errs if e and (e.startswith("http_5") or e in ("http_429", "http_402", "network"))]
                new = self.limit
                if len(back) / len(w) >= 0.03:
                    new = max(self.start, self.limit // 2)
                elif len(errs) / len(w) < 0.02 and p95 <= 2 * self.base_p95 and self.limit < self.cap:
                    new = min(self.cap, self.limit * 2)
                if new != self.limit:
                    self.limit = new
                    self.history.append((time.time(), new))
            self.cond.notify_all()


def shard_of(prompt_id: str, n: int) -> int:
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % n


def validate_request_fingerprints(prompts: list[dict[str, Any]], records: dict[str, dict]) -> dict[str, Any]:
    """Recompute every successful generation, repair, and solve request fingerprint."""
    from data.generator_bakeoff import prompts as P
    from data.generator_bakeoff.run import final_generation, request_fingerprint
    by_id = {p["prompt_id"]: p for p in prompts}
    checked = Counter()
    for key, record in records.items():
        if not record.get("ok"):
            continue
        phase = record.get("phase")
        prompt = by_id.get(record.get("prompt_id"))
        if prompt is None:
            raise ValueError(f"ledger prompt missing from plan: {key}")
        task = prompt["task"]
        model = prompt["generator"]
        effort = prompt.get("generation_effort")
        extra = {"reasoning_effort": effort} if effort else None
        gen_key = f"gen|{prompt['prompt_id']}|{model}"
        gen = records.get(gen_key)
        if not gen or not gen.get("ok"):
            raise ValueError(f"successful {phase} record lacks successful parent generation: {key}")
        if phase == "gen":
            text, max_tokens, temperature, request_extra = gen_text(prompt), P_MAX, 0.7, extra
        elif phase == "repair":
            reason = needs_repair_for_fingerprint(task, prompt, gen)
            text = P.build_repair_prompt(gen_text(prompt), gen.get("content", ""), reason)
            max_tokens, temperature, request_extra = P_MAX, 0.7, extra
        elif phase == "solve":
            repair = records.get(f"repair|{prompt['prompt_id']}|{model}")
            _, verdict, _, _ = final_generation(task, prompt, gen, repair)
            text = P.build_solve_prompt(task, prompt["state"], verdict)
            max_tokens, temperature, request_extra = 1500, 0.0, {"generator": model}
        else:
            raise ValueError(f"unknown ledger phase: {phase}")
        expected = request_fingerprint(text, max_tokens, temperature, request_extra, model=record.get("model"), phase=phase)
        if record.get("request_sha256") != expected:
            raise ValueError(f"ledger request fingerprint mismatch: {key}")
        checked[phase] += 1
    return {"checked": True, "records_verified_by_phase": dict(checked)}


def needs_repair_for_fingerprint(task: str, prompt: dict[str, Any], gen: dict[str, Any]) -> str:
    """Recompute the repair reason from the original generation alone."""
    from data.generator_bakeoff import verify as V
    from data.generator_bakeoff.run import needs_repair
    obj, _ = V.parse_json_object(gen.get("content", ""))
    reason = needs_repair(task, V.verify(task, prompt, obj))
    if not reason:
        raise ValueError(f"repair record exists but original generation needs no repair: {gen['key']}")
    return reason


def load_calls(files: list[Path]) -> tuple[dict[str, dict], dict[str, int]]:
    """Merge call ledgers for replay.  A truncated last line (killed writer) is skipped and counted."""
    recs: dict[str, dict] = {}
    stats = {"lines": 0, "skipped_unparsable": 0}
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped_unparsable"] += 1
                continue
            stats["lines"] += 1
            if r["key"] in recs and r.get("request_sha256") != recs[r["key"]].get("request_sha256"):
                raise ValueError(f"conflicting request fingerprints for ledger key: {r['key']}")
            if r["key"] not in recs or (r.get("ok") and not recs[r["key"]].get("ok")):
                recs[r["key"]] = r
    return recs, stats


async def generate(prompts, out_dir: Path, api_key: str, *, shard: tuple[int, int] = (0, 1), start: int = 8, cap: int = 32,
                   log=print) -> dict[str, Any]:
    from data.generator_bakeoff.run import (
        Budget,
        CallStore,
        _call,
        final_generation,
        needs_repair,
    )
    k, n = shard
    mine = [p for p in prompts if shard_of(p["prompt_id"], n) == k]
    own = out_dir / ("calls.jsonl" if n == 1 else f"calls.shard{k}of{n}.jsonl")
    store = CallStore(own) if own.exists() else CallStore(own)
    merged, lstats = load_calls(sorted(out_dir.glob("calls*.jsonl")))
    for key, rec in merged.items():
        if key not in store.records or (rec.get("ok") and not store.records[key].get("ok")):
            store.records[key] = rec
    gate = AdaptiveGate(start, cap)
    client = TunnelGatewayClient(api_key, global_concurrency=cap, per_model_concurrency=cap, min_spacing_s=0.0,
                                 breaker_threshold=25, timeout_s=180.0)
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "ok": 0, "err": Counter(), "lat": []})
    inner_chat = client.chat
    t0 = time.time()

    async def chat(model, prompt, **kw):
        await gate.acquire()
        t = time.time()
        res = None
        try:
            res = await inner_chat(model, prompt, **kw)
            return res
        finally:
            st = stats[model]
            st["n"] += 1
            ok = bool(res and res.ok)
            if ok:
                st["ok"] += 1
                st["lat"].append(res.latency_s)
            else:
                st["err"][(res.error if res else "exception")] += 1
            await gate.release(ok, time.time() - t, None if ok else (res.error if res else "exception"))

    client.chat = chat  # type: ignore[method-assign]
    budget = Budget(1_500_000)
    q: asyncio.Queue = asyncio.Queue()
    for p in mine:
        q.put_nowait(p)
    done = 0

    async def worker():
        nonlocal done
        while True:
            try:
                p = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            m = require_active_generator(p["generator"])
            text = gen_text(p)
            gen = await _call(client, store, budget, key=f"gen|{p['prompt_id']}|{m}", phase="gen", task=p["task"], prompt_id=p["prompt_id"],
                              model=m, text=text, max_tokens=P_MAX, temperature=0.7, extra={"reasoning_effort": p.get("generation_effort")} if p.get("generation_effort") else None)
            if gen.get("ok"):
                obj, _ = V.parse_json_object(gen["content"])
                reason = needs_repair(p["task"], V.verify(p["task"], p, obj))
                if reason:
                    await _call(client, store, budget, key=f"repair|{p['prompt_id']}|{m}", phase="repair", task=p["task"],
                                prompt_id=p["prompt_id"], model=m, text=P.build_repair_prompt(text, gen["content"], reason),
                                max_tokens=P_MAX, temperature=0.7, extra={"reasoning_effort": p.get("generation_effort")} if p.get("generation_effort") else None)
                gen = store.records[f"gen|{p['prompt_id']}|{m}"]
                obj, verdict, _, _ = final_generation(p["task"], p, gen, store.records.get(f"repair|{p['prompt_id']}|{m}"))
                if verdict["schema_ok"] and verdict.get("check_ok") and verdict.get("gold") is not None:
                    await _solve(client, store, budget, p, verdict)
            done += 1
            if done % 20 == 0:
                log(f"shard {k}/{n} prompts {done}/{len(mine)} limit={gate.limit} inflight={gate.inflight} "
                    f"calls={sum(s['n'] for s in stats.values())} t={time.time() - t0:.0f}s")

    await asyncio.gather(*(worker() for _ in range(cap)))
    el = time.time() - t0
    total = sum(s["n"] for s in stats.values())
    metrics = {"shard": [k, n], "prompts": len(mine), "elapsed_s": round(el, 1), "requests": total,
               "req_per_s": round(total / el, 3) if el else None, "limit_history": [[round(t - t0, 1), v] for t, v in gate.history],
               "final_limit": gate.limit, "blocked": sorted(client.blocked), "replay": lstats, "completion_tokens": budget.used,
               "by_model": {m: {"requests": s["n"], "ok": s["ok"], "errors": dict(s["err"]),
                                "latency_p50_s": round(statistics.median(s["lat"]), 2) if s["lat"] else None,
                                "latency_p95_s": round(sorted(s["lat"])[max(0, int(0.95 * len(s["lat"])) - 1)], 2) if s["lat"] else None}
                            for m, s in sorted(stats.items())}}
    (out_dir / f"metrics.shard{k}of{n}.json").write_text(json.dumps(metrics, indent=1) + "\n")
    return metrics


P_MAX = 3000


async def _solve(client, store, budget, p, verdict):
    from data.generator_bakeoff.run import _call
    await _call(client, store, budget, key=f"solve|{p['prompt_id']}|{p['generator']}|{p['solver']}", phase="solve", task=p["task"],
                prompt_id=p["prompt_id"], model=p["solver"], text=P.build_solve_prompt(p["task"], p["state"], verdict),
                max_tokens=1500, temperature=0.0, extra={"generator": p["generator"]})


# ------------------------------------------------------------------------------------- gates


def _trigrams(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(max(0, len(w) - 2))}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def solver_agrees(task: str, verdict: dict[str, Any], rec: dict[str, Any] | None) -> bool | None:
    if not rec or not rec.get("ok"):
        return None
    obj, _ = V.parse_json_object(rec.get("content", ""))
    if not obj or "answer" not in obj:
        return None
    return V.score_solver_answer(task, verdict, obj["answer"])


def score_levels(rng: random.Random) -> int:
    return rng.choice([4, 5, 6])


def level_criteria(n: int) -> list[str]:
    edges = [round(i / n * 100) for i in range(n + 1)]
    out = [f"{edges[i]}% to under {edges[i + 1]}%" for i in range(n - 1)]
    return out + [f"{edges[n - 1]}% or more"]


def gate_items(prompts, store_records) -> tuple[list[dict], list[dict]]:
    from data.generator_bakeoff.run import final_generation
    accepted, rejected = [], []
    seen_q: dict[str, list[set[str]]] = defaultdict(list)
    seen_family_instances: set[tuple[str, str, str, str]] = set()
    for p in sorted(prompts, key=lambda p: hashlib.sha256(f"{SEED}|{p['prompt_id']}".encode()).hexdigest()):
        task, m = p["task"], p["generator"]
        base = {"prompt_id": p["prompt_id"], "task": task, "generator": m}
        gen = store_records.get(f"gen|{p['prompt_id']}|{m}")
        if not gen or not gen.get("ok"):
            rejected.append({**base, "reason": "generation_failed", "error": (gen or {}).get("error")})
            continue
        obj, verdict, repaired, _ = final_generation(task, p, gen, store_records.get(f"repair|{p['prompt_id']}|{m}"))
        why = None
        if not verdict["schema_ok"]:
            why = f"schema:{verdict['schema_error']}"
        elif not verdict.get("check_ok"):
            why = "check_failed"
        elif not verdict.get("gold_verified"):
            why = "gold_not_verified"
        elif verdict.get("hedged"):
            why = "hedged_question"
        elif verdict.get("field_leak"):
            why = "field_name_leak"
        elif task in ("choice", "score") and verdict.get("gold_in_question"):
            why = "gold_in_question"
        elif task == "choice" and (not verdict["distractors_distinct"] or not verdict["options_same_type"]):
            why = "options_not_distinct_or_mixed_type"
        elif task == "choice" and verdict["gold_is_longest"] and len({len(v) for v in verdict["options"].values()}) > 1 and \
                len(verdict["options"][verdict["answer"]]) > max(len(v) for k, v in verdict["options"].items() if k != verdict["answer"]):
            why = "gold_strictly_longest"
        solved = solver_agrees(task, verdict, store_records.get(f"solve|{p['prompt_id']}|{m}|{p['solver']}"))
        if why is None and solved is not True:
            why = "solver_unparsed" if solved is None else "solver_disagrees"
        if why is None and task == "noul" and verdict["gold"] != p["want_label"]:
            pass  # kept: label is the program's value; want_label only steers the prompt
        if why is None and task == "score":
            v = verdict["gold"]
            n = score_levels(random.Random(f"{SEED}|{p['prompt_id']}"))
            if any(abs(v * n - k) < 0.05 for k in range(1, n)):
                why = "score_near_level_boundary"
        if why is None:
            # Fixed family questions are intentionally identical across source
            # instances. Compare their full item content instead of treating the
            # shared template as a near duplicate. Legacy tasks keep the old gate.
            if p.get("family"):
                from data.generator_bakeoff import families

                instance_key = (
                    task,
                    p["family"],
                    json.dumps(p["records"], sort_keys=True, ensure_ascii=False),
                    json.dumps(families.get_spec(p), sort_keys=True, ensure_ascii=False),
                )
                if instance_key in seen_family_instances:
                    why = "near_duplicate_question"
                else:
                    seen_family_instances.add(instance_key)
            else:
                tg = _trigrams(verdict["question"])
                if any(_jaccard(tg, o) >= NEAR_DUP_JACCARD for o in seen_q[task]):
                    why = "near_duplicate_question"
                else:
                    seen_q[task].append(tg)
        if why:
            rejected.append({**base, "reason": why})
        else:
            accepted.append({"prompt": p, "verdict": verdict, "repaired": repaired})
    return accepted, rejected


# ---------------------------------------------------------------------------------- rows


def to_rows(accepted: list[dict]) -> list[dict[str, Any]]:
    """Convert verified items to rows; final positions are assigned after quota selection."""
    rows = []
    for a in accepted:
        p, v = a["prompt"], a["verdict"]
        task = p["task"]
        if p.get("family"):
            v = dict(v, family=p["family"])
        digest = hashlib.sha256(("%s|%s" % (SEED, p["prompt_id"])).encode()).hexdigest()[:12]
        rid = "v3gen-%s-%s-%s" % (task, p["domain"], digest)
        extra = {"family": p["family"]} if p.get("family") else {}
        if task == "noul":
            q, label = {"type": "noul", "instructions": v["question"]}, bool(v["gold"])
        elif task == "choice":
            q, label = {"type": "choice", "instructions": v["question"], "criteria": dict(v["options"])}, v["answer"]
        else:
            n = score_levels(random.Random(f"{SEED}|{p['prompt_id']}"))
            level = min(int(v["gold"] * n), n - 1)
            q = {"type": "score", "instructions": v["question"] + " Choose the level that contains the answer.",
                 "criteria": level_criteria(n)}
            label = float(level)
        row = {"id": rid, "state": p["state"], "question": q, "label": label, "source": "v3gen", "split": "train",
               "group": p["prompt_id"], "provenance": "program_gold", "generator": p["generator"],
                     "solver": p["solver"], "repaired": a["repaired"], "domain": p["domain"], "difficulty": p["difficulty"],
                     "policy": POLICY, "seed": SEED, "option_count": len(q["criteria"]) if task == "choice" else None,
               "generation_effort": p.get("generation_effort"), **extra}
        if p.get("family") and task in {"choice", "score"}:
            from data.labels import annotate

            annotate(row)
        row["cluster_id"] = VG.cluster_id(row)
        rows.append(row)
    return rows


def balance_choice_positions(rows: list[dict]) -> list[dict]:
    """Shuffle each selected K group and balance gold positions after all truncation."""
    out = []
    by_k = defaultdict(list)
    for row in rows:
        if row["question"]["type"] == "choice":
            by_k[row["option_count"]].append(row)
        else:
            out.append(row)
    for k, items in by_k.items():
        items.sort(key=lambda r: r["id"])
        targets = OS.balanced_targets(len(items), SEED, k)
        for row, target in zip(items, targets):
            original = dict(row["question"]["criteria"])
            gold_text = original[row["label"]]
            gold_key = next(key for key, value in original.items() if value == gold_text)
            sh = OS.shuffle_choice(row["id"], original, gold_key, SEED, target_gold=target)
            updated = dict(row)
            updated["question"] = dict(row["question"], criteria=sh["criteria"])
            updated["label"] = sh["label"]
            updated["option_ids"] = sh["option_ids"]
            updated["shuffle"] = sh["shuffle"]
            OS.check_row(updated)
            out.append(updated)
    return out


def select_quota(rows: list[dict]) -> list[dict]:
    """Select deterministic per-task quotas, preserving Noul label balance."""
    out = []
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["question"]["type"]].append(row)
    for task, items in by_task.items():
        items.sort(key=lambda r: r["id"])
        if task == "noul":
            true = [r for r in items if r["label"] is True]
            false = [r for r in items if r["label"] is False]
            each = min(len(true), len(false), QUOTAS[task] // 2)
            selected = true[:each] + false[:each]
            out.extend(selected)
        else:
            out.extend(items[:QUOTAS[task]])
    return out


def dedup_against_corpora(rows: list[dict], corpora: list[Path], log=print, expected_hashes: dict[str, str] | None = None) -> tuple[list[dict], list[dict], dict[str, Any]]:
    """Reject new rows that exactly or nearly duplicate ANY row of the given corpora (all of V2, not only the
    admitted part, plus any accepted batch).  Returns ``(kept, rejected, info)``; kept rows also dedup among themselves."""
    from data.v3 import gates as G
    idx = G.CandidateIndex()
    n = 0
    corpus_hashes = {}
    for f in corpora:
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        key = f.name
        corpus_hashes[key] = digest
        if expected_hashes is not None:
            if key not in expected_hashes:
                raise ValueError(f"dedup corpus missing from hash manifest: {f}")
            if expected_hashes[key] != digest:
                raise ValueError(f"dedup corpus hash mismatch: {f}")
        for line in f.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                idx.add(G.canon(r) | {"label": r.get("label")})
                n += 1
    kept, rej = [], []
    for r in rows:
        c = G.canon(r)
        hit = idx.check(c)
        if hit:
            rej.append({"id": r["id"], "reason": f"corpus_{hit[0]}", "matches": hit[1]})
        else:
            idx.add(c)
            kept.append(r)
    if expected_hashes is not None and set(expected_hashes) != set(corpus_hashes):
        raise ValueError("dedup hash manifest has missing or extra entries")
    info = {"corpus_files": [f.name for f in corpora], "corpus_rows": n, "checked": len(rows), "rejected": len(rej), "corpus_sha256": corpus_hashes}
    log(json.dumps(info))
    return kept, rej, info


def ngram_leak(rows: list[dict], ref_dir: Path, n: int = 8, expected_hashes: dict[str, str] | None = None, example_limit: int = 20) -> dict[str, Any]:
    ref: set[str] = set()
    files = 0
    seen_hashes = {}
    for f in sorted(ref_dir.rglob("*.jsonl")) if ref_dir.exists() else []:
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        key = str(f.relative_to(ref_dir))
        seen_hashes[key] = digest
        if expected_hashes is not None:
            if key not in expected_hashes:
                raise ValueError(f"protected reference missing from hash manifest: {f}")
            if expected_hashes[key] != digest:
                raise ValueError(f"protected reference hash mismatch: {f}")
        files += 1
        with f.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                if isinstance(record, dict):
                    state = record.get("state", "")
                    question = record.get("question", {})
                    instructions = question.get("instructions", "") if isinstance(question, dict) else ""
                    text = f"{state} {instructions}"
                else:
                    text = line
                w = re.findall(r"[a-z0-9]+", text.lower())
                ref.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))
    hits = 0
    examples = []
    for r in rows:
        w = re.findall(r"[a-z0-9]+", (r["question"]["instructions"] + " " + r["state"]).lower())
        common = sorted({" ".join(w[i:i + n]) for i in range(len(w) - n + 1)} & ref)
        if common:
            hits += 1
            if len(examples) < example_limit:
                examples.append({"id": r.get("id"), "ngrams": common[:3]})
    if expected_hashes is not None and set(expected_hashes) != set(seen_hashes):
        raise ValueError("protected reference hash manifest has missing or extra entries")
    return {"reference_files": files, "reference_ngrams": len(ref), "rows_with_hit": hits, "rows": len(rows), "checked": files > 0, "reference_sha256": seen_hashes, "examples": examples}


def independent_protected_gate(rows: list[dict], ref_dir: Path, expected_hashes: dict[str, str], near_cache: Path | None = None) -> dict[str, Any]:
    """Apply established exact/near state gates and full-item protected hashes.

    This screens textual overlap, not memorization. Candidate cluster IDs are
    required so this gate uses the training cluster assignment; it does not
    silently substitute row IDs. The any-8-word template scan is only a
    non-gating diagnostic because fixed source phrases otherwise reject a domain.
    """
    from model.evaluation.v3_batch import hash_audit as ha
    from model.evaluation.v3_batch import leakage_gate as lg
    protected_items = set()
    candidate_rows = []
    reference_rows = []
    for f in sorted(ref_dir.rglob("*.jsonl")):
        key = str(f.relative_to(ref_dir))
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if key not in expected_hashes or expected_hashes[key] != digest:
            raise ValueError(f"protected reference hash mismatch: {f}")
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            ref = ha.reference_record(record)
            if ref is not None:
                protected_items.add(ha.item_sha256(ref))
            text = record.get("state") or record.get("text")
            if not isinstance(text, str):
                text = json.dumps(text, sort_keys=True, ensure_ascii=False)
            reference_rows.append({"row_id": f"{key}:{len(reference_rows)}", "pool": "external", "batch": "",
                                   "split": "protected_eval", "cluster_id": f"{key}:{len(reference_rows)}",
                                   "source_id": key, "source_family": key, "origin_split": "test",
                                   "label": record.get("label", record.get("expected")), "text": text})
    if set(expected_hashes) != {str(f.relative_to(ref_dir)) for f in ref_dir.rglob("*.jsonl")}:
        raise ValueError("protected reference hash manifest has missing or extra entries")
    for row in rows:
        candidate_rows.append({"row_id": row["id"], "pool": "train" if row.get("split") == "train" else "eval",
                               "batch": "wave3", "split": row.get("split", "train"), "cluster_id": row["cluster_id"],
                               "source_id": "v3gen", "source_family": "synthetic_generated", "origin_split": row.get("split", "train"),
                               "label": row.get("label"), "text": row["state"], "item_sha256": ha.item_sha256(row)})
    parsed = lg.parse_rows(json.dumps(r) for r in candidate_rows + reference_rows)
    candidate_parsed = lg.parse_rows(json.dumps(r) for r in candidate_rows)
    train = [r for r in parsed if r.pool == "train"]
    other = [r for r in parsed if r.pool != "train"]
    exact = lg.check_exact(parsed)
    candidate_exact = lg.check_exact(candidate_parsed)
    cross_pool_exact = int(exact["detail"]["cross_pool_pairs"])
    within_pool_exact = int(exact["detail"]["within_pool_pairs"])
    candidate_within_exact = int(candidate_exact["detail"]["within_pool_pairs"])
    reference_only_exact = within_pool_exact - candidate_within_exact
    near = lg.check_near(
        parsed,
        {"near_jaccard": 0.7, "near_shingle_chars": 5},
        cache_path=near_cache,
        cache_pools=frozenset({"external"}) if near_cache is not None else None,
    )
    item_hits = [r["id"] for r in rows if ha.item_sha256(r) in protected_items]
    violations = cross_pool_exact + candidate_within_exact + int(near["violations"]) + len(item_hits)
    if not train or not other:
        return {"checked": False, "violations": 1, "reason": "train and comparison pools must both be non-empty"}
    return {"checked": bool(rows) and bool(protected_items), "violations": violations,
            "cross_pool_exact_overlap": cross_pool_exact, "candidate_within_pool_exact_duplicates": candidate_within_exact,
            "reference_only_exact_duplicates_diagnostic": reference_only_exact,
            "near_duplicate": near["violations"],
            "protected_item_hits": item_hits, "protected_item_hashes": len(protected_items),
            "train_rows": len(train), "reference_rows": len(other),
            "near_examples": near.get("examples", [])[:10], "exact_examples": exact.get("examples", [])[:10]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "generate", "finalize"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reference-dir")
    ap.add_argument("--dedup-corpus", action="append", default=[], help="jsonl corpus every new row must not duplicate (repeatable)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--topup", help="tag for an extra prompt batch, e.g. t1 (build only)")
    ap.add_argument("--task")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--start", type=int, default=8)
    ap.add_argument("--cap", type=int, default=32)
    ap.add_argument("--quotas", help="choice=N,noul=N,score=N valid-row targets for finalize")
    ap.add_argument("--admission-manifest", help="Require deterministic ALCF admission before writing rows")
    ap.add_argument("--reference-manifest", help="JSON mapping protected reference basenames to required sha256")
    ap.add_argument("--dedup-manifest", help="JSON mapping dedup corpus basenames to required sha256")
    ap.add_argument("--require-distinct-solver", action="store_true", help="Reject rows whose solver equals their generator")
    ap.add_argument("--gateway-evidence", help="Existing gateway listing binding ALCF model hosting")
    ap.add_argument("--generation-evidence", help="Run evidence JSON written by scale_cli run")
    ap.add_argument("--near-index-cache", help="Optional reusable deterministic near-index cache for the protected reference pool")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pf = d / ("prompts.jsonl" if not a.topup else f"prompts.{a.topup}.jsonl")
    if a.cmd == "build":
        ps = build_stage_prompts(SEED + (sum(map(ord, a.topup)) if a.topup else 0), {a.task: a.n} if a.topup else None, a.topup or "")
        pf.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in ps))
        c = Counter((p["task"], p["generator"]) for p in ps)
        print(json.dumps({"n": len(ps), "routing_weights": routing_weights(), "assigned": {f"{t}/{g}": n for (t, g), n in sorted(c.items())},
                          "prompts_sha256": hashlib.sha256(pf.read_bytes()).hexdigest()}))
        return 0
    prompts = [json.loads(l) for f in sorted(d.glob("prompts*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    if a.cmd == "generate":
        import os
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise SystemExit("LLM_API_KEY not set")
        k, n = map(int, a.shard.split("/"))
        print(json.dumps(asyncio.run(generate(prompts, d, key, shard=(k, n), start=a.start, cap=a.cap))))
        return 0
    if a.quotas:
        QUOTAS.update({k: int(v) for k, v in (kv.split("=", 1) for kv in a.quotas.split(","))})
        if set(QUOTAS) != {"choice", "noul", "score"}:
            raise SystemExit("--quotas must set choice, noul and score")
    if not prompts:
        raise SystemExit("no prompts found; refusing to finalize an empty run")
    expected_models = None
    if a.require_distinct_solver:
        bad = [p["prompt_id"] for p in prompts if p.get("solver") == p.get("generator")]
        if bad:
            raise SystemExit(f"solver is not independent: {bad[:5]}")
    if a.admission_manifest:
        from data.v3.admission import ALCF_GENERATORS
        expected_models = ALCF_GENERATORS
        bad = [p["prompt_id"] for p in prompts if p.get("generator") not in expected_models or p.get("solver") not in expected_models]
        if bad:
            raise SystemExit(f"non-ALCF prompt lineage refused: {bad[:5]}")
    if not a.dedup_corpus or not a.reference_dir or not a.admission_manifest:
        raise SystemExit("production finalize requires --dedup-corpus, --reference-dir and --admission-manifest")
    if not a.dedup_manifest:
        raise SystemExit("production finalize requires --dedup-manifest with exact corpus hashes")
    if not a.reference_manifest:
        raise SystemExit("production finalize requires --reference-manifest with exact protected hashes")
    if not a.gateway_evidence:
        raise SystemExit("production finalize requires --gateway-evidence")
    if not a.generation_evidence:
        raise SystemExit("production finalize requires --generation-evidence from the generation run")
    records, lstats = load_calls(sorted(d.glob("calls*.jsonl")))
    fingerprint_info = validate_request_fingerprints(prompts, records)
    if a.generation_evidence:
        generation_evidence = json.loads(Path(a.generation_evidence).read_text())
        ledger_files = sorted(d.glob("calls*.jsonl"))
        ledger_sha256 = hashlib.sha256(b"".join(p.read_bytes() for p in ledger_files)).hexdigest()
        if generation_evidence.get("ledger_sha256") != ledger_sha256:
            raise SystemExit("generation and finalize ledger files differ")
    acc, rej = gate_items(prompts, records)
    rows = to_rows(acc)
    corpus_info = None
    if a.dedup_corpus:
        dedup_hashes = json.loads(Path(a.dedup_manifest).read_text()) if a.dedup_manifest else None
        if dedup_hashes is None:
            raise SystemExit("production finalize requires --dedup-manifest with exact corpus hashes")
        rows, corpus_rej, corpus_info = dedup_against_corpora(rows, [Path(x) for x in a.dedup_corpus], expected_hashes=dedup_hashes)
        rej = rej + corpus_rej
    admission_info = {"checked": False}
    if a.admission_manifest:
        from data.v3.admission import (
            decision_record,
            filter_rows,
            require_pinned_decision,
            sha256,
            validate_gateway_evidence,
        )
        policy_path = Path(a.admission_manifest)
        policy = json.loads(policy_path.read_text())
        expected = decision_record()
        if policy != expected:
            raise SystemExit("admission manifest content does not match the pinned owner decision")
        require_pinned_decision(policy)
        gateway_evidence = validate_gateway_evidence(Path(a.gateway_evidence)) if a.gateway_evidence else None
        if gateway_evidence is None:
            raise SystemExit("production finalize requires --gateway-evidence")
        generation_evidence = json.loads(Path(a.generation_evidence).read_text())
        if generation_evidence.get("gateway_evidence") is None:
            raise SystemExit("generation evidence lacks gateway evidence")
        if generation_evidence["gateway_evidence"].get("sha256") != gateway_evidence["sha256"]:
            raise SystemExit("generation and finalize gateway evidence differ")
        from data.v3.admission import canonical_decision_sha256
        if generation_evidence.get("owner_decision_canonical_sha256") != canonical_decision_sha256(policy):
            raise SystemExit("generation and finalize owner decision differ")
        if generation_evidence.get("owner_decision_file_sha256") != sha256(policy_path):
            raise SystemExit("generation and finalize owner decision files differ")
        prompt_files = sorted(d.glob("prompts*.jsonl"))
        prompt_sha256 = hashlib.sha256(b"".join(p.read_bytes() for p in prompt_files)).hexdigest()
        if generation_evidence.get("prompts_sha256") != prompt_sha256:
            raise SystemExit("generation and finalize prompt files differ")
        rows, admission_rejected = filter_rows(rows, require_distinct_solver=a.require_distinct_solver)
        rej.extend(admission_rejected)
        admission_info = {"checked": True, "manifest_sha256": sha256(policy_path),
                          "canonical_decision_sha256": __import__("data.v3.admission", fromlist=["canonical_decision_sha256"]).canonical_decision_sha256(policy),
                          "gateway_evidence": gateway_evidence, "generation_evidence": generation_evidence,
                          "eligible": len(rows), "rejected": len(admission_rejected)}
    sel = balance_choice_positions(select_quota(rows))
    expected_hashes = json.loads(Path(a.reference_manifest).read_text()) if a.reference_manifest else None
    if a.reference_dir and expected_hashes is None:
        raise SystemExit("production finalize requires --reference-manifest with exact protected hashes")
    leak = ngram_leak(sel, Path(a.reference_dir), expected_hashes=expected_hashes) if a.reference_dir else {"checked": False}
    near_cache = Path(a.near_index_cache) if a.near_index_cache else None
    independent = independent_protected_gate(sel, Path(a.reference_dir), expected_hashes, near_cache) if a.reference_dir else {"checked": False}
    if not independent.get("checked") or independent.get("violations"):
        raise SystemExit(f"independent protected gate failed: {independent}")
    (d / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel))
    (d / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rej))
    man = {"policy": POLICY, "accepted": False,
           "acceptance_scope": "gated candidate only; not registry admission or redistribution", "seed": SEED, "prompts": len(prompts), "gate_passed": len(acc), "balanced_pool": len(rows), "selected": len(sel),
           "selected_by_type": dict(Counter(r["question"]["type"] for r in sel)), "rejected": len(rej),
           "rejected_by_reason": dict(Counter(r["reason"] for r in rej)),
           "generated_by_model": dict(Counter(r["generator"] for r in sel)),
           "noul_true_fraction": (lambda xs: round(sum(xs) / len(xs), 3) if xs else None)([r["label"] for r in sel if r["question"]["type"] == "noul"]),
           "choice_gold_position": dict(Counter(r["label"] for r in sel if r["question"]["type"] == "choice")),
           "request_fingerprints": fingerprint_info, "corpus_dedup": corpus_info, "non_gating_template_ngram_diagnostic": leak, "independent_protected_gate": independent, "admission": admission_info,
            "target_quotas": dict(QUOTAS), "quota_shortfalls": {t: max(0, QUOTAS[t] - sum(r["question"]["type"] == t for r in sel)) for t in QUOTAS},
            "rows_sha256": hashlib.sha256((d / "rows.jsonl").read_bytes()).hexdigest(),
           "bakeoff_routing_weights": routing_weights()}
    (d / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
