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
import sys
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import sources as S
from data.generator_bakeoff import verify as V
from data.generator_bakeoff.client import GatewayClient
from data.v3.gateway import GATEWAY_HOST, TunnelTransport
from data.v3.generators import ACTIVE, require_active_generator

SEED = 20261220
POLICY = "gen-stage/v1"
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
NEAR_DUP_JACCARD = 0.7


def routing_weights() -> dict[str, dict[str, float]]:
    out = {}
    for task, table in BAKEOFF.items():
        elig = {m: y for m, (v, y) in table.items() if m in ACTIVE and v >= VERIFIED_MIN}
        w = {m: y / sum(elig.values()) for m, y in elig.items()}
        for _ in range(10):  # cap and redistribute
            over = {m for m, x in w.items() if x > CAP}
            if not over:
                break
            free = {m: x for m, x in w.items() if m not in over}
            spare = sum(w[m] - CAP for m in over)
            tot = sum(free.values())
            w = {**{m: CAP for m in over}, **{m: x + spare * x / tot for m, x in free.items()}}
        out[task] = {m: round(x, 4) for m, x in w.items()}
    return out


def _assign(n: int, weights: dict[str, float], rng: random.Random) -> list[str]:
    raw = {m: n * w for m, w in weights.items()}
    cnt = {m: int(math.floor(x)) for m, x in raw.items()}
    for m in sorted(raw, key=lambda m: (-(raw[m] - cnt[m]), m))[: n - sum(cnt.values())]:
        cnt[m] += 1
    seq = [m for m, c in sorted(cnt.items()) for _ in range(c)]
    rng.shuffle(seq)
    return seq


def build_stage_prompts(seed: int = SEED) -> list[dict[str, Any]]:
    """Needs the local pacman db, zoneinfo and unicodedata, so run it where those exist."""
    rng = random.Random(seed)
    pools = {"pkg": S.load_pkg_pool(rng, 500), "zone": S.load_zone_pool(rng, 500), "unicode": S.load_unicode_pool(rng, 500)}
    cursor = {d: 0 for d in pools}
    weights = routing_weights()
    prompts: list[dict[str, Any]] = []
    for task, n in PROMPTS_PER_TASK.items():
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
            p = {"prompt_id": f"{task}:{domain}-{size}-{diff}-{i:03d}", "task": task, "source_id": f"{domain}-{i:03d}",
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
    if p["task"] == "noul":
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


async def generate(prompts, out_dir: Path, api_key: str, concurrency: int = 4, log=print) -> dict[str, Any]:
    from data.generator_bakeoff.run import Budget, CallStore, _call, final_generation, needs_repair
    store = CallStore(out_dir / "calls.jsonl")
    client = TunnelGatewayClient(api_key, global_concurrency=concurrency)
    budget = Budget(1_500_000)
    done = 0

    async def one(p):
        nonlocal done
        m = require_active_generator(p["generator"])
        text = gen_text(p)
        gen = await _call(client, store, budget, key=f"gen|{p['prompt_id']}|{m}", phase="gen", task=p["task"], prompt_id=p["prompt_id"],
                          model=m, text=text, max_tokens=P_MAX, temperature=0.7)
        if gen.get("ok"):
            obj, _ = V.parse_json_object(gen["content"])
            reason = needs_repair(p["task"], V.verify(p["task"], p, obj))
            if reason:
                await _call(client, store, budget, key=f"repair|{p['prompt_id']}|{m}", phase="repair", task=p["task"], prompt_id=p["prompt_id"],
                            model=m, text=P.build_repair_prompt(text, gen["content"], reason), max_tokens=P_MAX, temperature=0.7)
        done += 1
        if done % 20 == 0:
            log(f"generation {done}/{len(prompts)} tokens={budget.used} blocked={sorted(client.blocked)}")

    await asyncio.gather(*(one(p) for p in prompts))
    jobs = []
    for p in prompts:
        m = p["generator"]
        gen = store.records.get(f"gen|{p['prompt_id']}|{m}")
        if not gen or not gen.get("ok"):
            continue
        obj, verdict, _, _ = final_generation(p["task"], p, gen, store.records.get(f"repair|{p['prompt_id']}|{m}"))
        if verdict["schema_ok"] and verdict.get("check_ok") and verdict.get("gold") is not None:
            jobs.append(_solve(client, store, budget, p, verdict))
    log(f"solver calls: {len(jobs)}")
    await asyncio.gather(*jobs)
    return {"completion_tokens": budget.used, "blocked": sorted(client.blocked), "prompts": len(prompts), "solver_calls": len(jobs)}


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
    rows = []
    by_task = defaultdict(list)
    for a in accepted:
        by_task[a["prompt"]["task"]].append(a)
    for task, items in by_task.items():
        items.sort(key=lambda a: hashlib.sha256(f"{SEED}|{a['prompt']['prompt_id']}".encode()).hexdigest())
        if task == "choice":  # exact gold-position balance, assigned by program
            targets = []
            rng0 = random.Random(f"{SEED}|goldpos")
            while len(targets) < len(items):
                blk = list("abcd")
                rng0.shuffle(blk)
                targets += blk
            targets = targets[: len(items)]
        if task == "noul":  # label balance: equal trues and falses, up to what exists
            t = [a for a in items if a["verdict"]["gold"]]
            f = [a for a in items if not a["verdict"]["gold"]]
            k = min(len(t), len(f), QUOTAS["noul"] // 2)
            keep = t[:k] + f[:k]
            items = sorted(keep, key=lambda a: hashlib.sha256(f"{SEED}|{a['prompt']['prompt_id']}".encode()).hexdigest())
        for idx, a in enumerate(items):
            p, v = a["prompt"], a["verdict"]
            rid = f"v3gen-{task}-{p['domain']}-{hashlib.sha256(f'{SEED}|{p['prompt_id']}'.encode()).hexdigest()[:12]}"
            rng = random.Random(f"{SEED}|{rid}")
            if task == "noul":
                q, label = {"type": "noul", "instructions": v["question"]}, bool(v["gold"])
            elif task == "choice":
                gold_text = v["options"][v["answer"]]
                others = [t for k, t in v["options"].items() if k != v["answer"]]
                rng.shuffle(others)
                slots = list("abcd")
                gpos = targets[idx]
                texts = {}
                it = iter(others)
                for s in slots:
                    texts[s] = gold_text if s == gpos else next(it)
                q, label = {"type": "choice", "instructions": v["question"], "criteria": texts}, gpos
            else:
                n = score_levels(random.Random(f"{SEED}|{p['prompt_id']}"))
                level = min(int(v["gold"] * n), n - 1)
                q = {"type": "score", "instructions": v["question"] + " Choose the level that contains the answer.",
                     "criteria": level_criteria(n)}
                label = float(level)
            rows.append({"id": rid, "state": p["state"], "question": q, "label": label, "source": "v3gen", "split": "train",
                         "group": p["prompt_id"], "provenance": "program_gold", "generator": p["generator"],
                         "solver": p["solver"], "repaired": a["repaired"], "domain": p["domain"], "difficulty": p["difficulty"],
                         "policy": POLICY, "seed": SEED})
    return rows


def select_quota(rows: list[dict]) -> list[dict]:
    out, cnt = [], Counter()
    for r in sorted(rows, key=lambda r: r["id"]):
        t = r["question"]["type"]
        if cnt[t] < QUOTAS[t]:
            cnt[t] += 1
            out.append(r)
    return out


def ngram_leak(rows: list[dict], ref_dir: Path, n: int = 8) -> dict[str, Any]:
    ref: set[str] = set()
    files = 0
    for f in sorted(ref_dir.rglob("*.jsonl")) if ref_dir.exists() else []:
        files += 1
        for line in f.open(encoding="utf-8", errors="ignore"):
            w = re.findall(r"[a-z0-9]+", line.lower())
            ref.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))
    hits = 0
    for r in rows:
        w = re.findall(r"[a-z0-9]+", (r["question"]["instructions"] + " " + r["state"]).lower())
        if any(" ".join(w[i:i + n]) in ref for i in range(len(w) - n + 1)):
            hits += 1
    return {"reference_files": files, "reference_ngrams": len(ref), "rows_with_hit": hits, "rows": len(rows), "checked": files > 0}


def main(argv=None) -> int:
    from data.generator_bakeoff.run import CallStore
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "generate", "finalize"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reference-dir")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "prompts.jsonl"
    if a.cmd == "build":
        ps = build_stage_prompts()
        pf.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in ps))
        c = Counter((p["task"], p["generator"]) for p in ps)
        print(json.dumps({"n": len(ps), "routing_weights": routing_weights(), "assigned": {f"{t}/{g}": n for (t, g), n in sorted(c.items())},
                          "prompts_sha256": hashlib.sha256(pf.read_bytes()).hexdigest()}))
        return 0
    prompts = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
    if a.cmd == "generate":
        import os
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise SystemExit("LLM_API_KEY not set")
        print(json.dumps(asyncio.run(generate(prompts, d, key))))
        return 0
    store = CallStore(d / "calls.jsonl")
    acc, rej = gate_items(prompts, store.records)
    rows = to_rows(acc)
    sel = select_quota(rows)
    leak = ngram_leak(sel, Path(a.reference_dir)) if a.reference_dir else {"checked": False}
    (d / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel))
    (d / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rej))
    man = {"policy": POLICY, "seed": SEED, "prompts": len(prompts), "gate_passed": len(acc), "balanced_pool": len(rows), "selected": len(sel),
           "selected_by_type": dict(Counter(r["question"]["type"] for r in sel)), "rejected": len(rej),
           "rejected_by_reason": dict(Counter(r["reason"] for r in rej)),
           "generated_by_model": dict(Counter(r["generator"] for r in sel)),
           "noul_true_fraction": (lambda xs: round(sum(xs) / len(xs), 3) if xs else None)([r["label"] for r in sel if r["question"]["type"] == "noul"]),
           "choice_gold_position": dict(Counter(r["label"] for r in sel if r["question"]["type"] == "choice")),
           "ngram_leakage_scan": leak, "rows_sha256": hashlib.sha256((d / "rows.jsonl").read_bytes()).hexdigest(),
           "bakeoff_routing_weights": routing_weights()}
    (d / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
