"""Compute bake-off metrics from ``prompts.jsonl`` and ``calls.jsonl`` alone.

Nothing here talks to the gateway.  Run it twice on the same two files and the output
is identical.

Routing rule (fixed before the full run; see ``routing_proposal``):

* A model is *eligible* for a task only if its final programmatic-gold verification
  rate is at least ``GATE_VERIFIED`` and, among its verified items, the independent
  solver agrees with the gold at least ``GATE_SOLVER`` of the time.
* The proposed mixture weight of an eligible model is proportional to its *confirmed
  yield*: items that are verified **and** solver-confirmed, divided by prompts.
  Weights are capped at ``WEIGHT_CAP`` and the excess is redistributed.
* An item whose generator is the only source of its gold is never accepted: gold is
  always the program's value.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from . import prompts as P
from . import verify as V
from .run import CallStore, final_generation

GATE_VERIFIED = 0.80
GATE_SOLVER = 0.80
WEIGHT_CAP = 0.40
NEAR_DUP = 0.70
LEAK_NGRAM = 8


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def chi2_uniform_p(counts: list[int]) -> float | None:
    """p-value of a chi-square goodness-of-fit against a uniform split (df = k - 1, k in 2..4)."""
    n, k = sum(counts), len(counts)
    if n == 0 or k < 2:
        return None
    x = sum((c - n / k) ** 2 / (n / k) for c in counts)
    if k == 2:
        return math.erfc(math.sqrt(x / 2))
    if k == 3:
        return math.exp(-x / 2)
    if k == 4:
        return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    return None


def load_reference_index(reference_dir: Path | None) -> tuple[set[int], list[str]]:
    """Hashed 8-gram shingles of every text field in benchmark JSONL files (read only)."""
    index: set[int] = set()
    used: list[str] = []
    if not reference_dir:
        return index, used
    for path in sorted(reference_dir.glob("*/*.jsonl")):
        if path.stat().st_size > 60_000_000:
            continue
        used.append(f"{path.parent.name}/{path.name}")
        for line in path.read_text(errors="ignore").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            texts = [str(rec.get("state", "")), str(rec.get("question", {}).get("instructions", "") if isinstance(rec.get("question"), dict) else rec.get("question", ""))]
            for t in texts:
                for g in _ngrams(_tokens(t), LEAK_NGRAM):
                    index.add(hash(g))
    return index, used


def collect_items(prompts: list[dict[str, Any]], store: CallStore, models: list[str]) -> list[dict[str, Any]]:
    """One record per (prompt, model): final verdict plus call-level facts."""
    items = []
    idx_in_task: dict[str, int] = {}
    for p in prompts:
        idx_in_task[p["task"]] = idx_in_task.get(p["task"], -1) + 1
        for m in models:
            gen = store.records.get(f"gen|{p['prompt_id']}|{m}")
            if gen is None:
                continue
            rep = store.records.get(f"repair|{p['prompt_id']}|{m}")
            first_obj, first_strict = V.parse_json_object(gen.get("content", "")) if gen.get("ok") else (None, False)
            first = V.verify(p["task"], p, first_obj)
            obj, verdict, repaired, strict = final_generation(p["task"], p, gen, rep)
            solves = [r for k, r in store.records.items() if k.startswith(f"solve|{p['prompt_id']}|{m}|")]
            # The log is append-only across runs: ignore solves by models outside the current
            # set (stale ring assignments) and prefer a successful call over a failed one.
            solves = [r for r in solves if r["model"] in models and r["model"] != m]
            solves.sort(key=lambda r: not r.get("ok"))
            solve = solves[0] if solves else None
            solved: bool | None = None
            if solve and solve.get("ok"):
                ans, _ = V.parse_json_object(solve.get("content", ""))
                solved = V.score_solver_answer(p["task"], verdict, ans.get("answer") if ans else None)
            items.append({
                "prompt": p, "model": m, "gen": gen, "repair": rep, "first": first, "first_strict": first_strict,
                "verdict": verdict, "repaired": repaired, "solve": solve, "solved": solved,
                "solver": solve["model"] if solve else None,
            })
    return items


def _group(items, task=None):
    out = collections.defaultdict(list)
    for it in items:
        if task is None or it["prompt"]["task"] == task:
            out[it["model"]].append(it)
    return out


def metrics_for(rows: list[dict[str, Any]], task: str, ref_index: set[int], all_rows_by_prompt: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    n = len(rows)
    gens = [r["gen"] for r in rows]
    calls = gens + [r["repair"] for r in rows if r["repair"]]
    ok_gen = [g for g in gens if g.get("ok")]
    final = [r["verdict"] for r in rows]
    m: dict[str, Any] = {"n_prompts": n}

    # schema / parse
    m["transport_failure_rate"] = _rate(n - len(ok_gen), n)
    m["strict_json_rate"] = _rate(sum(r["first_strict"] for r in rows), n)
    m["first_pass_schema_ok"] = _rate(sum(r["first"]["schema_ok"] for r in rows), n)
    m["final_schema_ok"] = _rate(sum(v["schema_ok"] for v in final), n)
    m["truncated_rate"] = _rate(sum(g.get("finish_reason") == "length" for g in ok_gen), len(ok_gen))

    # repair / retry
    need = [r for r in rows if r["repair"] is not None]
    m["repair_attempt_rate"] = _rate(len(need), n)
    m["repair_success_rate"] = _rate(sum(r["repaired"] for r in need), len(need))
    all_calls = [c for c in calls if c]
    m["retry_rate"] = _rate(sum(1 for c in all_calls if c.get("attempts", 1) > 1), len(all_calls))

    # gold verifiability
    m["check_evaluable_rate"] = _rate(sum(bool(v.get("check_ok")) or task == "confounders" and v["schema_ok"] for v in final), n)
    m["gold_verified_rate"] = _rate(sum(bool(v.get("gold_verified")) for v in final), n)
    m["first_pass_gold_verified_rate"] = _rate(sum(bool(r["first"].get("gold_verified")) for r in rows), n)
    if task != "confounders":
        sch = [v for v in final if v["schema_ok"]]
        m["constant_check_rate"] = _rate(sum(bool(v.get("constant_check")) for v in sch), len(sch))
        ev = [v for v in sch if v.get("check_ok")]
        m["declared_matches_program"] = _rate(sum(bool(v.get("gold_verified")) for v in ev), len(ev))
    if task == "choice":
        sch = [v for v in final if v["schema_ok"] and v.get("check_ok")]
        m["unique_gold_option_rate"] = _rate(sum(v.get("n_matching_options") == 1 for v in sch), len(sch))

    verified = [r for r in rows if r["verdict"].get("gold_verified")]
    # independent cross-check / label ambiguity
    judged = [r for r in verified if r["solved"] is not None]
    m["solver_coverage"] = _rate(len(judged), len(verified))
    m["solver_agreement"] = _rate(sum(r["solved"] for r in judged), len(judged))
    m["confirmed_yield"] = _rate(sum(1 for r in judged if r["solved"]), n)
    solver_acc = collections.defaultdict(list)
    for r in judged:
        solver_acc[r["solver"]].append(r["solved"])
    m["solver_agreement_by_solver"] = {s: [sum(v), len(v)] for s, v in sorted(solver_acc.items())}
    qs = [v["question"] for v in final if v.get("question")]
    m["hedge_rate"] = _rate(sum(bool(v.get("hedged")) for v in final if v["schema_ok"]), sum(v["schema_ok"] for v in final)) if task != "confounders" else None

    # distractor / confounder plausibility
    if task == "choice":
        ch = [v for v in final if v["schema_ok"] and v.get("check_ok")]
        m["distractors_distinct"] = _rate(sum(bool(v.get("distractors_distinct")) for v in ch), len(ch))
        m["distractors_grounded_mean"] = round(statistics.mean([v["distractors_grounded"] for v in ch]), 3) if ch else None
        m["options_same_type"] = _rate(sum(bool(v.get("options_same_type")) for v in ch), len(ch))
    if task == "confounders":
        ok = [v for v in final if v["schema_ok"]]
        m["exactly_three_options"] = _rate(sum(bool(v.get("exactly_three")) for v in ok), n)
        m["all_options_valid_snake_case"] = _rate(sum(bool(v.get("all_valid")) for v in ok), n)
        m["description_length_ok"] = _rate(sum(bool(v.get("length_ok")) for v in ok), len(ok))
        m["restates_true_false"] = _rate(sum(bool(v.get("restates_binary")) for v in ok), len(ok))
        m["relevance_mean"] = round(statistics.mean([v["relevance"] for v in ok]), 3) if ok else None
        m["option_overlap_max_mean"] = round(statistics.mean([v["max_pairwise_overlap"] for v in ok]), 3) if ok else None
        picked_conf = [r for r in judged if r["solved"] is False]
        m["solver_picks_non_gold"] = _rate(len(picked_conf), len(judged))

    # position bias
    if task == "choice":
        pos = collections.Counter(v["answer"] for v in final if v["schema_ok"] and v.get("gold_verified"))
        counts = [pos.get(k, 0) for k in "abcd"]
        m["gold_position_counts"] = counts
        m["gold_position_chi2_p"] = None if sum(counts) < 8 else round(chi2_uniform_p(counts), 4)
        ch = [v for v in final if v["schema_ok"] and v.get("check_ok")]
        m["gold_is_longest_rate"] = _rate(sum(bool(v.get("gold_is_longest")) for v in ch), len(ch))
    if task == "noul":
        lab = [v["gold"] for v in final if v.get("gold_verified")]
        m["true_fraction_of_verified"] = _rate(sum(lab), len(lab))

    # diversity / near-duplicate / novelty
    toks = [_tokens(q) for q in qs]
    bigrams = [g for t in toks for g in _ngrams(t, 2)]
    allbi = [g for t in toks for g in [tuple(t[i : i + 2]) for i in range(len(t) - 1)]]
    m["distinct_2"] = _rate(len(set(allbi)), len(allbi))
    m["opening_3gram_distinct"] = _rate(len({tuple(t[:3]) for t in toks}), len(toks))
    m["distinct_check_structures"] = len({v["structure"] for v in final if v.get("structure")}) if task != "confounders" else None
    shingles = [_ngrams(t, 3) for t in toks]
    pairs = [(i, j) for i in range(len(shingles)) for j in range(i + 1, len(shingles))]
    sims = [_jaccard(shingles[i], shingles[j]) for i, j in pairs]
    m["near_duplicate_pair_rate"] = _rate(sum(s >= NEAR_DUP for s in sims), len(sims))
    cross = []
    for r in rows:
        mine = _ngrams(_tokens(r["verdict"].get("question", "")), 3)
        for other in all_rows_by_prompt.get(r["prompt"]["prompt_id"], []):
            if other["model"] != r["model"] and other["verdict"].get("question"):
                cross.append(_jaccard(mine, _ngrams(_tokens(other["verdict"]["question"]), 3)))
    m["cross_model_similarity_mean"] = round(statistics.mean(cross), 3) if cross else None
    nov = []
    for r in rows:
        q = r["verdict"].get("question")
        if q and task != "confounders":
            qt = _ngrams(_tokens(q), 3)
            st = _ngrams(_tokens(r["prompt"]["state"]), 3)
            nov.append(len(qt - st) / len(qt) if qt else 0.0)
    m["novelty_trigram_vs_source"] = round(statistics.mean(nov), 3) if nov else None

    if task == "confounders":
        # The "question" is the shared programmatic seed, so these would compare the seeds, not the models.
        for key in ("distinct_2", "opening_3gram_distinct", "near_duplicate_pair_rate", "cross_model_similarity_mean", "novelty_trigram_vs_source"):
            m[key] = None

    # leakage
    if task != "confounders":
        sch = [v for v in final if v["schema_ok"]]
        m["field_name_leak_rate"] = _rate(sum(bool(v.get("field_leak")) for v in sch), len(sch))
        m["gold_in_question_rate"] = _rate(sum(bool(v.get("gold_in_question")) for v in sch), len(sch)) if task != "noul" else None
    if ref_index:
        hit = 0
        for v in final:
            texts = [v.get("question", "")] + list((v.get("options") or {}).values())
            grams = {hash(g) for t in texts for g in _ngrams(_tokens(str(t)), LEAK_NGRAM)}
            hit += bool(grams & ref_index)
        m["benchmark_8gram_hit_rate"] = _rate(hit, len([v for v in final if v["schema_ok"]]))

    # difficulty
    if task != "confounders":
        cx = [v["complexity"] for v in final if v.get("complexity")]
        m["complexity_nodes_mean"] = round(statistics.mean([c["nodes"] for c in cx]), 1) if cx else None
        m["complexity_fields_mean"] = round(statistics.mean([c["fields"] for c in cx]), 2) if cx else None
        m["aggregates_mean"] = round(statistics.mean([c["aggregates"] for c in cx]), 2) if cx else None
    for diff in ("easy", "hard"):
        sub = [r for r in judged if r["prompt"]["difficulty"] == diff]
        m[f"solver_agreement_{diff}"] = _rate(sum(r["solved"] for r in sub), len(sub))
        sub_all = [r for r in rows if r["prompt"]["difficulty"] == diff]
        m[f"gold_verified_{diff}"] = _rate(sum(bool(r["verdict"].get("gold_verified")) for r in sub_all), len(sub_all))

    # throughput / cost
    lat = [g["latency_s"] for g in ok_gen]
    m["latency_p50_s"] = _pct(lat, 0.5)
    m["latency_p95_s"] = _pct(lat, 0.95)
    comp = [g["completion_tokens"] for g in ok_gen]
    m["completion_tokens_mean"] = round(statistics.mean(comp), 1) if comp else None
    m["reasoning_share"] = _rate(sum(g["reasoning_tokens"] for g in ok_gen), sum(comp)) if comp else None
    total_tokens = sum(c.get("completion_tokens", 0) for c in all_calls)
    m["completion_tokens_total_with_repairs"] = total_tokens
    m["tokens_per_verified_item"] = round(total_tokens / len(verified), 1) if verified else None
    m["tokens_per_confirmed_item"] = round(total_tokens / max(1, sum(1 for r in judged if r["solved"])), 1) if judged else None
    wall = sum(c.get("latency_s", 0) for c in all_calls)
    m["verified_items_per_call_minute"] = round(len(verified) / (wall / 60), 2) if wall else None
    m["tokens_per_second"] = round(total_tokens / wall, 1) if wall else None
    # coverage by stratum
    strata = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = f"{r['prompt']['domain']}/{r['prompt']['size']}/{r['prompt']['difficulty']}"
        strata[key][1] += 1
        strata[key][0] += bool(r["verdict"].get("gold_verified"))
    m["verified_by_stratum"] = {k: v for k, v in sorted(strata.items())}
    for key in ("instr_len",):
        for val in ("short", "long"):
            sub = [r for r in rows if r["prompt"][key] == val]
            m[f"gold_verified_instr_{val}"] = _rate(sum(bool(r["verdict"].get("gold_verified")) for r in sub), len(sub))
    return m


def routing_proposal(table: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Apply the pre-registered gate and weight rule.  Returns weights per task."""
    out: dict[str, Any] = {}
    for task, per_model in table.items():
        eligible, rejected = {}, {}
        for model, m in per_model.items():
            ver, sol, yld = m.get("gold_verified_rate"), m.get("solver_agreement"), m.get("confirmed_yield")
            if ver is not None and sol is not None and ver >= GATE_VERIFIED and sol >= GATE_SOLVER and yld:
                eligible[model] = yld
            else:
                rejected[model] = {"gold_verified_rate": ver, "solver_agreement": sol}
        weights: dict[str, float] = {}
        if eligible:
            total = sum(eligible.values())
            weights = {k: v / total for k, v in eligible.items()}
            for _ in range(6):
                over = {k for k, w in weights.items() if w > WEIGHT_CAP + 1e-9}
                if not over or len(over) == len(weights):
                    break
                excess = sum(weights[k] - WEIGHT_CAP for k in over)
                free = {k: w for k, w in weights.items() if k not in over}
                ftot = sum(free.values())
                weights = {**{k: WEIGHT_CAP for k in over}, **{k: w + excess * w / ftot for k, w in free.items()}}
        out[task] = {"weights": {k: round(v, 3) for k, v in sorted(weights.items())}, "ineligible": rejected}
    return out


def analyze(out_dir: Path, models: list[str], reference_dir: Path | None = None) -> dict[str, Any]:
    prompts = P.read_prompt_set(out_dir / "prompts.jsonl")
    store = CallStore(out_dir / "calls.jsonl")
    ref_index, ref_files = load_reference_index(reference_dir)
    items = collect_items(prompts, store, models)
    by_prompt = collections.defaultdict(list)
    for it in items:
        by_prompt[it["prompt"]["prompt_id"]].append(it)
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for task in P.TASKS:
        table[task] = {m: metrics_for(rows, task, ref_index, by_prompt) for m, rows in sorted(_group(items, task).items())}
    source_hits = None
    if ref_index:
        seen = {p["source_id"]: p["state"] for p in prompts}
        source_hits = sum(bool({hash(g) for g in _ngrams(_tokens(s), LEAK_NGRAM)} & ref_index) for s in seen.values())
    solver_overall = collections.defaultdict(lambda: [0, 0])
    for it in items:
        if it["solved"] is not None:
            solver_overall[it["solver"]][1] += 1
            solver_overall[it["solver"]][0] += bool(it["solved"])
    result = {
        "prompt_set_sha256": P.prompt_set_hash(prompts),
        "calls_sha256": hashlib.sha256((out_dir / "calls.jsonl").read_bytes()).hexdigest(),
        "n_prompts": len(prompts),
        "models": models,
        "gates": {"verified": GATE_VERIFIED, "solver": GATE_SOLVER, "weight_cap": WEIGHT_CAP, "near_dup_jaccard": NEAR_DUP},
        "reference_files_scanned": ref_files,
        "source_prompts_with_benchmark_8gram": source_hits,
        "solver_agreement_overall_by_solver": {k: v for k, v in sorted(solver_overall.items())},
        "tasks": table,
        "routing_proposal": routing_proposal(table),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    return result
