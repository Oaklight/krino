"""Jev (saved) vs Drex v2.0 (self-hosted) teacher-score pilot.

Three subcommands, all stdlib only:

``sample``   pick a stratified, cluster-disjoint, gold-provenance sample from the
             pinned canonical V2 corpus.  Reads the whole corpus: run it on the
             CPU host, not the laptop.
``query``    send each sampled question to the Drex endpoint (one question per
             request) and log the raw response, errors and latency.  Jev is NOT
             queried: the saved ``teacher_probs["jev"]`` is reused.
``analyze``  compare the two teachers against gold and against each other.

Drex speaks the same ``POST /v1/systemone`` protocol as Jev, so the transport is
``JevClient`` pointed at another base URL.  The endpoint and key come from
``DREX_BASE_URL`` and ``DREX_API_KEY``; neither is stored in the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_client import JevClient  # noqa: E402

CANONICAL_V2_SHA256 = "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
HELDOUT_PATH = "model/experiments/canonical/heldout_6400.json"
SEED = 20261218
DEFAULT_QUOTAS = {"choice": 100, "noul": 80, "score": 60}
EXCLUDED_SOURCES = frozenset({"openjev_authored144"})
MAX_STATE_CHARS = 8000
MAX_OPTIONS = 30
EXPECTED_MODEL = "drex-v2.0"
EPS = 1e-4


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def option_keys(question: dict[str, Any]) -> list[str]:
    """Option keys in the order the request presents them."""
    kind = question["type"]
    if kind == "noul":
        return ["false", "true"]
    if kind == "choice":
        return list(question["criteria"])
    return [str(i) for i in range(len(question["criteria"]))]


def api_question(question: dict[str, Any], reverse: bool = False) -> dict[str, Any]:
    """The question exactly as sent: type, instructions, criteria (no extras)."""
    out: dict[str, Any] = {"type": question["type"]}
    if "instructions" in question:
        out["instructions"] = question["instructions"]
    if "criteria" in question:
        criteria = question["criteria"]
        if reverse:
            if question["type"] != "choice":
                raise ValueError("only choice criteria are order-permuted")
            criteria = dict(reversed(list(criteria.items())))
        out["criteria"] = criteria
    return out


def normalise(probs: dict[str, float], keys: list[str]) -> list[float] | None:
    """Probabilities in ``keys`` order, renormalised to sum 1; None if unusable."""
    try:
        vec = [float(probs[k]) for k in keys]
    except (KeyError, TypeError, ValueError):
        return None
    if any(not math.isfinite(v) or v < 0 for v in vec) or sum(vec) <= 0:
        return None
    total = sum(vec)
    return [v / total for v in vec]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# sample
# --------------------------------------------------------------------------

def jev_probs(row: dict[str, Any]) -> list[float] | None:
    teacher = (row.get("teacher_probs") or {}).get("jev")
    if not isinstance(teacher, dict):
        return None
    vec = normalise(teacher, option_keys(row["question"]))
    if vec is None or set(teacher) != set(option_keys(row["question"])):
        return None
    raw_sum = sum(float(v) for v in teacher.values())
    return vec if abs(raw_sum - 1.0) <= 0.03 else None


def row_is_valid(row: dict[str, Any]) -> bool:
    question = row["question"]
    kind = question["type"]
    if kind not in DEFAULT_QUOTAS or row.get("provenance") != "gold":
        return False
    if row.get("answerable") is False or row["source"] in EXCLUDED_SOURCES:
        return False
    if not row.get("group") or len(row["state"]) > MAX_STATE_CHARS:
        return False
    if jev_probs(row) is None or len(option_keys(question)) > MAX_OPTIONS:
        return False
    label = row["label"]
    if kind == "choice":
        return isinstance(label, str) and label in question["criteria"]
    if kind == "noul":
        return isinstance(label, bool)
    return isinstance(label, (int, float)) and not isinstance(label, bool)


def stable_rank(row_id: str) -> str:
    return hashlib.sha256(f"{SEED}\0{row_id}".encode()).hexdigest()


def pick_sample(rows: list[dict[str, Any]], heldout_ids: set[str],
                heldout_clusters: set[tuple[str, str]],
                quotas: dict[str, int]) -> list[dict[str, Any]]:
    """Round-robin over sources within each type, one row per (source, group)."""
    pool: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] != "train" or row["id"] in heldout_ids:
            continue
        if (row["source"], row["group"]) in heldout_clusters or not row_is_valid(row):
            continue
        pool[row["question"]["type"]][row["source"]].append(row)
    chosen: list[dict[str, Any]] = []
    used_clusters: set[tuple[str, str]] = set()
    used_states: set[str] = set()
    for kind, quota in quotas.items():
        queues = {s: sorted(v, key=lambda r: stable_rank(r["id"])) for s, v in pool[kind].items()}
        order = sorted(queues, key=lambda s: stable_rank(s))
        taken = 0
        while taken < quota and any(queues.values()):
            for source in order:
                queue = queues[source]
                while queue:
                    row = queue.pop(0)
                    cluster = (row["source"], row["group"])
                    state_hash = hashlib.sha256(row["state"].encode()).hexdigest()
                    if cluster in used_clusters or state_hash in used_states:
                        continue
                    used_clusters.add(cluster)
                    used_states.add(state_hash)
                    chosen.append(row)
                    taken += 1
                    break
                if taken >= quota:
                    break
    return chosen


def cmd_sample(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    digest = sha256_file(corpus)
    if digest != CANONICAL_V2_SHA256:
        raise SystemExit(f"corpus sha256 {digest} is not the pinned canonical V2")
    heldout = json.loads(Path(args.heldout).read_text(encoding="utf-8"))
    heldout_ids = set(heldout["ids"])
    heldout_clusters = {(c["source"], c["group"]) for c in heldout["clusters"]}
    rows = read_jsonl(corpus)
    quotas = {"choice": args.choice, "noul": args.noul, "score": args.score}
    sample = pick_sample(rows, heldout_ids, heldout_clusters, quotas)
    out = Path(args.out)
    write_jsonl(out, sample)
    ids = [r["id"] for r in sample]
    manifest = {
        "schema": "teacher-pilot-sample/v1",
        "corpus_sha256": digest,
        "heldout_ids_sha256": heldout["ids_sha256"],
        "seed": SEED,
        "quotas": quotas,
        "excluded_sources": sorted(EXCLUDED_SOURCES),
        "rules": [
            "split == train, provenance == gold, answerable not False",
            "teacher_probs['jev'] present, keys == option keys, raw sum within 0.03 of 1",
            "gold label is a valid option / bool / number",
            "row not in the 6,424 held-out ids; (source, group) not a held-out cluster",
            "at most one row per (source, group); no repeated state text",
            f"state <= {MAX_STATE_CHARS} chars, options <= {MAX_OPTIONS}",
            "per type: round-robin over sources, within a source ordered by sha256(seed, id)",
        ],
        "n": len(sample),
        "by_type": dict(Counter(r["question"]["type"] for r in sample)),
        "by_type_source": {
            f"{t}/{s}": n for (t, s), n in sorted(Counter(
                (r["question"]["type"], r["source"]) for r in sample).items())},
        "ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "sample_file_sha256": sha256_file(out),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("n", "by_type", "ids_sha256")}))
    return 0


# --------------------------------------------------------------------------
# query
# --------------------------------------------------------------------------

def parse_answer(question: dict[str, Any], answer: dict[str, Any], reverse: bool) -> dict[str, Any]:
    """Normalise one Drex answer into probabilities over the ORIGINAL option order."""
    keys = option_keys(question)
    kind = question["type"]
    if kind == "noul":
        p_true = float(answer["noul"])
        raw = {"false": round(1 - p_true, 4), "true": p_true}
    else:
        raw = answer["probabilities"]
    vec = normalise(raw, keys)
    result: dict[str, Any] = {"raw": raw, "probs": vec}
    if kind == "score" and vec is not None:
        result["raw_score"] = answer.get("score")
        result["expected_score"] = sum(i * p for i, p in enumerate(vec))
    if kind == "choice":
        result["raw_choice"] = answer.get("choice")
    return result


def one_request(client: JevClient, row: dict[str, Any], variant: str) -> dict[str, Any]:
    question = row["question"]
    reverse = variant == "reversed"
    payload_q = api_question(question, reverse=reverse)
    record: dict[str, Any] = {"id": row["id"], "variant": variant}
    started = time.perf_counter()
    try:
        response = client.ask_raw(row["state"], {"q": payload_q}, model=EXPECTED_MODEL)
        record["client_ms"] = round((time.perf_counter() - started) * 1000, 1)
        record["status"] = response.status
        body = response.body.decode("utf-8", errors="replace")
        if response.status != 200:
            record["error"] = body[:300]
            return record
        parsed = json.loads(body)
        record["model"] = parsed.get("model")
        record["server_ms"] = parsed.get("latency_ms")
        record["usage"] = parsed.get("usage")
        record["response"] = parsed["answers"]["q"]
        record["parsed"] = parse_answer(question, parsed["answers"]["q"], reverse)
        if record["parsed"]["probs"] is None:
            record["error"] = "unusable probabilities"
    except Exception as exc:  # noqa: BLE001 - logged, never swallowed silently
        record["client_ms"] = round((time.perf_counter() - started) * 1000, 1)
        record["status"] = None
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def cmd_query(args: argparse.Namespace) -> int:
    base = os.environ.get("DREX_BASE_URL", "http://127.0.0.1:18097")
    key = os.environ.get("DREX_API_KEY")
    if not key:
        raise SystemExit("set DREX_API_KEY (never stored in the repository)")
    rows = read_jsonl(Path(args.sample))
    if args.limit:
        rows = rows[: args.limit] if not args.stratified_limit else stratified_head(rows, args.limit)
    out = Path(args.out)
    done: set[tuple[str, str]] = set()
    if out.exists():
        done = {(r["id"], r["variant"]) for r in read_jsonl(out) if r.get("status") == 200 and not r.get("error")}
    jobs = []
    for row in rows:
        variants = ["original"] + (["reversed"] if row["question"]["type"] == "choice" and not args.no_order else [])
        for variant in variants:
            if (row["id"], variant) not in done:
                jobs.append((row, variant))
    client = JevClient(api_key=key, base_url=base, timeout=args.timeout)
    print(f"jobs {len(jobs)} (already done {len(done)}), concurrency {args.concurrency}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(args.concurrency) as pool:
        for record in pool.map(lambda j: _with_retry(client, *j, args.retries), jobs):
            record["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if record.get("error"):
                errors += 1
            if record.get("model") not in (None, EXPECTED_MODEL):
                raise SystemExit(f"model drift: {record['model']!r}")
    print(f"written {len(jobs)} records, errors {errors}")
    return 0


def _with_retry(client: JevClient, row: dict[str, Any], variant: str, retries: int) -> dict[str, Any]:
    record = one_request(client, row, variant)
    for attempt in range(retries):
        # Retry only transport failures and 5xx; a 4xx is deterministic.
        if record.get("status") is not None and record["status"] < 500:
            break
        if not record.get("error"):
            break
        time.sleep(2 * (attempt + 1))
        record = one_request(client, row, variant)
        record["retried"] = attempt + 1
    return record


def stratified_head(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["question"]["type"]].append(row)
    out: list[dict[str, Any]] = []
    queues = [list(v) for _, v in sorted(by_type.items())]
    while len(out) < n and any(queues):
        for queue in queues:
            if queue and len(out) < n:
                out.append(queue.pop(0))
    return out


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------

def argmax(vec: list[float]) -> int:
    return max(range(len(vec)), key=vec.__getitem__)


def gold_index(row: dict[str, Any]) -> int | None:
    question, label = row["question"], row["label"]
    if question["type"] == "noul":
        return 1 if label else 0
    if question["type"] == "choice":
        return option_keys(question).index(label)
    nearest = round(float(label))
    return nearest if 0 <= nearest < len(question["criteria"]) and abs(label - nearest) < 1e-9 else None


def nll(vec: list[float], idx: int) -> float:
    return -math.log(max(vec[idx], EPS))


def brier(vec: list[float], idx: int) -> float:
    return sum((p - (1.0 if i == idx else 0.0)) ** 2 for i, p in enumerate(vec))


def ece(confs: list[float], hits: list[int], bins: int = 10) -> float | None:
    if not confs:
        return None
    total = 0.0
    for b in range(bins):
        members = [i for i, c in enumerate(confs) if (c * bins >= b and c * bins < b + 1) or (b == bins - 1 and c == 1.0)]
        if members:
            total += len(members) / len(confs) * abs(
                sum(hits[i] for i in members) / len(members) - sum(confs[i] for i in members) / len(members))
    return total


def js_divergence(p: list[float], q: list[float]) -> float:
    m = [(a + b) / 2 for a, b in zip(p, q)]
    def kl(a: list[float], b: list[float]) -> float:
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def tv(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=xs.__getitem__)
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def paired_bootstrap(deltas: list[float], reps: int = 2000) -> tuple[float, float] | None:
    if len(deltas) < 5:
        return None
    rng = random.Random(SEED)
    means = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def r4(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def summarise_type(kind: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    """items: rows with jev (vec), drex (vec), gold idx, drex_rev (vec|None)."""
    out: dict[str, Any] = {"n": len(items)}
    if not items:
        return out
    for name in ("jev", "drex"):
        hits = [int(argmax(i[name]) == i["gold"]) for i in items]
        confs = [max(i[name]) for i in items]
        out[name] = {
            "gold_accuracy": r4(statistics.fmean(hits)),
            "mean_nll_gold": r4(statistics.fmean(nll(i[name], i["gold"]) for i in items)),
            "mean_brier": r4(statistics.fmean(brier(i[name], i["gold"]) for i in items)),
            "ece_10bin": r4(ece(confs, hits)),
            "mean_top_confidence": r4(statistics.fmean(confs)),
        }
    acc_d = [float(argmax(i["drex"]) == i["gold"]) - float(argmax(i["jev"]) == i["gold"]) for i in items]
    nll_d = [nll(i["drex"], i["gold"]) - nll(i["jev"], i["gold"]) for i in items]
    out["paired_delta_drex_minus_jev"] = {
        "accuracy": r4(statistics.fmean(acc_d)), "accuracy_ci95": [r4(x) for x in (paired_bootstrap(acc_d) or ())],
        "nll_gold": r4(statistics.fmean(nll_d)), "nll_gold_ci95": [r4(x) for x in (paired_bootstrap(nll_d) or ())],
    }
    quad = Counter(
        ("both" if argmax(i["jev"]) == i["gold"] and argmax(i["drex"]) == i["gold"]
         else "jev_only" if argmax(i["jev"]) == i["gold"]
         else "drex_only" if argmax(i["drex"]) == i["gold"] else "neither") for i in items)
    out["gold_agreement_quadrants"] = dict(quad)
    disagree = [i for i in items if argmax(i["jev"]) != argmax(i["drex"])]
    out["argmax_disagreement_rate"] = r4(len(disagree) / len(items))
    out["mean_js_divergence"] = r4(statistics.fmean(js_divergence(i["jev"], i["drex"]) for i in items))
    out["mean_total_variation"] = r4(statistics.fmean(tv(i["jev"], i["drex"]) for i in items))
    if kind == "choice":
        rhos = [spearman(i["jev"], i["drex"]) for i in items if len(i["jev"]) >= 3]
        rhos = [r for r in rhos if r is not None]
        out["mean_within_row_option_spearman"] = r4(statistics.fmean(rhos)) if rhos else None
    elif kind == "noul":
        out["spearman_p_true_across_rows"] = r4(spearman([i["jev"][1] for i in items], [i["drex"][1] for i in items]))
    else:
        out["spearman_expected_score_across_rows"] = r4(spearman(
            [sum(k * p for k, p in enumerate(i["jev"])) for i in items],
            [sum(k * p for k, p in enumerate(i["drex"])) for i in items]))
    rev = [i for i in items if i.get("drex_rev")]
    if rev:
        out["drex_order_sensitivity"] = {
            "n": len(rev),
            "argmax_flip_rate": r4(statistics.fmean(float(argmax(i["drex"]) != argmax(i["drex_rev"])) for i in rev)),
            "mean_total_variation_orig_vs_reversed": r4(statistics.fmean(tv(i["drex"], i["drex_rev"]) for i in rev)),
            "gold_accuracy_original": r4(statistics.fmean(float(argmax(i["drex"]) == i["gold"]) for i in rev)),
            "gold_accuracy_reversed": r4(statistics.fmean(float(argmax(i["drex_rev"]) == i["gold"]) for i in rev)),
            "jev_order_sensitivity": "not measured: Jev is not re-queried",
        }
    return out


def score_semantics(rows: list[dict[str, Any]], drex: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score rows are reported separately: expected-score error by label kind."""
    by_source: dict[str, list[tuple[float, float, float | None, int]]] = defaultdict(list)
    for row in rows:
        rec = drex.get((row["id"], "original"))
        jev = jev_probs(row)
        if row["question"]["type"] != "score" or not rec or not rec.get("parsed") or jev is None:
            continue
        levels = len(jev)
        ej = sum(i * p for i, p in enumerate(jev))
        ed = rec["parsed"]["expected_score"]
        by_source[f"{row['source']}/{row.get('label_kind')}"].append((ej, ed, float(row["label"]), levels))
    out = {}
    for name, vals in sorted(by_source.items()):
        gold = [v[2] for v in vals]
        in_range = all(0 <= g <= v[3] - 1 for g, v in zip(gold, vals))
        out[name] = {
            "n": len(vals),
            "levels": sorted({v[3] for v in vals}),
            "gold_min": min(gold), "gold_max": max(gold),
            "gold_on_expected_score_scale": in_range,
            "mae_expected_vs_gold_jev": r4(statistics.fmean(abs(v[0] - v[2]) for v in vals)) if in_range else None,
            "mae_expected_vs_gold_drex": r4(statistics.fmean(abs(v[1] - v[2]) for v in vals)) if in_range else None,
            "mean_abs_expected_score_diff": r4(statistics.fmean(abs(v[0] - v[1]) for v in vals)),
            "mean_expected_jev": r4(statistics.fmean(v[0] for v in vals)),
            "mean_expected_drex": r4(statistics.fmean(v[1] for v in vals)),
        }
    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    rows = read_jsonl(Path(args.sample))
    records = read_jsonl(Path(args.responses))
    drex: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:  # the last record per (id, variant) wins
        drex[(rec["id"], rec["variant"])] = rec
    ok = lambda r: r is not None and r.get("status") == 200 and not r.get("error") and r.get("parsed", {}).get("probs")  # noqa: E731
    per_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_source: dict[str, Counter] = defaultdict(Counter)
    dropped = Counter()
    for row in rows:
        kind = row["question"]["type"]
        rec = drex.get((row["id"], "original"))
        gold = gold_index(row)
        if not ok(rec):
            dropped[f"{kind}:drex_error_or_missing"] += 1
            continue
        if gold is None:
            dropped[f"{kind}:gold_not_on_option_scale"] += 1
            continue
        item = {"jev": jev_probs(row), "drex": rec["parsed"]["probs"], "gold": gold, "source": row["source"]}
        rev = drex.get((row["id"], "reversed"))
        if kind == "choice" and ok(rev):
            # parse_answer already keyed the reversed-order answer by option key,
            # so its vector is in the ORIGINAL option order; no remapping here.
            item["drex_rev"] = rev["parsed"]["probs"]
        per_type[kind].append(item)
        agree = argmax(item["jev"]) == argmax(item["drex"])
        per_source[f"{kind}/{row['source']}"].update(n=1, argmax_disagree=0 if agree else 1,
                                                    jev_right=int(argmax(item["jev"]) == gold),
                                                    drex_right=int(argmax(item["drex"]) == gold))
    latencies = [r["server_ms"] for r in drex.values() if r.get("server_ms") is not None]
    client_ms = [r["client_ms"] for r in drex.values() if r.get("client_ms") is not None]
    def pct(xs: list[float], q: float) -> float | None:
        return r4(sorted(xs)[min(len(xs) - 1, int(q * len(xs)))]) if xs else None
    summary = {
        "schema": "teacher-pilot-summary/v1",
        "n_sample_rows": len(rows),
        "n_requests": len(records),
        "n_request_errors": sum(1 for r in drex.values() if r.get("error")),
        "dropped_rows": dict(dropped),
        "models_seen": sorted({r.get("model") for r in drex.values() if r.get("model")}),
        "latency_ms": {"server_p50": pct(latencies, 0.5), "server_p95": pct(latencies, 0.95),
                       "client_p50": pct(client_ms, 0.5), "client_p95": pct(client_ms, 0.95)},
        "input_tokens_total": sum((r.get("usage") or {}).get("input_tokens", 0) for r in drex.values()),
        "per_type": {k: summarise_type(k, v) for k, v in sorted(per_type.items())},
        "per_source_counts": {k: dict(v) for k, v in sorted(per_source.items())},
        "score_semantics": score_semantics(rows, {k: v for k, v in drex.items() if ok(v)}),
        "notes": [
            "Teacher agreement is not gold agreement; quadrants and gold accuracy are reported separately.",
            "Jev probabilities are saved 2-decimal values; NLL uses a 1e-4 floor on both teachers.",
            "Jev scores come from earlier batched per-state calls; Drex is queried one question per request.",
        ],
    }
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"per_type_n": {k: v["n"] for k, v in summary["per_type"].items()},
                      "errors": summary["n_request_errors"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--corpus", required=True)
    s.add_argument("--heldout", default=HELDOUT_PATH)
    s.add_argument("--out", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--choice", type=int, default=DEFAULT_QUOTAS["choice"])
    s.add_argument("--noul", type=int, default=DEFAULT_QUOTAS["noul"])
    s.add_argument("--score", type=int, default=DEFAULT_QUOTAS["score"])
    s.set_defaults(func=cmd_sample)
    q = sub.add_parser("query")
    q.add_argument("--sample", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--stratified-limit", action="store_true", help="with --limit, take rows round-robin over types")
    q.add_argument("--concurrency", type=int, default=2)
    q.add_argument("--timeout", type=float, default=120.0)
    q.add_argument("--retries", type=int, default=2)
    q.add_argument("--no-order", action="store_true", help="skip the reversed-order choice variant")
    q.set_defaults(func=cmd_query)
    a = sub.add_parser("analyze")
    a.add_argument("--sample", required=True)
    a.add_argument("--responses", required=True)
    a.add_argument("--out", required=True)
    a.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
