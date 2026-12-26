"""Build and generate public-seed scenarios with resumable, nonoverlapping batches.

    python -m data.v3.seeds.run build --out DIR --namespace PS001 --round PS001 \
      --reserve-ledger LEDGER --exclude-seeds OLD/seeds.jsonl --exclude-prompts OLD/prompts.jsonl
    python -m data.v3.seeds.run generate --dir DIR --models ergo,nemochonk-nano \
      --shared-rate-file RATE.json --max-attempts 3

``generations.jsonl`` is an append-only attempt ledger.  Exact-gold prompts are
never requested again; other prompts resume until ``--max-attempts`` is reached.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any

from . import adapters as A
from .derive import derive, summarize
from .schema import validate_question, validate_seed

TASK_MIX = {"choice": 0.45, "noul": 0.30, "score": 0.25}
RETRYABLE = {"http_408", "http_425", "http_429", "http_500", "http_502", "http_503", "http_504", "http_521", "network", "timeout"}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _deny_hit(text: str, deny: list[str]) -> str | None:
    low = text.lower()
    for family in deny:
        if family.lower() in low:
            return family
    return None


def prompt_digest(question: dict[str, Any]) -> str:
    return hashlib.sha256(question["state"].encode()).hexdigest()


def seed_identity(source_name: str, label: str, attrs: dict[str, Any]) -> str:
    payload = json.dumps([source_name, label, attrs], sort_keys=True, ensure_ascii=False)
    return "record:" + hashlib.sha256(payload.encode()).hexdigest()


def _seed_excluded(seed: dict[str, Any], excluded: set[str]) -> bool:
    identity = seed_identity(seed["source_name"], seed["label"], seed["attrs"])
    return seed["seed_id"] in excluded or identity in excluded


def prompts_sha256(questions: list[dict[str, Any]]) -> str:
    ids = "\n".join(sorted(q["prompt_id"] for q in questions))
    return hashlib.sha256(ids.encode()).hexdigest()


def load_exclusions(seed_paths: list[str], prompt_paths: list[str]) -> tuple[set[str], set[str], str]:
    seed_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    for name in seed_paths:
        for row in _read_jsonl(Path(name)):
            if row.get("seed_id"):
                seed_ids.add(row["seed_id"])
            if row.get("source_name") and row.get("label") and row.get("attrs"):
                seed_ids.add(seed_identity(row["source_name"], row["label"], row["attrs"]))
    for name in prompt_paths:
        for row in _read_jsonl(Path(name)):
            if row.get("state"):
                prompt_hashes.add(prompt_digest(row))
            if row.get("provenance", {}).get("seed_id"):
                seed_ids.add(row["provenance"]["seed_id"])
            for record in row.get("records", []):
                if row.get("source_name") and record.get("label") and record.get("attrs"):
                    seed_ids.add(seed_identity(row["source_name"], record["label"], record["attrs"]))
    digest = hashlib.sha256(json.dumps({"seeds": sorted(seed_ids), "prompts": sorted(prompt_hashes)},
                                      sort_keys=True).encode()).hexdigest()
    return seed_ids, prompt_hashes, digest


def _fetch_seeds(a: argparse.Namespace) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    if a.seeds:
        seeds += _read_jsonl(Path(a.seeds))
    if a.wikidata_file:
        payload = json.loads(Path(a.wikidata_file).read_text())
        path = Path(a.wikidata_file)
        seeds += A.wikidata_from_payload(payload, "https://query.wikidata.org/sparql",
                                         a.retrieved_at, a.wikidata or 60,
                                         source_revision="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    elif a.wikidata:
        seeds += A.fetch_wikidata(a.wikidata)
    if a.pypi_file:
        payloads = json.loads(Path(a.pypi_file).read_text())
        seeds += A.pypi_from_payloads([v for v in payloads.values() if isinstance(v, dict) and "info" in v],
                                      a.retrieved_at)
    elif a.pypi:
        seeds += A.fetch_pypi([x.strip() for x in a.pypi.split(",") if x.strip()])
    if a.github_openapi:
        path = Path(a.github_openapi)
        spec = json.loads(path.read_text())
        licence = (spec.get("info", {}).get("license", {}).get("name") or "").upper()
        if licence != "MIT":
            raise SystemExit(f"github openapi licence is {licence!r}, expected MIT")
        if not a.github_license:
            raise SystemExit("--github-license is required with --github-openapi")
        licence_text = Path(a.github_license).read_text()
        if "MIT License" not in licence_text or "Permission is hereby granted" not in licence_text:
            raise SystemExit("github licence evidence is not the MIT licence")
        licence_revision = "sha256:" + hashlib.sha256(licence_text.encode()).hexdigest()
        seeds += A.openapi_operation_seeds(
            spec, source_name="github_openapi", source_url="https://github.com/github/rest-api-description",
            source_revision="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() + ";license=" + licence_revision,
            license_id="MIT",
            license_evidence_url="https://github.com/github/rest-api-description/blob/main/LICENSE",
            retrieved_at=a.retrieved_at, limit=a.openapi_limit)
    if a.k8s_openapi:
        path = Path(a.k8s_openapi)
        spec = json.loads(path.read_text())
        if not a.k8s_license:
            raise SystemExit("--k8s-license is required with --k8s-openapi")
        seeds += A.kubernetes_definition_seeds(
            spec, source_url="https://github.com/kubernetes/kubernetes/tree/master/api/openapi-spec",
            source_revision="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
            license_evidence_url="https://github.com/kubernetes/kubernetes/blob/master/LICENSE",
            license_text=Path(a.k8s_license).read_text(),
            retrieved_at=a.retrieved_at, limit=a.openapi_limit)
    unique = {s["seed_id"]: s for s in seeds}
    return [unique[k] for k in sorted(unique)]


def cmd_build(a: argparse.Namespace) -> int:
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing batch directory: {out}")
    if a.reserve_ledger and (not a.round or not a.namespace):
        raise SystemExit("--reserve-ledger requires --round and --namespace")
    if not a.namespace:
        raise SystemExit("--namespace is required so prompt IDs cannot collide across batches")
    from data.generator_allowlist import require_allowed_generator
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    for model in models:
        require_allowed_generator(model)

    excluded_seeds, excluded_prompts, exclusions_sha256 = load_exclusions(a.exclude_seeds, a.exclude_prompts)
    seeds = [s for s in _fetch_seeds(a) if not _seed_excluded(s, excluded_seeds)]
    bad = [(s.get("seed_id"), validate_seed(s)) for s in seeds]
    bad = [(sid, errs) for sid, errs in bad if errs]
    if bad:
        raise SystemExit(f"seed validation failed for {len(bad)} records: {bad[:3]}")
    deny = json.loads(Path(a.denylist).read_text()) if a.denylist else []
    seeds = [s for s in seeds if not _deny_hit(s["source_name"], deny) and not _deny_hit(s["family"], deny)]
    if a.task_counts:
        per_task = {part.split("=", 1)[0]: int(part.split("=", 1)[1]) for part in a.task_counts.split(",")}
        if set(per_task) != set(TASK_MIX) or any(v < 0 for v in per_task.values()):
            raise SystemExit("--task-counts requires non-negative choice,noul,score counts")
    else:
        per_task = {t: int(round(a.prompts * w)) for t, w in TASK_MIX.items()}
    questions = derive(seeds, per_task, seed=a.seed, max_template_share=a.max_template_share,
                       hide_table_sources={x.strip() for x in a.knowledge_sources.split(",") if x.strip()},
                       namespace=a.namespace)
    def contributor_excluded(question):
        contributors = question["provenance"].get("contributors") or [question["provenance"]]
        for contributor in contributors:
            label = contributor.get("label")
            record = next((row for row in question["records"] if row["label"] == label), None)
            if record is None:
                return True
            if _seed_excluded({"seed_id": contributor["seed_id"], "source_name": contributor["source_name"],
                               "label": label, "attrs": record["attrs"]}, excluded_seeds):
                return True
        return False
    questions = [q for q in questions if prompt_digest(q) not in excluded_prompts and not contributor_excluded(q)]
    if not questions:
        raise SystemExit("no nonoverlapping questions remain after exclusions")
    qbad = [(q.get("prompt_id"), validate_question(q)) for q in questions]
    qbad = [(pid, errs) for pid, errs in qbad if errs]
    if qbad:
        raise SystemExit(f"question validation failed for {len(qbad)}: {qbad[:3]}")
    for option in ("recipe", "protected_dir", "protected_manifest", "protected_row_hashes"):
        if not getattr(a, option):
            raise SystemExit(f"--{option.replace('_', '-')} is required; unprotected builds are refused")
    if not a.protected_file:
        raise SystemExit("at least one --protected-file is required")
    initial_states = {prompt_digest(q) for q in questions}
    from .screen import screen_questions
    previous_questions = [q for name in a.exclude_prompts for q in _read_jsonl(Path(name))]
    screen_seed_ids = {c["seed_id"] for q in questions for c in q["provenance"].get("contributors", [q["provenance"]])}
    screen_seeds = [seed for seed in seeds if seed["seed_id"] in screen_seed_ids]
    questions, rejected, screen_report = screen_questions(
        questions, screen_seeds, recipe_path=a.recipe, protected_dir=a.protected_dir,
        protected_manifest=a.protected_manifest, protected_row_hashes=a.protected_row_hashes,
        protected_files=a.protected_file, previous_questions=previous_questions)
    expected = sum(per_task.values())
    initial_screen = screen_report
    if len(questions) != expected:
        # Preserve the legacy derive/screen path unless it has a strict
        # shortfall. Refills use a different deterministic seed and are emitted
        # only after the same protected/lineage/dedup screen and final caps.
        deficit = {task: per_task[task] - sum(q["task"] == task for q in questions)
                   for task in TASK_MIX}
        hidden = {x.strip() for x in a.knowledge_sources.split(",") if x.strip()}
        candidates = derive(seeds, per_task, seed=a.seed + 1_000_003, max_template_share=1.0,
                            hide_table_sources=hidden, namespace=a.namespace)
        candidates = [q for q in candidates if deficit.get(q["task"], 0) > 0
                      and prompt_digest(q) not in excluded_prompts | initial_states
                      and not contributor_excluded(q)]
        for index, question in enumerate(candidates, start=expected):
            question["prompt_id"] = f"{a.namespace}:{question['task']}:{index:05d}"
        qbad = [(q.get("prompt_id"), validate_question(q)) for q in candidates]
        qbad = [(pid, errs) for pid, errs in qbad if errs]
        if qbad:
            raise SystemExit(f"refill question validation failed for {len(qbad)}: {qbad[:3]}")
        if candidates:
            refill_seed_ids = {c["seed_id"] for q in candidates
                               for c in q["provenance"].get("contributors", [q["provenance"]])}
            refill_seeds = [seed for seed in seeds if seed["seed_id"] in refill_seed_ids]
            refill_kept, refill_rejected, refill_report = screen_questions(
                candidates, refill_seeds, recipe_path=a.recipe, protected_dir=a.protected_dir,
                protected_manifest=a.protected_manifest, protected_row_hashes=a.protected_row_hashes,
                protected_files=a.protected_file, previous_questions=previous_questions + questions)
            rejected.extend(refill_rejected)
            template_counts = Counter(q["template_id"] for q in questions)
            cap_rejected = 0
            selected_refill = 0
            for question in refill_kept:
                task = question["task"]
                if deficit.get(task, 0) <= 0:
                    continue
                cap = max(1, int(a.max_template_share * per_task[task]))
                if template_counts[question["template_id"]] >= cap:
                    rejected.append({"prompt_id": question["prompt_id"], "reason": "template_cap_refill"})
                    cap_rejected += 1
                    continue
                questions.append(question)
                template_counts[question["template_id"]] += 1
                deficit[task] -= 1
                selected_refill += 1
            refill_report["kept"] -= cap_rejected
            refill_report["rejected"] += cap_rejected
            reasons = Counter(refill_report.get("rejection_reasons", {}))
            if cap_rejected:
                reasons["template_cap_refill"] += cap_rejected
            refill_report["rejection_reasons"] = dict(reasons)
            refill_report["selected"] = selected_refill
            refill_report["not_selected"] = refill_report["kept"] - selected_refill
            screen_report = {
                **initial_screen,
                "input": initial_screen["input"] + refill_report["input"],
                "kept": initial_screen["kept"] + refill_report["kept"],
                "rejected": initial_screen["rejected"] + refill_report["rejected"],
                "rejection_reasons": dict(Counter(initial_screen.get("rejection_reasons", {}))
                                          + Counter(refill_report["rejection_reasons"])),
                "selected": len(questions),
                "not_selected": refill_report["not_selected"],
                "refill": refill_report,
            }
    if len(questions) != expected or any(sum(q["task"] == task for q in questions) != per_task[task]
                                        for task in TASK_MIX):
        failure = {"round": a.round, "namespace": a.namespace, "seed": a.seed,
                   "expected": expected, "kept": len(questions), "rejected": len(rejected),
                   "per_task": per_task, "summary": summarize(questions), "screen": screen_report,
                   "rejections": rejected}
        _atomic_json(Path(str(out) + ".failed.json"), failure)
        raise SystemExit(f"strict shortfall after screening: kept {len(questions)}/{expected}; see {out}.failed.json")
    used_ids = {c["seed_id"] for q in questions for c in q["provenance"].get("contributors", [q["provenance"]])}
    used_seeds = [seed for seed in seeds if seed["seed_id"] in used_ids]
    prompt_hash = prompts_sha256(questions)
    reservation = None
    if a.reserve_ledger:
        from data.v3.shared_ledger import ReservationLedger
        reservation = ReservationLedger(a.reserve_ledger).reserve(
            round=a.round, prefix=a.namespace, prompt_ids_sha256=prompt_hash, models=models,
            owner=a.owner, prompts=len(questions), shards=1, exclusions_sha256=exclusions_sha256)
    out.mkdir(parents=True)
    _write_jsonl(out / "seeds.jsonl", used_seeds)
    _write_jsonl(out / "prompts.jsonl", questions)
    _write_jsonl(out / "rejections.jsonl", rejected)
    report = {"round": a.round, "namespace": a.namespace, "prompts": len(questions), "seeds": len(used_seeds),
              "available_seeds": len(seeds),
              "prompt_ids_sha256": prompt_hash, "exclusions_sha256": exclusions_sha256,
              "excluded_seeds": len(excluded_seeds), "excluded_prompts": len(excluded_prompts),
              "models": models, "reservation": reservation, "per_task_requested": per_task,
              "screen": screen_report, "summary": summarize(questions), "seed_pool_sha256": hashlib.sha256(
                  "".join(sorted(s["seed_id"] for s in seeds)).encode()).hexdigest()}
    _atomic_json(out / "build_report.json", report)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def build_chat_prompt(question: dict[str, Any]) -> str:
    return question["state"]


def _parse_answer(content: str) -> Any:
    """Accept exactly one JSON object with one answer key; prose is not an answer."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {"answer"}:
        raise ValueError("answer must be one JSON object with only the answer key")
    return obj["answer"]


def check_gold(question: dict[str, Any], answer: Any) -> bool:
    import math
    gold = question["gold"]
    if gold["kind"] != "program_gold":
        return False
    value, check = gold["value"], gold.get("check")
    if check == "exact_bool_match":
        return type(answer) is bool and answer is value
    if check == "exact_float_match":
        return (type(answer) in (int, float) and math.isfinite(float(answer))
                and round(float(answer), 4) == round(float(value), 4))
    if check == "exact_count_match":
        return type(answer) is int and answer == value
    if check == "exact_percent_match":
        return (type(answer) in (int, float) and math.isfinite(float(answer))
                and round(float(answer), 2) == round(float(value), 2))
    if check == "exact_label_match":
        return type(answer) is str and answer == value
    return False


def _latest_attempts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        pid = row["prompt_id"]
        if pid not in latest or (row.get("exact_gold") and not latest[pid].get("exact_gold")) \
                or (bool(row.get("exact_gold")) == bool(latest[pid].get("exact_gold"))
                    and int(row.get("attempt", 0)) >= int(latest[pid].get("attempt", 0))):
            latest[pid] = row
    return latest


async def _run(a: argparse.Namespace) -> int:
    from data.generator_allowlist import require_allowed_generator
    from data.v3.gateway import TunnelTransport

    directory = Path(a.dir)
    questions = _read_jsonl(directory / "prompts.jsonl")
    by_id = {q["prompt_id"]: q for q in questions}
    ledger_path = directory / "generations.jsonl"
    previous = _read_jsonl(ledger_path) if ledger_path.exists() else []
    latest = _latest_attempts(previous)
    exact_ids = {pid for pid, row in latest.items() if row.get("exact_gold")}
    attempts = Counter(row["prompt_id"] for row in previous)
    pending = [q for q in questions if q["prompt_id"] not in exact_ids
               and attempts[q["prompt_id"]] < a.max_attempts]
    if a.only_failures:
        pending = [q for q in pending if q["prompt_id"] in latest]
    if a.n and a.n < len(pending):
        pending = pending[: a.n]
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set")
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    for model in models:
        require_allowed_generator(model)
    from .router import ProviderRouter
    router = ProviderRouter(a.provider_state, models, failure_threshold=a.circuit_threshold,
                            cooldown_s=a.circuit_cooldown) if a.provider_state else None
    gate = None
    if a.shared_rate_file:
        from data.v3.shared_limit import SharedRateLimiter
        gate = SharedRateLimiter(a.shared_rate_file, a.shared_rate_per_s, a.shared_rate_burst).acquire
    transport = TunnelTransport()
    url = "https://rosetta.service.oaklight.top/v1/chat/completions"

    def post(body: bytes) -> dict[str, Any]:
        response = transport.post(url, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                                  body, a.timeout)
        if response.status != 200:
            raise urllib.error.HTTPError(url, response.status, "gateway", {}, None)
        return json.loads(response.body)

    semaphore = asyncio.Semaphore(a.rate)
    write_lock = asyncio.Lock()
    new_records: list[dict[str, Any]] = []
    started_all = time.monotonic()
    previous_started = min((float(row.get("started_monotonic", started_all)) for row in previous), default=started_all)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    async def one(index: int, question: dict[str, Any]) -> None:
        pid = question["prompt_id"]
        attempt = attempts[pid] + 1
        rng = random.Random(f"{pid}:{attempt}")
        status, answer, content = "network", None, ""
        tried: list[str] = []
        http_log: list[dict[str, Any]] = []
        latency = 0.0
        for retry in range(a.retries + 1):
            model = router.choose(index + retry) if router is not None else models[(index + retry) % len(models)]
            tried.append(model)
            payload: dict[str, Any] = {"model": model, "temperature": 0.0, "max_tokens": a.max_tokens,
                                       "messages": [{"role": "user", "content": build_chat_prompt(question)}]}
            if a.reasoning_effort:
                payload["reasoning_effort"] = a.reasoning_effort
            body = json.dumps(payload).encode()
            async with semaphore:
                if gate is not None:
                    await gate()
                started = time.monotonic()
                try:
                    response = await asyncio.wait_for(
                        asyncio.get_running_loop().run_in_executor(None, post, body), a.timeout + 5)
                    content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    status = "ok"
                except urllib.error.HTTPError as exc:
                    status = f"http_{exc.code}"
                except asyncio.TimeoutError:
                    status = "timeout"
                except Exception as exc:
                    status = "network"
                latency += time.monotonic() - started
            http_log.append({"retry": retry, "model": model, "status": status})
            if status == "ok":
                break
            if status not in RETRYABLE or retry == a.retries:
                break
            await asyncio.sleep(min(30.0, 2 ** retry) * (0.5 + rng.random()))
        if router is not None:
            router.record(tried[-1], status)
        exact = False
        if status == "ok":
            try:
                answer = _parse_answer(content)
                exact = check_gold(question, answer)
            except Exception:
                status = "parse_error"
        record = {"prompt_id": pid, "attempt": attempt, "task": question["task"], "model": tried[-1],
                  "started_monotonic": started_all,
                  "models_tried": tried, "template_id": question["template_id"],
                  "source_name": question["source_name"], "status": status, "exact_gold": exact,
                  "answer": answer, "latency_s": round(latency, 3), "gold": question["gold"]["value"],
                  "http_attempts": http_log, "prompt_sha256": prompt_digest(question),
                  "provenance": question["provenance"], "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        async with write_lock:
            with ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            new_records.append(record)

    await asyncio.gather(*(one(i, q) for i, q in enumerate(pending)))
    elapsed = time.monotonic() - started_all
    all_rows = previous + new_records
    latest = _latest_attempts(all_rows)
    attempted = [row for row in latest.values() if row["prompt_id"] in by_id]
    exact_rows = [row for row in attempted if row.get("exact_gold")]
    final_exact = {pid for pid, row in latest.items() if row.get("exact_gold")}
    total_attempts = Counter(row["prompt_id"] for row in all_rows)
    ok_rows = [row for row in all_rows if row["status"] == "ok"]
    latencies = sorted(row["latency_s"] for row in ok_rows)
    by_model = {}
    for model in sorted({row["model"] for row in all_rows}):
        rows = [row for row in all_rows if row["model"] == model]
        model_lat = sorted(row["latency_s"] for row in rows if row["status"] == "ok")
        by_model[model] = {
            "attempts": len(rows), "ok": sum(row["status"] == "ok" for row in rows),
            "exact_attempts": sum(bool(row.get("exact_gold")) for row in rows),
            "errors": dict(Counter(row["status"] for row in rows if row["status"] != "ok")),
            "latency_p50_s": round(statistics.median(model_lat), 3) if model_lat else None,
        }
    report = {
        "prompt_total": len(questions), "attempted_prompts": len(attempted), "exact_gold": len(exact_rows),
        "exact_yield": round(len(exact_rows) / max(1, len(questions)), 4),
        "pending_after_run": sum(1 for q in questions if q["prompt_id"] not in final_exact
                                 and total_attempts[q["prompt_id"]] < a.max_attempts),
        "attempts_this_run": len(new_records), "elapsed_s": round(elapsed, 1),
        "requests_per_min": round(len(new_records) / elapsed * 60, 1) if elapsed and new_records else 0.0,
        "accepted_per_min": round(sum(bool(r.get("exact_gold")) for r in new_records) / elapsed * 60, 1)
                             if elapsed and new_records else 0.0,
        "cumulative_elapsed_s": round(time.monotonic() - previous_started, 1),
        "cumulative_requests_per_min": round(len(all_rows) / max(1e-9, time.monotonic() - previous_started) * 60, 1),
        "cumulative_accepted_per_min": round(sum(bool(r.get("exact_gold")) for r in all_rows) /
                                             max(1e-9, time.monotonic() - previous_started) * 60, 1),
        "errors_this_run": dict(Counter(r["status"] for r in new_records if r["status"] != "ok")),
        "by_model": by_model, "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_s": round(latencies[max(0, int(0.95 * len(latencies)) - 1)], 3) if latencies else None,
        "by_task": {task: {"n": sum(row["task"] == task for row in attempted),
                           "exact": sum(bool(row.get("exact_gold")) for row in attempted if row["task"] == task)}
                    for task in sorted({row["task"] for row in attempted})},
        "by_source": {source: {"n": sum(row["source_name"] == source for row in attempted),
                               "exact": sum(bool(row.get("exact_gold")) for row in attempted
                                            if row["source_name"] == source)}
                      for source in sorted({row["source_name"] for row in attempted})},
    }
    _atomic_json(directory / "generation_report.json", report)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m data.v3.seeds.run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("build")
    build.add_argument("--out", required=True)
    build.add_argument("--namespace", required=True)
    build.add_argument("--round", default="")
    build.add_argument("--reserve-ledger")
    build.add_argument("--owner", default="krino-seed-producer")
    build.add_argument("--models", default="ergo,nemochonk-nano")
    build.add_argument("--exclude-seeds", action="append", default=[])
    build.add_argument("--exclude-prompts", action="append", default=[])
    build.add_argument("--seeds", help="existing seed JSONL")
    build.add_argument("--wikidata", type=int, default=0)
    build.add_argument("--wikidata-file", help="saved SPARQL JSON; avoids repeating the download")
    build.add_argument("--pypi", default="")
    build.add_argument("--pypi-file", help="saved PyPI JSON mapping; avoids repeating downloads")
    build.add_argument("--github-openapi")
    build.add_argument("--github-license")
    build.add_argument("--k8s-openapi")
    build.add_argument("--k8s-license")
    build.add_argument("--openapi-limit", type=int, default=400)
    build.add_argument("--denylist")
    build.add_argument("--prompts", type=int, default=180)
    build.add_argument("--task-counts", help="explicit choice=N,noul=N,score=N allocation")
    build.add_argument("--seed", type=int, default=20261224)
    build.add_argument("--max-template-share", type=float, default=0.30)
    build.add_argument("--retrieved-at", default="2026-12-24T00:00:00Z")
    build.add_argument("--knowledge-sources", default="")
    build.add_argument("--recipe")
    build.add_argument("--protected-dir")
    build.add_argument("--protected-manifest")
    build.add_argument("--protected-row-hashes")
    build.add_argument("--protected-file", action="append", default=[])
    generate = sub.add_parser("generate")
    generate.add_argument("--dir", required=True)
    generate.add_argument("--models", default="ergo,nemochonk-nano")
    generate.add_argument("--n", type=int, default=0)
    generate.add_argument("--rate", type=int, default=12)
    generate.add_argument("--timeout", type=float, default=150.0)
    generate.add_argument("--max-tokens", type=int, default=1024)
    generate.add_argument("--max-attempts", type=int, default=3)
    generate.add_argument("--retries", type=int, default=2)
    generate.add_argument("--only-failures", action="store_true")
    generate.add_argument("--reasoning-effort")
    generate.add_argument("--shared-rate-file")
    generate.add_argument("--shared-rate-per-s", type=float, default=18.0)
    generate.add_argument("--shared-rate-burst", type=float)
    generate.add_argument("--provider-state", help="persistent provider router/circuit-breaker state")
    generate.add_argument("--circuit-threshold", type=int, default=5)
    generate.add_argument("--circuit-cooldown", type=float, default=60.0)
    args = parser.parse_args(argv)
    return cmd_build(args) if args.cmd == "build" else asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
