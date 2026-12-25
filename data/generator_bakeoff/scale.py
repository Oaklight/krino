"""High-concurrency, shard-safe generation runner for the V3 stage.

Why a separate runner.  ``data.v3.gen_stage.generate`` runs at a fixed small concurrency,
and the shared ``GatewayClient`` caps each model at 2 requests and blocks a model for the
rest of the process after 6 consecutive failures.  At 16-64 workers a short burst of 429s
would trip that breaker for good.  This module changes only the transport and scheduling.
Prompt text, ledger keys (``gen|pid|model``, ``repair|...``, ``solve|pid|model|solver``),
verification and every downstream gate are the production ones, so a ledger written here
replays in the existing ``finalize`` step and an older ledger replays here.

Safety properties
-----------------
* **Single writer per ledger.**  ``SafeStore`` takes an exclusive ``flock`` on
  ``<ledger>.lock`` and refuses to start if another process holds it.  Each shard has its
  own directory and ledger, so shards never share a write.
* **Append-safe.**  Each record is one ``os.write`` of a complete line on an ``O_APPEND``
  descriptor.  A partial last line (a killed process) is cut off at start-up and kept in
  a ``.partial-*`` file; an unparsable line elsewhere is a hard error, never skipped.
* **Idempotent.**  Calls are keyed; a key with an ``ok`` record is replayed, never re-sent.
* **Deterministic shards.**  ``shard_of(prompt_id, n)`` is a sha256 hash, so the partition
  is the same on every host and run, disjoint and complete.
* **Bounded.**  A queue of ``2 x workers`` prompts feeds a fixed worker pool; each request
  has a timeout; retries use exponential backoff with jitter; only 429, 5xx and network
  errors are retried.  A 401/403 stops the run.
* **Backpressure.**  Per model, an AIMD limiter starts low, adds one slot per window of
  healthy successes, halves on 429/5xx/timeout, and freezes while latency is inflated.
  The breaker opens for a cool-down and re-closes; a model is declared unavailable only
  after repeated failed cool-downs.

Status is written atomically to ``status.json`` every few seconds, with a time series in
``samples.jsonl``: requests per second, gold-verified items per minute, errors and
latency by model.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import os
import random
import shutil
import statistics
import tempfile
import time
import urllib.error
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from data.generator_allowlist import require_allowed_generator

from . import prompts as P
from . import verify as V
from .client import CallResult
from .run import (
    Budget,
    CallStore,
    _call,
    atomic_write_bytes,
    final_generation,
    needs_repair,
)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
FATAL_STATUS = {401, 403}


def shard_of(prompt_id: str, n_shards: int) -> int:
    """Deterministic shard index for a prompt id."""
    return int.from_bytes(hashlib.sha256(prompt_id.encode()).digest()[:8], "big") % n_shards


def split_shards(prompts: list[dict[str, Any]], n_shards: int) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for p in prompts:
        out[shard_of(p["prompt_id"], n_shards)].append(p)
    return out


# ------------------------------------------------------------------------------ ledger


class LedgerLocked(RuntimeError):
    pass


class SafeStore(CallStore):
    """``CallStore`` with a single-writer lock, atomic appends and tail repair."""

    def __init__(self, path: Path, *, repair_tail: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self._lock_fd)
            raise LedgerLocked(f"another process holds {path.name}.lock") from exc
        os.ftruncate(self._lock_fd, 0)
        os.write(self._lock_fd, f"{os.getpid()}\n".encode())
        try:
            self.repaired_bytes = self._repair_tail(path) if repair_tail else 0
            super().__init__(path)  # parses every line; a bad middle line raises
            self._fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            self.n_written = 0
        except Exception:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            raise

    @staticmethod
    def _repair_tail(path: Path) -> int:
        if not path.exists() or path.stat().st_size == 0:
            return 0
        data = path.read_bytes()
        if data.endswith(b"\n"):
            return 0
        cut = data.rfind(b"\n") + 1
        Path(f"{path}.partial-{int(time.time())}").write_bytes(data[cut:])
        with open(path, "r+b") as f:
            f.truncate(cut)
        return len(data) - cut

    def backfill_legacy_record(self, key: str, updated: dict[str, Any]) -> dict[str, Any]:
        """Reopen the append descriptor after atomically replacing the ledger."""
        result = super().backfill_legacy_record(key, updated)
        os.close(self._fd)
        self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        return result

    def put(self, rec: dict[str, Any]) -> None:
        self.records[rec["key"]] = rec
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode()
        view, off = memoryview(line), 0
        while off < len(line):  # one logical record; a short write is finished immediately
            off += os.write(self._fd, view[off:])
        self.n_written += 1

    def close(self) -> None:
        os.close(self._fd)
        fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        os.close(self._lock_fd)


# ----------------------------------------------------------------------------- limiter


class ModelLimiter:
    """AIMD concurrency limit for one model, plus a cool-down circuit breaker."""

    def __init__(self, initial: int, minimum: int, maximum: int, *, cooldown_s: float, trip_after: int, dead_after_trips: int,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = float(initial)
        self.min, self.max = minimum, maximum
        self.inflight = 0
        self._cond = asyncio.Condition()
        self._ok_since_change = 0
        self._last_cut = -1e9
        self._clock = clock
        self.latencies: deque[float] = deque(maxlen=20)
        self.baseline: float | None = None
        self.cooldown_s, self.trip_after, self.dead_after_trips = cooldown_s, trip_after, dead_after_trips
        self.consec_fail = 0
        self.open_until = 0.0
        self.trips = 0
        self.dead = False
        self.cuts = 0
        self.peak = int(initial)

    def _inflated(self) -> bool:
        if self.baseline is None or len(self.latencies) < 10:
            return False
        return statistics.median(self.latencies) > 2.5 * self.baseline

    async def acquire(self) -> bool:
        """Take a slot.  Returns ``False`` (no slot taken) once the model is declared unavailable."""
        async with self._cond:
            while True:
                wait = self.open_until - self._clock()
                if self.dead:
                    return False
                if wait > 0:
                    self._cond.release()
                    try:
                        await asyncio.sleep(min(wait, 1.0))
                    finally:
                        await self._cond.acquire()
                    continue
                if self.inflight < int(self.limit):
                    self.inflight += 1
                    self.peak = max(self.peak, self.inflight)
                    return True
                await self._cond.wait()

    async def release(self, *, ok: bool, backpressure: bool, latency_s: float) -> None:
        async with self._cond:
            self.inflight -= 1
            if ok:
                self.consec_fail = 0
                self.latencies.append(latency_s)
                if self.baseline is None and len(self.latencies) >= 20:
                    self.baseline = statistics.median(self.latencies)
                self._ok_since_change += 1
                if self._ok_since_change >= max(8, int(self.limit)) and not self._inflated():
                    self.limit = min(self.max, self.limit + 1)
                    self._ok_since_change = 0
            elif backpressure:
                self.consec_fail += 1
                now = self._clock()
                if now - self._last_cut > 5.0:  # one cut per burst
                    self.limit = max(self.min, self.limit / 2)
                    self._last_cut = now
                    self._ok_since_change = 0
                    self.cuts += 1
                if self.consec_fail >= self.trip_after:
                    self.trips += 1
                    self.consec_fail = 0
                    self.open_until = now + self.cooldown_s * min(self.trips, 4)
                    if self.trips >= self.dead_after_trips:
                        self.dead = True
            self._cond.notify_all()

    def note_healthy_trip_reset(self) -> None:
        self.trips = 0


class Metrics:
    """Counters for the status file.  Plain data; no I/O."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.calls = Counter()
        self.errors: dict[str, Counter] = defaultdict(Counter)
        self.latency: dict[str, list[float]] = defaultdict(list)
        self.tokens: Counter = Counter()
        self.verified = 0
        self.prompts_done = 0
        self.prompts_failed = 0
        self.stamps: deque[float] = deque(maxlen=4000)
        self.verified_stamps: deque[float] = deque(maxlen=4000)
        self.retries = Counter()

    def request(self, model: str, status: str, latency: float) -> None:
        self.calls[(model, status)] += 1
        self.stamps.append(time.monotonic())
        if status == "200":
            self.latency[model].append(latency)
        else:
            self.errors[model][status] += 1

    def rate(self, stamps: deque[float], window: float) -> float:
        now = time.monotonic()
        n = sum(1 for t in stamps if now - t <= window)
        return n / min(window, max(1e-9, now - self.t0))


class ScaleClient:
    """Chat client over an injected ``post(body) -> dict`` with AIMD limits per model."""

    def __init__(self, post: Callable[[bytes], dict[str, Any]], *, workers: int, initial_per_model: int = 8, max_per_model: int = 64,
                 min_per_model: int = 2, timeout_s: float = 150.0, max_attempts: int = 4, cooldown_s: float = 20.0, trip_after: int = 8,
                 dead_after_trips: int = 5, metrics: Metrics | None = None, sleep: Callable[[float], Any] = asyncio.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 gate: Callable[[], Any] | None = None,
                 transport_limiter_owned: bool = False,
                 offline_transport: bool = False) -> None:
        if gate is None and not transport_limiter_owned and not offline_transport \
                and os.environ.get("KRINO_OFFLINE_FAKE_TRANSPORT") != "1":
            raise RuntimeError("ScaleClient requires a gate, transport_limiter_owned=True, or offline_transport=True")
        self._post = post
        self.workers = workers
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self._lim_args = dict(initial=initial_per_model, minimum=min_per_model, maximum=max_per_model, cooldown_s=cooldown_s,
                              trip_after=trip_after, dead_after_trips=dead_after_trips, clock=clock)
        self.limiters: dict[str, ModelLimiter] = {}
        self.metrics = metrics or Metrics()
        self._sleep = sleep
        self._gate = gate
        self.fatal: str | None = None
        self.blocked: set[str] = set()
        self._rng = random.Random(0)

    def limiter(self, model: str) -> ModelLimiter:
        if model not in self.limiters:
            self.limiters[model] = ModelLimiter(**self._lim_args)  # type: ignore[arg-type]
        return self.limiters[model]

    async def chat(self, model: str, prompt: str, *, max_tokens: int, temperature: float, extra: dict[str, Any] | None = None) -> CallResult:
        require_allowed_generator(model)
        lim = self.limiter(model)
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                           "max_tokens": max_tokens, **(extra or {})}).encode()
        loop = asyncio.get_running_loop()
        log: list[dict[str, Any]] = []
        for attempt in range(1, self.max_attempts + 1):
            if self.fatal:
                return CallResult(ok=False, error=self.fatal, attempts=attempt - 1, attempt_log=log)
            if not await lim.acquire():
                self.blocked.add(model)
                return CallResult(ok=False, error="unavailable", attempts=attempt - 1, attempt_log=log)
            t0 = time.monotonic()
            status, backpressure, result = "network", True, None
            try:
                # Hold the per-model slot first; consume shared capacity immediately before post.
                if self._gate is not None:
                    await self._gate()
                resp = await asyncio.wait_for(loop.run_in_executor(None, self._post, body), timeout=self.timeout_s + 5)
                choice = resp["choices"][0]
                usage = resp.get("usage") or {}
                det = usage.get("completion_tokens_details") or {}
                latency = time.monotonic() - t0
                status, backpressure = "200", False
                result = CallResult(ok=True, content=choice["message"].get("content") or "", finish_reason=choice.get("finish_reason"),
                                    prompt_tokens=int(usage.get("prompt_tokens", 0)), completion_tokens=int(usage.get("completion_tokens", 0)),
                                    reasoning_tokens=int(det.get("reasoning_tokens", 0)), latency_s=latency, attempts=attempt)
            except urllib.error.HTTPError as exc:
                status = f"http_{exc.code}"
                backpressure = exc.code in RETRYABLE_STATUS
                if exc.code in FATAL_STATUS:
                    self.fatal = status
            except asyncio.TimeoutError:
                status = "timeout"
            except (urllib.error.URLError, TimeoutError, OSError):
                status = "network"
            except (KeyError, IndexError, json.JSONDecodeError):
                status, backpressure = "bad_response", False
            latency = time.monotonic() - t0
            await lim.release(ok=status == "200", backpressure=backpressure, latency_s=latency)
            self.metrics.request(model, status.replace("http_", ""), latency)
            log.append({"attempt": attempt, "status": status, "latency_s": round(latency, 3)})
            if result is not None:
                if lim.trips:
                    lim.note_healthy_trip_reset()
                result.attempt_log = log
                return result
            if not backpressure or self.fatal:
                break
            self.metrics.retries[model] += 1
            await self._sleep(min(30.0, 2 ** attempt) * (0.5 + self._rng.random()))
        return CallResult(ok=False, error=log[-1]["status"], attempts=len(log), attempt_log=log)


# -------------------------------------------------------------------------------- runner


class Spec:
    """What the runner needs from the stage.  The V3 glue supplies the production ones."""

    def __init__(self, gen_text: Callable[[dict], str], gen_max_tokens: int, solve_max_tokens: int = 1500, backfill_legacy: bool = False) -> None:
        self.gen_text, self.gen_max_tokens, self.solve_max_tokens = gen_text, gen_max_tokens, solve_max_tokens
        self.backfill_legacy = backfill_legacy


async def process_prompt(p: dict[str, Any], client: ScaleClient, store: CallStore, budget: Budget, spec: Spec, m: Metrics) -> None:
    task, pid, model = p["task"], p["prompt_id"], p["generator"]
    require_allowed_generator(model)
    text = spec.gen_text(p)
    effort = p.get("generation_effort")
    gen = await _call(client, store, budget, key=f"gen|{pid}|{model}", phase="gen", task=task, prompt_id=pid, model=model, text=text,
                      max_tokens=spec.gen_max_tokens, temperature=0.7, extra={"reasoning_effort": effort} if effort else None, backfill_legacy=spec.backfill_legacy)
    if not gen.get("ok"):
        m.prompts_failed += 1
        return
    obj, _ = V.parse_json_object(gen["content"])
    reason = needs_repair(task, V.verify(task, p, obj))
    rep = None
    if reason:
        rep = await _call(client, store, budget, key=f"repair|{pid}|{model}", phase="repair", task=task, prompt_id=pid, model=model,
                          text=P.build_repair_prompt(text, gen["content"], reason), max_tokens=spec.gen_max_tokens, temperature=0.7,
                          extra={"reasoning_effort": effort} if effort else None, backfill_legacy=spec.backfill_legacy)
    _, verdict, _, _ = final_generation(task, p, gen, rep)
    if "family" in p:
        verdict["family"] = p["family"]
    if verdict["schema_ok"] and (task == "confounders" or verdict.get("check_ok")) and verdict.get("gold") is not None:
        solver = p["solver"]
        await _call(client, store, budget, key=f"solve|{pid}|{model}|{solver}", phase="solve", task=task, prompt_id=pid, model=solver,
                    text=P.build_solve_prompt(task, p["state"], verdict), max_tokens=spec.solve_max_tokens, temperature=0.0,
                    extra={"generator": model}, backfill_legacy=spec.backfill_legacy)
    if verdict.get("gold_verified"):
        m.verified += 1
        m.verified_stamps.append(time.monotonic())
    m.prompts_done += 1


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(round(q * (len(s) - 1))))], 3)


def snapshot(client: ScaleClient, m: Metrics, store: CallStore, total: int, shard: str) -> dict[str, Any]:
    elapsed = time.monotonic() - m.t0
    models = sorted(set(client.limiters) | set(m.latency))
    per_model = {}
    for name in models:
        lim = client.limiters.get(name)
        ok = sum(v for (mm, s), v in m.calls.items() if mm == name and s == "200")
        bad = sum(v for (mm, s), v in m.calls.items() if mm == name and s != "200")
        per_model[name] = {
            "requests_ok": ok, "requests_failed": bad, "errors_by_status": dict(m.errors.get(name, {})),
            "retries": m.retries.get(name, 0), "latency_p50_s": _pct(m.latency.get(name, []), 0.5), "latency_p95_s": _pct(m.latency.get(name, []), 0.95),
            "limit_now": None if lim is None else round(lim.limit, 1), "inflight": None if lim is None else lim.inflight,
            "peak_inflight": None if lim is None else lim.peak, "limit_cuts": None if lim is None else lim.cuts,
            "breaker_trips": None if lim is None else lim.trips, "unavailable": bool(lim and lim.dead),
        }
    return {
        "shard": shard, "pid": os.getpid(), "elapsed_s": round(elapsed, 1), "prompts_total": total, "prompts_done": m.prompts_done,
        "prompts_failed": m.prompts_failed, "gold_verified_items": m.verified,
        "gold_verified_per_min_overall": round(m.verified / max(elapsed, 1e-9) * 60, 2),
        "gold_verified_per_min_last60s": round(m.rate(m.verified_stamps, 60) * 60, 2),
        "requests_per_s_overall": round(sum(m.calls.values()) / max(elapsed, 1e-9), 3), "requests_per_s_last30s": round(m.rate(m.stamps, 30), 3),
        "requests_total": sum(m.calls.values()), "ledger_records_written": getattr(store, "n_written", None),
        "ledger_tail_bytes_repaired": getattr(store, "repaired_bytes", None), "fatal": client.fatal, "models": per_model,
    }


def _atomic_write(path: Path, text: str | bytes) -> None:
    data = text.encode() if isinstance(text, str) else text
    atomic_write_bytes(path, data)


async def run_shard(prompts: list[dict[str, Any]], out_dir: Path, client: ScaleClient, spec: Spec, *, shard: str = "0/1",
                    budget_tokens: int = 50_000_000, status_every_s: float = 5.0, log: Callable[[str], Any] = print) -> dict[str, Any]:
    """Process ``prompts`` through a bounded queue and a fixed worker pool."""
    store = SafeStore(out_dir / "calls.jsonl")
    try:
        budget = Budget(budget_tokens)
        m = client.metrics
        q: asyncio.Queue = asyncio.Queue(maxsize=2 * client.workers)
        stop = asyncio.Event()

        async def producer() -> None:
            for p in prompts:
                if client.fatal:
                    break
                await q.put(p)
            for _ in range(client.workers):
                await q.put(None)

        async def worker() -> None:
            while True:
                p = await q.get()
                if p is None:
                    return
                try:
                    await process_prompt(p, client, store, budget, spec, m)
                except Exception as exc:  # recorded, not swallowed: one bad prompt must not kill the shard
                    m.prompts_failed += 1
                    log(f"[{shard}] prompt {p['prompt_id']} failed: {type(exc).__name__}: {str(exc)[:120]}")

        async def reporter() -> None:
            while not stop.is_set():
                snap = snapshot(client, m, store, len(prompts), shard)
                _atomic_write(out_dir / "status.json", json.dumps(snap, indent=1, sort_keys=True))
                with open(out_dir / "samples.jsonl", "a") as f:
                    f.write(json.dumps({k: snap[k] for k in ("elapsed_s", "prompts_done", "gold_verified_items", "requests_per_s_last30s",
                                                              "gold_verified_per_min_last60s", "requests_total")}
                                       | {"limits": {k: v["limit_now"] for k, v in snap["models"].items()}}) + "\n")
                try:
                    await asyncio.wait_for(stop.wait(), timeout=status_every_s)
                except asyncio.TimeoutError:
                    pass

        rep = asyncio.create_task(reporter())
        await asyncio.gather(producer(), *(worker() for _ in range(client.workers)))
        stop.set()
        await rep
        final = snapshot(client, m, store, len(prompts), shard)
        _atomic_write(out_dir / "status.json", json.dumps({**final, "finished": True}, indent=1, sort_keys=True))
        return final
    finally:
        store.close()


def _record_request(prompt: dict[str, Any], record: dict[str, Any], records: dict[str, dict[str, Any]], spec: Spec) -> tuple[str, int, float, dict[str, Any] | None]:
    """Recompute the exact request for one cached generation, repair, or solve."""
    from .run import final_generation, needs_repair

    phase = record.get("phase")
    task = prompt["task"]
    model = prompt["generator"]
    effort = prompt.get("generation_effort")
    extra = {"reasoning_effort": effort} if effort else None
    generation = records.get(f"gen|{prompt['prompt_id']}|{model}")
    if phase == "gen":
        return spec.gen_text(prompt), spec.gen_max_tokens, 0.7, extra
    if not generation or not generation.get("ok"):
        raise ValueError(f"successful {phase} record lacks successful parent generation: {record['key']}")
    if phase == "repair":
        obj, _ = V.parse_json_object(generation.get("content", ""))
        reason = needs_repair(task, V.verify(task, prompt, obj))
        if not reason:
            raise ValueError(f"repair record exists but original generation needs no repair: {generation['key']}")
        return P.build_repair_prompt(spec.gen_text(prompt), generation.get("content", ""), reason), spec.gen_max_tokens, 0.7, extra
    if phase == "solve":
        repair = records.get(f"repair|{prompt['prompt_id']}|{model}")
        _, verdict, _, _ = final_generation(task, prompt, generation, repair)
        return P.build_solve_prompt(task, prompt["state"], verdict), spec.solve_max_tokens, 0.0, {"generator": model}
    raise ValueError(f"unknown ledger phase: {phase}")


def backfill_ledger_fingerprints(
    prompts: list[dict[str, Any]],
    ledger_files: list[Path],
    spec: Spec,
    evidence_path: Path,
    prompt_bytes: bytes,
    *,
    owner_decision_canonical_sha256: str,
    owner_decision_file_sha256: str,
    gateway_evidence: dict[str, Any],
) -> dict[str, Any]:
    """Atomically migrate a complete legacy ledger set under its writer lock.

    Existing evidence must match the old prompt and ledger bytes. Every
    successful record is recomputed before any replacement. Existing
    fingerprints must match; failed records are retained without migration.
    The evidence is rebound only after every ledger replacement succeeds.
    """
    from .run import compact_legacy_backfills, request_fingerprint

    if not ledger_files:
        raise ValueError("legacy backfill requires an existing ledger")
    if len(ledger_files) != 1:
        raise ValueError("legacy backfill requires one complete calls.jsonl file")
    ledger_path = ledger_files[0]
    evidence = json.loads(evidence_path.read_text())
    expected_owner = (owner_decision_canonical_sha256, owner_decision_file_sha256)
    actual_owner = (evidence.get("owner_decision_canonical_sha256"), evidence.get("owner_decision_file_sha256"))
    if actual_owner != expected_owner:
        raise ValueError("legacy backfill owner decision differs from generation evidence")
    if _gateway_content(evidence) != {k: v for k, v in gateway_evidence.items() if k != "path"}:
        raise ValueError("legacy backfill gateway evidence differs from generation evidence")
    prompt_bytes = normalize_jsonl_bytes(prompt_bytes, source="backfill prompts")
    parsed_prompts = [json.loads(line) for line in prompt_bytes.decode().splitlines()]
    if parsed_prompts != prompts:
        raise ValueError("legacy backfill prompt bytes do not match parsed prompts")
    if evidence.get("prompts_sha256") != hashlib.sha256(prompt_bytes).hexdigest():
        raise ValueError("legacy backfill prompt bytes differ from generation evidence")
    lock_path = Path(f"{ledger_path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(lock_fd)
        raise LedgerLocked(f"another process holds {ledger_path.name}.lock") from exc
    try:
        os.ftruncate(lock_fd, 0)
        os.write(lock_fd, f"{os.getpid()}\n".encode())
        old_ledger_bytes = ledger_path.read_bytes()
        if evidence.get("ledger_sha256") != hashlib.sha256(old_ledger_bytes).hexdigest():
            raise ValueError("legacy backfill ledger bytes differ from generation evidence")
        if not old_ledger_bytes.endswith(b"\n"):
            raise ValueError("legacy backfill refuses a partial ledger tail; repair it in a separate explicit resume")
        store = CallStore(ledger_path)
        by_id = {prompt["prompt_id"]: prompt for prompt in prompts}
        updates: dict[str, dict[str, Any]] = {}
        verified = 0
        for line in old_ledger_bytes.decode().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("ok"):
                continue
            prompt = by_id.get(record.get("prompt_id"))
            if prompt is None:
                raise ValueError(f"ledger prompt missing from plan: {record['key']}")
            text, max_tokens, temperature, extra = _record_request(prompt, record, store.records, spec)
            expected = request_fingerprint(
                text, max_tokens, temperature, extra,
                model=record.get("model"), phase=record.get("phase"),
            )
            if record.get("request_sha256") is None:
                updated = dict(record)
                updated["request_sha256"] = expected
                updated["fingerprint_provenance"] = "backfilled-from-current-request/v1"
                updates[record["key"]] = updated
            elif record.get("request_sha256") != expected:
                raise ValueError(f"ledger request fingerprint mismatch: {record['key']}")
            else:
                verified += 1
        if not updates:
            return {"checked": True, "backfilled": 0, "already_verified": verified,
                    "ledger_sha256": hashlib.sha256(old_ledger_bytes).hexdigest()}
        replacements = compact_legacy_backfills(ledger_files, updates)
        new_bytes = replacements[ledger_path]
        atomic_write_bytes(ledger_path, new_bytes)
        new_hash = hashlib.sha256(new_bytes).hexdigest()
        evidence["ledger_sha256"] = new_hash
        evidence["ledger_backfill"] = {
            "before_sha256": hashlib.sha256(old_ledger_bytes).hexdigest(),
            "after_sha256": new_hash,
            "records_backfilled": len(updates),
            "records_already_verified": verified,
        }
        atomic_write_bytes(evidence_path, (json.dumps(evidence, indent=2, sort_keys=True) + "\n").encode())
        return {"checked": True, "backfilled": len(updates), "already_verified": verified,
                "ledger_sha256": new_hash}
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


# ---------------------------------------------------------------------------- merge


def normalize_jsonl_bytes(data: bytes, *, source: str = "JSONL") -> bytes:
    """Validate object records and return LF-terminated bytes without joining lines."""
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise TypeError(f"{source} is not UTF-8") from exc
    records: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"{source} contains a non-object JSON record")
        records.append(line)
    if not records:
        raise ValueError(f"{source} contains no JSON records")
    return ("\n".join(records) + "\n").encode()


def _gateway_content(evidence: dict[str, Any]) -> dict[str, Any]:
    """Compare hosted listing content, not its operator-local path."""
    gateway = evidence.get("gateway_evidence")
    if not isinstance(gateway, dict):
        raise TypeError("shard evidence lacks gateway evidence")
    return {k: v for k, v in gateway.items() if k != "path"}


def merge_ledgers(
    shard_dirs: list[Path],
    out_dir: Path,
    *,
    policy_path: Path,
    gateway_path: Path,
) -> dict[str, int]:
    """Validate every shard, then atomically publish a complete merged artifact set."""
    from data.v3.admission import (
        canonical_decision_sha256,
        decision_record,
        require_pinned_decision,
        validate_gateway_evidence,
    )

    if not shard_dirs:
        raise ValueError("merge requires at least one shard")
    out_dir = out_dir.resolve()
    output_preexists = out_dir.exists()
    if output_preexists and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("merge output directory must be absent or empty")
    resolved_shards = [path.resolve() for path in shard_dirs]
    if len(set(resolved_shards)) != len(resolved_shards):
        raise ValueError("merge shard directories must be distinct")
    if any(out_dir == path or path in out_dir.parents for path in resolved_shards):
        raise ValueError("merge output directory cannot be inside a shard")

    policy_bytes = policy_path.read_bytes()
    policy = json.loads(policy_bytes)
    if policy != decision_record():
        raise ValueError("admission manifest does not match the pinned ALCF owner decision")
    require_pinned_decision(policy)
    gateway = validate_gateway_evidence(gateway_path)
    expected_gateway = {k: v for k, v in gateway.items() if k != "path"}
    expected_owner = (
        canonical_decision_sha256(policy),
        hashlib.sha256(policy_bytes).hexdigest(),
    )

    merged: dict[str, dict[str, Any]] = {}
    prompt_parts: list[bytes] = []
    shard_provenance: list[dict[str, Any]] = []
    first_evidence: dict[str, Any] | None = None
    for directory in resolved_shards:
        prompt_files = sorted(directory.glob("prompts*.jsonl"))
        evidence_path = directory / "generation_admission_evidence.json"
        ledger_path = directory / "calls.jsonl"
        if len(prompt_files) != 1:
            raise ValueError(f"shard must contain exactly one prompt file: {directory}")
        if not evidence_path.is_file() or not ledger_path.is_file():
            raise ValueError(f"shard lacks prompt, ledger, or admission evidence: {directory}")
        prompt_bytes = normalize_jsonl_bytes(
            prompt_files[0].read_bytes(), source=str(prompt_files[0])
        )
        ledger_bytes = normalize_jsonl_bytes(
            ledger_path.read_bytes(), source=str(ledger_path)
        )
        evidence_bytes = evidence_path.read_bytes()
        evidence = json.loads(evidence_bytes)
        if not isinstance(evidence, dict):
            raise TypeError(f"shard evidence is not an object: {evidence_path}")
        if evidence.get("prompts_sha256") != hashlib.sha256(prompt_bytes).hexdigest():
            raise ValueError(f"shard prompt hash does not match its evidence: {directory}")
        if evidence.get("ledger_sha256") != hashlib.sha256(ledger_bytes).hexdigest():
            raise ValueError(f"shard ledger hash does not match its evidence: {directory}")
        owner = (
            evidence.get("owner_decision_canonical_sha256"),
            evidence.get("owner_decision_file_sha256"),
        )
        if owner != expected_owner:
            raise ValueError(f"shard owner decision does not match the supplied pin: {directory}")
        if _gateway_content(evidence) != expected_gateway:
            raise ValueError(f"shard gateway evidence does not match the supplied listing: {directory}")
        if first_evidence is None:
            first_evidence = evidence
        prompt_parts.append(prompt_bytes)
        shard_provenance.append({
            "directory": str(directory),
            "prompts_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
            "ledger_sha256": hashlib.sha256(ledger_bytes).hexdigest(),
            "evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
        })
        for line in ledger_bytes.decode().splitlines():
            record = json.loads(line)
            key = record["key"]
            old = merged.get(key)
            if old is not None:
                if record.get("request_sha256") != old.get("request_sha256"):
                    raise ValueError(f"conflicting request fingerprints for ledger key: {key}")
                if record.get("ok") and old.get("ok") and record != old:
                    raise ValueError(f"conflicting successful ledger records for key: {key}")
            if old is None or (record.get("ok") and not old.get("ok")):
                merged[key] = record

    assert first_evidence is not None
    calls_bytes = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in merged.values()
    ).encode()
    prompts_bytes = b"".join(prompt_parts)
    merged_evidence = {
        key: value for key, value in first_evidence.items()
        if key not in {"legacy_backfill", "ledger_backfill", "merge", "evidence_provenance"}
    }
    merged_evidence["prompts_sha256"] = hashlib.sha256(prompts_bytes).hexdigest()
    merged_evidence["ledger_sha256"] = hashlib.sha256(calls_bytes).hexdigest()
    merged_evidence["gateway_evidence"] = gateway
    merged_evidence["merge"] = {"shards": shard_provenance}
    merged_evidence["evidence_provenance"] = "validated-merged-evidence/v2"
    evidence_bytes = (json.dumps(merged_evidence, indent=2, sort_keys=True) + "\n").encode()

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.merge-", dir=out_dir.parent))
    try:
        (staging / "calls.jsonl").write_bytes(calls_bytes)
        (staging / "prompts.jsonl").write_bytes(prompts_bytes)
        (staging / "generation_admission_evidence.json").write_bytes(evidence_bytes)
        if out_dir.exists() and not output_preexists:
            raise ValueError("merge output directory appeared during publication")
        if output_preexists and any(out_dir.iterdir()):
            raise ValueError("merge output directory gained files during publication")
        if output_preexists:
            for name in ("calls.jsonl", "prompts.jsonl", "generation_admission_evidence.json"):
                os.replace(staging / name, out_dir / name)
            staging.rmdir()
        else:
            os.replace(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {
        "records": len(merged),
        "ok": sum(1 for record in merged.values() if record.get("ok")),
        "prompts": len(prompt_parts),
        "evidence": len(shard_provenance),
    }
