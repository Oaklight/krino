"""Novel decision-task generation, multi-teacher labeling and reconciliation.

This module implements a dependency-free pipeline for generating novel typed
decision items (noul, choice, score) with an ALCF-hosted chat model, excluding
items that match benchmark states exactly or near-duplicate them with
MinHash/LSH, and labeling the same items with three independent decision
models (local open Drex, commercial Drex and Jev preview).

Design points:
* Generation uses an OpenAI-compatible chat completions endpoint and asks for
  original fictional scenarios. It never seeds from benchmarks or benchmark
  families.
* Teacher labeling uses the System One request shape (/v1/systemone). The
  decision endpoints are not used to generate tasks.
* Requests use a bounded worker pool, per-service rate limiting and bounded
  exponential backoff on 429/5xx/transport errors. A ledger records status,
  attempts, latency, tokens and optional cost estimates. Secrets come from
  environment variables and are never serialized.
* Reconciliation records pairwise label and distribution agreement, flags
  disagreements, and keeps gold reserved. Teacher consensus is never promoted
  to gold.
* All artifacts are written atomically (temp file, fsync, rename) and hashed.
  A secret scan runs over every artifact before completion.

No host names, operator paths or credentials are stored in this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import struct
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .lsh import LSHIndex, char_ngrams

SCHEMA_VERSION = "novel-decisions-v1"
QUESTION_TYPES = ("noul", "choice", "score")
NEAR_DUP_NGRAM = 5
NEAR_DUP_NUM_PERM = 128
NEAR_DUP_BANDS = 32
NEAR_DUP_THRESHOLD = 0.7
NEAR_DUP_SEED = 42
DEFAULT_SCORE_AGREE_TOL = 0.5
DEFAULT_DISAGREE_TV = 0.25
_MINHASH_PRIME = (1 << 31) - 1
_MINHASH_COEFFS: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
_MINHASH_COEFFS_LOCK = threading.Lock()

try:
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is optional
    _np = None

RETENTION_POLICY = {
    "policy_version": "1",
    "rule": "atomic temp+fsync+rename; sha256 recorded in manifest; no secrets in artifacts",
    "classes": {
        "raw_generation": {
            "keep_days": 180,
            "disposition": "archive or delete after review",
        },
        "teacher_labels": {
            "keep_days": 180,
            "disposition": "retain while model lineage is active",
        },
        "reconciled": {
            "keep_days": 365,
            "disposition": "retain for calibration analysis",
        },
        "gold_adjudication_queue": {
            "keep_days": 365,
            "disposition": "retain until adjudicated",
        },
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text: Any) -> str:
    """Normalize text for exact duplicate comparison (NFC, casefold, words)."""
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    value = re.sub(r"[\W_]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def normalize_question(question: Mapping[str, Any]) -> str:
    """Canonical string of a question's deciding content."""
    qtype = str(question.get("type") or "")
    instructions = normalize_text(question.get("instructions"))
    criteria = question.get("criteria")
    if isinstance(criteria, Mapping):
        parts = sorted(
            (normalize_text(k), normalize_text(v)) for k, v in criteria.items()
        )
        crit = "\x1e".join(f"{k}={v}" for k, v in parts)
    elif isinstance(criteria, list):
        crit = "\x1e".join(sorted(normalize_text(v) for v in criteria))
    else:
        crit = ""
    return "\x1f".join((qtype, instructions, crit))


def signature_text(state: Any, question: Mapping[str, Any]) -> str:
    return normalize_text(state) + "\x1f" + normalize_question(question)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _exact_jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


# ---------------------------------------------------------------------------
# Generation prompt and parsing
# ---------------------------------------------------------------------------


def build_generation_prompt(
    count: int, seed: int, mix: Mapping[str, int] | None = None
) -> str:
    """Prompt an ALCF chat model to invent independent novel decision tasks."""
    mix = dict(
        mix
        or {"noul": count // 3, "choice": count // 3, "score": count - 2 * (count // 3)}
    )
    mix_text = ", ".join(f"{k}={v}" for k, v in mix.items() if v > 0)
    return (
        "You are creating a fresh corpus of typed decision tasks for a research "
        "decision model. Every scenario must be independently invented and "
        "fictional. Do NOT copy, paraphrase, adapt, or use as seeds any item, "
        "scenario, question, passage, or topic label from an existing benchmark, "
        "exam, public dataset, or question bank. Use varied original everyday "
        "and technical settings (for example local facilities, small business "
        "operations, public transport logistics, civic services, lab procedures, "
        "manufacturing inspection, or community events). Write concise, "
        "self-contained states of 1 to 3 sentences with specific concrete facts.\n\n"
        f"Generate exactly {count} independent decision items with this type mix: {mix_text}. "
        f"Use random seed {seed} only to diversify topics and wording.\n"
        "Return ONLY one JSON object with this exact shape:\n"
        '{"items": [{"topic": "short topic", "state": "scenario text", '
        '"question": {"type": "noul|choice|score", "instructions": "question", '
        '"criteria": ...}}]}\n'
        "Rules per type:\n"
        "- noul: question has no criteria; ask a yes/no question.\n"
        "- choice: criteria is an object mapping 3 to 5 distinct snake_case keys "
        "to short descriptions.\n"
        "- score: criteria is a list of 2 to 5 ordered level descriptions.\n"
        "Do not include answers or probabilities. Every item must stand alone."
    )


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model content, stripping fences or wrapper text."""
    text = (text or "").strip()
    candidates = [text]
    for match in _JSON_FENCE_RE.finditer(text):
        candidates.insert(0, match.group(1).strip())
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("model response did not contain a JSON object")


def validate_generated_item(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate one generated item; return normalized item or None."""
    state = str(raw.get("state") or "").strip()
    question = raw.get("question")
    if not state or not isinstance(question, Mapping):
        return None
    qtype = question.get("type")
    if qtype not in QUESTION_TYPES:
        return None
    instructions = str(question.get("instructions") or "").strip()
    if not instructions:
        return None
    criteria = question.get("criteria")
    if qtype == "choice":
        if not isinstance(criteria, Mapping) or len(criteria) < 2:
            return None
        clean = {}
        for key, desc in criteria.items():
            key_text = str(key).strip()
            desc_text = str(desc or "").strip()
            if not key_text or not desc_text:
                return None
            clean[key_text] = desc_text
        if len(set(clean)) < 2:
            return None
        q = {"type": "choice", "instructions": instructions, "criteria": clean}
    elif qtype == "score":
        if not isinstance(criteria, list) or len(criteria) < 2:
            return None
        clean_list = [str(c or "").strip() for c in criteria]
        if any(not c for c in clean_list):
            return None
        q = {"type": "score", "instructions": instructions, "criteria": clean_list}
    else:
        q = {"type": "noul", "instructions": instructions}
        if isinstance(criteria, Mapping) and criteria:
            q["criteria"] = {str(k): str(v) for k, v in criteria.items()}
    return {
        "topic": str(raw.get("topic") or "general").strip()[:80],
        "state": state,
        "question": q,
    }


# ---------------------------------------------------------------------------
# Benchmark contamination index (exact + MinHash/LSH)
# ---------------------------------------------------------------------------


def _minhash_coeffs(num_perm: int, seed: int) -> tuple[list[int], list[int]]:
    key = (num_perm, seed)
    with _MINHASH_COEFFS_LOCK:
        cached = _MINHASH_COEFFS.get(key)
        if cached is not None:
            return cached
        rng = random.Random(seed)
        a = [rng.randint(1, _MINHASH_PRIME - 1) for _ in range(num_perm)]
        b = [rng.randint(0, _MINHASH_PRIME - 1) for _ in range(num_perm)]
        _MINHASH_COEFFS[key] = (a, b)
        return a, b


def minhash_signature(
    ngrams: set[str], num_perm: int = NEAR_DUP_NUM_PERM, seed: int = NEAR_DUP_SEED
) -> tuple[int, ...]:
    """MinHash signature over character n-grams.

    Uses a 31-bit Mersenne prime so the numpy fast path stays in int64 while
    giving the same signature as the pure-Python fallback.
    """
    if not ngrams:
        return tuple([_MINHASH_PRIME] * num_perm)
    a_list, b_list = _minhash_coeffs(num_perm, seed)
    hashes = [
        struct.unpack("<I", hashlib.md5(ngram.encode("utf-8")).digest()[:4])[0]
        % _MINHASH_PRIME
        for ngram in ngrams
    ]
    if _np is not None:
        a = _np.asarray(a_list, dtype=_np.int64)[:, None]
        b = _np.asarray(b_list, dtype=_np.int64)[:, None]
        mins = _np.full(num_perm, _MINHASH_PRIME, dtype=_np.int64)
        step = 4096
        for start in range(0, len(hashes), step):
            block = _np.asarray(hashes[start : start + step], dtype=_np.int64)[None, :]
            vals = (a * block + b) % _MINHASH_PRIME
            mins = _np.minimum(mins, vals.min(axis=1))
        return tuple(int(v) for v in mins)
    mins = [_MINHASH_PRIME] * num_perm
    for h in hashes:
        for i in range(num_perm):
            value = (a_list[i] * h + b_list[i]) % _MINHASH_PRIME
            if value < mins[i]:
                mins[i] = value
    return tuple(mins)


@dataclass
class BenchmarkIndex:
    files: list[str]
    rows: int
    sources: list[str]
    families: list[str]
    exact_states: dict[str, list[str]]
    exact_signatures: dict[str, list[str]]
    ids: set[str]
    lsh: LSHIndex
    states: list[str]
    state_texts: list[str]
    state_ngrams: list[set[str]]
    signatures: list[tuple[int, ...]]
    refs: list[str]


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def _benchmark_row_ref(row: Mapping[str, Any], path: Path, idx: int) -> tuple[str, str]:
    source = str(row.get("source") or row.get("family") or path.stem)
    family = str(row.get("family") or row.get("group") or source)
    return source, family


def load_benchmark_entries(paths: Sequence[Path]) -> list[dict[str, str]]:
    """Read normalized benchmark entries from JSONL/JSON files."""
    entries: list[dict[str, str]] = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        files = (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*.jsonl") if p.is_file())
        )
        for file_path in files:
            for idx, row in enumerate(_iter_jsonl(file_path)):
                state = row.get("state")
                question = row.get("question")
                if (
                    not isinstance(state, str)
                    or not state.strip()
                    or not isinstance(question, Mapping)
                ):
                    continue
                source, family = _benchmark_row_ref(row, file_path, idx)
                entries.append(
                    {
                        "ref": f"{file_path.name}:{row.get('id', idx)}",
                        "id": str(row.get("id") or ""),
                        "source": source,
                        "family": family,
                        "state": state,
                        "question_norm": normalize_question(question),
                        "state_norm": normalize_text(state),
                        "sig": signature_text(state, question),
                    }
                )
    return entries


def build_benchmark_index(paths: Sequence[Path]) -> BenchmarkIndex:
    """Build exact dictionaries and an LSH index over benchmark states."""
    entries = load_benchmark_entries(paths)
    lsh = LSHIndex(num_perm=NEAR_DUP_NUM_PERM, bands=NEAR_DUP_BANDS, seed=NEAR_DUP_SEED)
    exact_states: dict[str, list[str]] = {}
    exact_signatures: dict[str, list[str]] = {}
    ids: set[str] = set()
    states: list[str] = []
    state_texts: list[str] = []
    state_ngrams: list[set[str]] = []
    signatures: list[tuple[int, ...]] = []
    refs: list[str] = []
    file_list = sorted({str(p) for p in paths})
    for entry in entries:
        state_norm = entry["state_norm"]
        signature = entry["sig"]
        exact_states.setdefault(state_norm, []).append(entry["ref"])
        exact_signatures.setdefault(signature, []).append(entry["ref"])
        if entry["id"]:
            ids.add(entry["id"])
        ngrams = char_ngrams(entry["state"], NEAR_DUP_NGRAM)
        sig = minhash_signature(ngrams)
        lsh.insert(len(states), sig)
        states.append(entry["state"])
        state_texts.append(state_norm)
        state_ngrams.append(ngrams)
        signatures.append(sig)
        refs.append(entry["ref"])
    return BenchmarkIndex(
        files=file_list,
        rows=len(entries),
        sources=sorted({e["source"] for e in entries}),
        families=sorted({e["family"] for e in entries}),
        exact_states=exact_states,
        exact_signatures=exact_signatures,
        ids=ids,
        lsh=lsh,
        states=states,
        state_texts=state_texts,
        state_ngrams=state_ngrams,
        signatures=signatures,
        refs=refs,
    )


def exclusion_check(
    item: Mapping[str, Any],
    index: BenchmarkIndex,
    threshold: float = NEAR_DUP_THRESHOLD,
) -> dict[str, Any]:
    """Return an exact/MinHash exclusion result for one item."""
    q = item.get("question") or {}
    state_norm = normalize_text(item.get("state"))
    sig_text = signature_text(item.get("state"), q)
    exact_state_hits = index.exact_states.get(state_norm, [])
    exact_sig_hits = index.exact_signatures.get(sig_text, [])
    id_hit = str(item.get("id") or "") in index.ids if item.get("id") else False
    ngrams = char_ngrams(item.get("state") or "", NEAR_DUP_NGRAM)
    sig = minhash_signature(ngrams)
    max_minhash = 0.0
    max_exact = 0.0
    near_hits: list[str] = []
    for candidate in index.lsh.query(sig):
        est = (
            sum(a == b for a, b in zip(sig, index.signatures[candidate]))
            / NEAR_DUP_NUM_PERM
        )
        if est > max_minhash:
            max_minhash = est
        exact = _exact_jaccard(ngrams, index.state_ngrams[candidate])
        if exact > max_exact:
            max_exact = exact
        if est >= threshold or exact >= threshold:
            near_hits.append(index.refs[candidate])
    reasons = []
    if exact_state_hits:
        reasons.append("exact_state")
    if exact_sig_hits:
        reasons.append("exact_question_signature")
    if id_hit:
        reasons.append("exact_id")
    if near_hits or max_exact >= threshold or max_minhash >= threshold:
        reasons.append("minhash_near_duplicate")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "exact_state_hits": exact_state_hits[:5],
        "exact_signature_hits": exact_sig_hits[:5],
        "id_hit": id_hit,
        "minhash_candidates": len(near_hits),
        "minhash_max_jaccard": round(max_minhash, 4),
        "exact_max_jaccard": round(max_exact, 4),
        "matched_refs": near_hits[:5],
    }


# ---------------------------------------------------------------------------
# HTTP transport, rate limiting, request ledger and pricing
# ---------------------------------------------------------------------------

_DNS_OVERRIDES: dict[str, str] = {}
_ORIGINAL_GETADDRINFO = socket.getaddrinfo


def install_dns_overrides(mapping: Mapping[str, str]) -> None:
    """Resolve listed hostnames to fixed IPs (useful when internal DNS is wrong).

    TLS still uses the URL hostname for SNI and certificate verification.
    """
    if not mapping:
        return
    _DNS_OVERRIDES.update({str(k): str(v) for k, v in mapping.items()})
    if getattr(socket.getaddrinfo, "_novel_decisions_override", False):
        return

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        replacement = _DNS_OVERRIDES.get(str(host))
        if replacement:
            host = replacement
        return _ORIGINAL_GETADDRINFO(host, port, family, type, proto, flags)

    getaddrinfo._novel_decisions_override = True  # type: ignore[attr-defined]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]


def sanitize_url(url: str) -> str:
    """Remove credentials and query from a URL before writing provenance."""
    parts = urllib.parse.urlsplit(str(url))
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


class TransportError(RuntimeError):
    pass


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, attempts: int = 1):
        super().__init__(message)
        self.status = status
        self.attempts = attempts


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    latency_s: float

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


class UrllibTransport:
    """Default transport using the standard library only."""

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout: float,
    ) -> HttpResponse:
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method=method
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                hdrs = {k.lower(): v for k, v in response.headers.items()}
                return HttpResponse(
                    response.status, hdrs, raw, time.monotonic() - started
                )
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return HttpResponse(exc.code, hdrs, raw, time.monotonic() - started)
        except urllib.error.URLError as exc:
            raise TransportError(str(exc.reason)) from exc
        except (TimeoutError, OSError) as exc:
            raise TransportError(str(exc)) from exc


class RateLimiter:
    """Per-service spacing limiter shared by worker threads."""

    def __init__(
        self,
        rps: float,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.interval = (1.0 / rps) if rps and rps > 0 else 0.0
        self._clock = clock
        self._sleeper = sleeper
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        if self.interval <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            scheduled = max(now, self._next)
            self._next = scheduled + self.interval
        delay = scheduled - now
        if delay > 0:
            self._sleeper(delay)
        return delay


@dataclass(frozen=True)
class Pricing:
    input_per_million: float = 0.0
    output_per_million: float = 0.0
    basis: str = "zero"

    def cost_usd(self, usage: Mapping[str, Any] | None) -> float:
        if not usage:
            return 0.0
        tokens_in = float(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        tokens_out = float(
            usage.get("output_tokens") or usage.get("completion_tokens") or 0
        )
        return round(
            tokens_in * self.input_per_million / 1e6
            + tokens_out * self.output_per_million / 1e6,
            8,
        )


class RequestLedger:
    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self._rows.append(dict(row))

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._rows]


def _header_int(headers: Mapping[str, str], *names: str) -> int | None:
    for name in names:
        raw = headers.get(name.lower())
        if raw is None:
            continue
        try:
            return int(str(raw).strip())
        except ValueError:
            continue
    return None


class ApiClient:
    """Synchronous JSON client with retries, backoff, rate limits and ledger."""

    RETRY_STATUSES = (
        408,
        409,
        425,
        429,
        500,
        502,
        503,
        504,
        520,
        521,
        522,
        523,
        524,
        529,
    )

    def __init__(
        self,
        transport: Any | None = None,
        timeout: float = 90.0,
        max_attempts: int = 3,
        backoff_base: float = 1.0,
        max_backoff: float = 30.0,
        rate_limits: Mapping[str, float] | None = None,
        clock: Callable[[], float] = time.time,
        mono: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.transport = transport or UrllibTransport()
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = backoff_base
        self.max_backoff = max_backoff
        self.clock = clock
        self.mono = mono
        self.sleeper = sleeper
        self.ledger = RequestLedger()
        self.limiters = {
            name: RateLimiter(rps, clock=mono, sleeper=sleeper)
            for name, rps in (rate_limits or {}).items()
        }

    def post_json(
        self,
        service: str,
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        model_requested: str | None = None,
        pricing: Pricing | None = None,
        record_extra: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        request_headers = {"Content-Type": "application/json"}
        if headers:
            request_headers.update(headers)
        last_error: Exception | None = None
        last_status: int | None = None
        for attempt in range(1, self.max_attempts + 1):
            if service in self.limiters:
                self.limiters[service].wait()
            attempt_headers = dict(request_headers)
            started = self.mono()
            try:
                response = self.transport.send(
                    "POST", url, attempt_headers, body, self.timeout
                )
                latency = (
                    response.latency_s
                    if response.latency_s is not None
                    else self.mono() - started
                )
                status = int(response.status)
                last_status = status
                text = response.text
                try:
                    parsed = json.loads(text) if text else {}
                except json.JSONDecodeError:
                    parsed = None
                usage = (
                    parsed.get("usage")
                    if isinstance(parsed, dict)
                    and isinstance(parsed.get("usage"), Mapping)
                    else {}
                )
                cost = (pricing or Pricing()).cost_usd(usage)
                record = {
                    "timestamp": datetime.fromtimestamp(
                        self.clock(), timezone.utc
                    ).isoformat(),
                    "service": service,
                    "endpoint": sanitize_url(url),
                    "model_requested": model_requested,
                    "attempt": attempt,
                    "status": status,
                    "latency_s": round(latency, 4),
                    "ok": status == 200 and isinstance(parsed, dict),
                    "request_id": response.headers.get("x-request-id")
                    or (parsed.get("request_id") if isinstance(parsed, dict) else None),
                    "response_model": parsed.get("model")
                    if isinstance(parsed, dict)
                    else None,
                    "tokens_in": int(
                        usage.get("input_tokens") or usage.get("prompt_tokens") or 0
                    ),
                    "tokens_out": int(
                        usage.get("output_tokens")
                        or usage.get("completion_tokens")
                        or 0
                    ),
                    "cost_usd": cost,
                    "pricing_basis": (pricing or Pricing()).basis,
                    "body_sha256": _sha256_bytes(body),
                    "response_sha256": _sha256_bytes(response.body),
                }
                if record_extra:
                    record.update(record_extra)
                if status != 200 or not isinstance(parsed, dict):
                    snippet = text[:300]
                    record["error"] = (
                        f"HTTP {status}: {snippet}"
                        if parsed is None
                        else f"HTTP {status}"
                    )
                    record["error_body_sha256"] = _sha256_bytes(response.body)
                    self.ledger.add(record)
                    if status in self.RETRY_STATUSES and attempt < self.max_attempts:
                        retry_after = _header_int(response.headers, "retry-after")
                        delay = (
                            retry_after
                            if retry_after is not None
                            else min(
                                self.max_backoff,
                                self.backoff_base * (2 ** (attempt - 1)),
                            )
                        )
                        retry_after_hdr = _header_int(
                            response.headers, "x-ratelimit-reset"
                        )
                        if (
                            retry_after is None
                            and retry_after_hdr is not None
                            and 0 < retry_after_hdr < 60
                        ):
                            delay = max(delay, float(retry_after_hdr))
                        self.sleeper(delay)
                        last_error = ApiError(
                            record["error"], status=status, attempts=attempt
                        )
                        continue
                    raise ApiError(record["error"], status=status, attempts=attempt)
                record["error"] = None
                self.ledger.add(record)
                meta = {
                    "attempts": attempt,
                    "latency_s": round(latency, 4),
                    "status": status,
                    "request_id": record["request_id"],
                    "response_model": record["response_model"],
                    "usage": {
                        "input_tokens": record["tokens_in"],
                        "output_tokens": record["tokens_out"],
                    },
                    "cost_usd": cost,
                    "pricing_basis": record["pricing_basis"],
                    "endpoint": record["endpoint"],
                    "response_sha256": record["response_sha256"],
                    "body_sha256": record["body_sha256"],
                    "headers": {
                        k: response.headers[k]
                        for k in ("content-type", "x-request-id", "retry-after")
                        if k in response.headers
                    },
                }
                return parsed, meta
            except TransportError as exc:
                last_error = exc
                self.ledger.add(
                    {
                        "timestamp": datetime.fromtimestamp(
                            self.clock(), timezone.utc
                        ).isoformat(),
                        "service": service,
                        "endpoint": sanitize_url(url),
                        "model_requested": model_requested,
                        "attempt": attempt,
                        "status": None,
                        "latency_s": round(self.mono() - started, 4),
                        "ok": False,
                        "error": str(exc)[:200],
                        "body_sha256": _sha256_bytes(body),
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "cost_usd": 0.0,
                        "pricing_basis": (pricing or Pricing()).basis,
                    }
                )
                if attempt < self.max_attempts:
                    self.sleeper(
                        min(self.max_backoff, self.backoff_base * (2 ** (attempt - 1)))
                    )
                    continue
                raise ApiError(
                    f"transport error after {attempt} attempts: {exc}",
                    status=None,
                    attempts=attempt,
                ) from exc
        raise ApiError(
            f"request failed: {last_error}",
            status=last_status,
            attempts=self.max_attempts,
        )


# ---------------------------------------------------------------------------
# System One decision labeling
# ---------------------------------------------------------------------------


@dataclass
class TeacherConfig:
    key: str
    endpoint: str
    model: str
    api_key: str = field(default="", repr=False)
    pricing: Pricing = field(default_factory=Pricing)
    rate_limit_rps: float = 4.0
    family: str = "decision"
    notes: str = ""


def normalize_systemone_answer(
    question: Mapping[str, Any], answer: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Normalize one System One answer into a stable comparable shape."""
    qtype = question.get("type")
    if not isinstance(answer, Mapping):
        return {"type": qtype, "valid": False, "error": "missing answer"}
    if qtype == "noul":
        try:
            p = float(answer.get("noul"))
        except (TypeError, ValueError):
            return {"type": qtype, "valid": False, "error": "missing noul"}
        p = min(1.0, max(0.0, p))
        probs = {"true": p, "false": round(1.0 - p, 8)}
        return {
            "type": qtype,
            "valid": True,
            "probs": probs,
            "label": "true" if p >= 0.5 else "false",
            "p_true": p,
        }
    if qtype == "choice":
        criteria = question.get("criteria") or {}
        raw_probs = answer.get("probabilities")
        probs: dict[str, float] = {}
        if isinstance(raw_probs, Mapping):
            for key, value in raw_probs.items():
                if str(key) in criteria:
                    try:
                        probs[str(key)] = max(0.0, float(value))
                    except (TypeError, ValueError):
                        pass
        total = sum(probs.values())
        if total > 0:
            probs = {k: round(v / total, 8) for k, v in probs.items()}
        choice = answer.get("choice")
        if choice is None or str(choice) not in criteria:
            if probs:
                choice = max(probs, key=lambda k: probs[k])
            else:
                return {
                    "type": qtype,
                    "valid": False,
                    "error": "missing choice/probabilities",
                    "probs": probs,
                }
        return {
            "type": qtype,
            "valid": True,
            "probs": probs,
            "label": str(choice),
            "confidence": answer.get("confidence"),
        }
    if qtype == "score":
        criteria = question.get("criteria") or []
        n = len(criteria)
        raw_probs = answer.get("probabilities")
        probs: dict[str, float] = {}
        if isinstance(raw_probs, Mapping):
            for key, value in raw_probs.items():
                try:
                    idx = int(str(key))
                except ValueError:
                    continue
                if 0 <= idx < n:
                    probs[str(idx)] = max(0.0, float(value))
        total = sum(probs.values())
        if total > 0:
            probs = {k: round(v / total, 8) for k, v in probs.items()}
        score = answer.get("score")
        try:
            score_val = float(score)
        except (TypeError, ValueError):
            if probs:
                score_val = sum(int(k) * v for k, v in probs.items())
            else:
                return {
                    "type": qtype,
                    "valid": False,
                    "error": "missing score/probabilities",
                    "probs": probs,
                }
        label = max(probs, key=lambda k: probs[k]) if probs else str(round(score_val))
        return {
            "type": qtype,
            "valid": True,
            "probs": probs,
            "label": label,
            "score": round(score_val, 6),
            "confidence": answer.get("confidence"),
        }
    return {"type": qtype, "valid": False, "error": f"unknown type {qtype!r}"}


def label_item_systemone(
    client: ApiClient, teacher: TeacherConfig, item: Mapping[str, Any]
) -> dict[str, Any]:
    """Label one item with one decision endpoint."""
    question = item["question"]
    payload = {
        "state": item["state"],
        "model": teacher.model,
        "questions": {"q": question},
    }
    headers = {}
    if teacher.api_key:
        headers["Authorization"] = "Bearer " + teacher.api_key
    record: dict[str, Any] = {
        "item_id": item["id"],
        "teacher": teacher.key,
        "teacher_family": teacher.family,
        "endpoint": sanitize_url(teacher.endpoint.rstrip("/") + "/v1/systemone"),
        "model_requested": teacher.model,
        "question_type": question.get("type"),
        "status": None,
        "model_returned": None,
        "normalized": None,
        "latency_s": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "cost_usd": 0.0,
        "pricing_basis": teacher.pricing.basis,
        "attempts": 0,
        "request_id": None,
        "error": None,
    }
    try:
        data, meta = client.post_json(
            teacher.key,
            teacher.endpoint.rstrip("/") + "/v1/systemone",
            payload,
            headers=headers,
            model_requested=teacher.model,
            pricing=teacher.pricing,
            record_extra={"item_id": item["id"], "teacher": teacher.key},
        )
    except ApiError as exc:
        record["status"] = exc.status
        record["attempts"] = exc.attempts
        record["error"] = str(exc)
        return record
    answers = data.get("answers") if isinstance(data, Mapping) else None
    answer = answers.get("q") if isinstance(answers, Mapping) else None
    normalized = normalize_systemone_answer(
        question, answer if isinstance(answer, Mapping) else None
    )
    record.update(
        {
            "status": meta.get("status"),
            "model_returned": data.get("model")
            if isinstance(data, Mapping)
            else meta.get("response_model"),
            "normalized": normalized,
            "latency_s": meta.get("latency_s"),
            "usage": meta.get("usage"),
            "cost_usd": meta.get("cost_usd"),
            "pricing_basis": meta.get("pricing_basis"),
            "attempts": meta.get("attempts"),
            "request_id": meta.get("request_id")
            or (data.get("request_id") if isinstance(data, Mapping) else None),
            "response_sha256": meta.get("response_sha256"),
        }
    )
    return record


def label_items(
    client: ApiClient,
    items: Sequence[Mapping[str, Any]],
    teachers: Sequence[TeacherConfig],
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Label every item with every teacher using a bounded worker pool."""
    jobs = [(item, teacher) for item in items for teacher in teachers]
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    workers = max(1, min(int(max_workers), len(jobs))) if jobs else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(label_item_systemone, client, teacher, item): idx
            for idx, (item, teacher) in enumerate(jobs)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                results[idx] = future.result()
            except Exception as exc:  # keep a failure record instead of losing the job
                item, teacher = jobs[idx]
                results[idx] = {
                    "item_id": item["id"],
                    "teacher": teacher.key,
                    "teacher_family": teacher.family,
                    "endpoint": sanitize_url(
                        teacher.endpoint.rstrip("/") + "/v1/systemone"
                    ),
                    "model_requested": teacher.model,
                    "question_type": item["question"].get("type"),
                    "status": None,
                    "model_returned": None,
                    "normalized": None,
                    "latency_s": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                    "cost_usd": 0.0,
                    "pricing_basis": teacher.pricing.basis,
                    "attempts": 0,
                    "request_id": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Reconciliation, disagreement mining and reserved gold
# ---------------------------------------------------------------------------


def total_variation(
    probs_a: Mapping[str, float], probs_b: Mapping[str, float]
) -> float:
    keys = set(probs_a) | set(probs_b)
    if not keys:
        return 0.0
    return round(
        0.5
        * sum(
            abs(float(probs_a.get(k, 0.0)) - float(probs_b.get(k, 0.0))) for k in keys
        ),
        6,
    )


def expected_score(probs: Mapping[str, float]) -> float | None:
    if not probs:
        return None
    total = 0.0
    weight = 0.0
    for key, value in probs.items():
        try:
            idx = float(key)
        except (TypeError, ValueError):
            continue
        total += idx * float(value)
        weight += float(value)
    return round(total / weight, 6) if weight else None


def reconcile_items(
    items: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]],
    *,
    score_tol: float = DEFAULT_SCORE_AGREE_TOL,
    tv_threshold: float = DEFAULT_DISAGREE_TV,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]
]:
    """Reconcile teacher labels; return rows, disagreements, gold queue, summary."""
    by_item: dict[str, list[Mapping[str, Any]]] = {}
    for label in labels:
        by_item.setdefault(str(label.get("item_id")), []).append(label)
    reconciled: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = []
    pair_stats: dict[str, dict[str, Any]] = {}
    teacher_stats: dict[str, dict[str, Any]] = {}

    def _pair_key(a: str, b: str) -> str:
        return "::".join(sorted((a, b)))

    for item in items:
        records = by_item.get(item["id"], [])
        teacher_map = {str(r["teacher"]): r for r in records}
        valid = {
            k: r
            for k, r in teacher_map.items()
            if isinstance(r.get("normalized"), Mapping) and r["normalized"].get("valid")
        }
        pairwise: list[dict[str, Any]] = []
        keys = sorted(valid)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                na, nb = valid[a]["normalized"], valid[b]["normalized"]
                tv = total_variation(na.get("probs") or {}, nb.get("probs") or {})
                if na.get("type") == "score":
                    sa, sb = (
                        float(na.get("score") or 0.0),
                        float(nb.get("score") or 0.0),
                    )
                    score_delta = round(abs(sa - sb), 6)
                    label_agree = score_delta <= score_tol
                else:
                    score_delta = None
                    label_agree = na.get("label") == nb.get("label")
                pairwise.append(
                    {
                        "teachers": [a, b],
                        "label_agree": bool(label_agree),
                        "total_variation": tv,
                        "score_delta": score_delta,
                    }
                )
                stat = pair_stats.setdefault(
                    _pair_key(a, b), {"items": 0, "label_agree": 0, "tv_sum": 0.0}
                )
                stat["items"] += 1
                stat["label_agree"] += int(bool(label_agree))
                stat["tv_sum"] += tv

        reasons: list[str] = []
        if len(valid) < 2:
            reasons.append("insufficient_valid_teachers")
        if any(not p["label_agree"] for p in pairwise):
            reasons.append("label_disagreement")
        if any(p["total_variation"] >= tv_threshold for p in pairwise):
            reasons.append("distribution_divergence")
        disagreement = (
            len(valid) < 2
            or any(not p["label_agree"] for p in pairwise)
            or any(p["total_variation"] >= tv_threshold for p in pairwise)
        )

        # Consensus is a diagnostic average only. It is never gold.
        consensus_probs: dict[str, float] = {}
        for rec in valid.values():
            probs = rec["normalized"].get("probs") or {}
            for key, value in probs.items():
                consensus_probs[key] = consensus_probs.get(key, 0.0) + float(value)
        if consensus_probs and valid:
            consensus_probs = {
                k: round(v / len(valid), 8) for k, v in consensus_probs.items()
            }
        consensus_label = None
        if consensus_probs:
            if item["question"].get("type") == "score":
                consensus_label = expected_score(consensus_probs)
            else:
                consensus_label = max(consensus_probs, key=lambda k: consensus_probs[k])

        teacher_view = {}
        for tkey, rec in sorted(teacher_map.items()):
            others = [p["label_agree"] for p in pairwise if tkey in p["teachers"]]
            teacher_view[tkey] = {
                "status": rec.get("status"),
                "model_requested": rec.get("model_requested"),
                "model_returned": rec.get("model_returned"),
                "endpoint": rec.get("endpoint"),
                "latency_s": rec.get("latency_s"),
                "usage": rec.get("usage"),
                "cost_usd": rec.get("cost_usd"),
                "pricing_basis": rec.get("pricing_basis"),
                "attempts": rec.get("attempts"),
                "request_id": rec.get("request_id"),
                "error": rec.get("error"),
                "normalized": rec.get("normalized"),
                "validator_agreement_with_others": (sum(others) / len(others))
                if others
                else None,
            }
            tstat = teacher_stats.setdefault(
                tkey,
                {
                    "items": 0,
                    "valid": 0,
                    "failures": 0,
                    "cost_usd": 0.0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "latency_sum": 0.0,
                    "latencies": [],
                },
            )
            tstat["items"] += 1
            tstat["valid"] += int(tkey in valid)
            tstat["failures"] += int(
                not (
                    isinstance(rec.get("normalized"), Mapping)
                    and rec["normalized"].get("valid")
                )
            )
            tstat["cost_usd"] += float(rec.get("cost_usd") or 0.0)
            usage = rec.get("usage") or {}
            tstat["tokens_in"] += int(usage.get("input_tokens") or 0)
            tstat["tokens_out"] += int(usage.get("output_tokens") or 0)
            if rec.get("latency_s") is not None:
                lat = float(rec["latency_s"])
                tstat["latency_sum"] += lat
                tstat["latencies"].append(lat)

        rec_row = {
            "id": item["id"],
            "state": item["state"],
            "question": item["question"],
            "topic": item.get("topic"),
            "source": item.get("source"),
            "schema_version": SCHEMA_VERSION,
            "teachers": teacher_view,
            "n_valid_teachers": len(valid),
            "pairwise": pairwise,
            "max_total_variation": max(
                (p["total_variation"] for p in pairwise), default=0.0
            ),
            "mean_total_variation": round(
                sum(p["total_variation"] for p in pairwise) / len(pairwise), 6
            )
            if pairwise
            else 0.0,
            "disagreement": bool(disagreement),
            "disagreement_reasons": reasons,
            "consensus": {
                "probs": consensus_probs,
                "label": consensus_label,
                "is_gold": False,
                "note": "teacher consensus is a diagnostic average, not independently adjudicated gold",
            },
            "gold": None,
            "gold_status": "reserved_unadjudicated",
        }
        reconciled.append(rec_row)
        if disagreement:
            disagreements.append(rec_row)
        queue.append(
            {
                "id": item["id"],
                "state": item["state"],
                "question": item["question"],
                "topic": item.get("topic"),
                "priority": "high" if disagreement else "normal",
                "disagreement_reasons": reasons,
                "teacher_labels": {
                    k: (v.get("normalized")) for k, v in teacher_view.items()
                },
                "gold": None,
                "gold_status": "reserved_unadjudicated",
                "adjudication_independent": True,
                "note": "reserve independent adjudicated gold; teacher outputs are soft labels only",
            }
        )

    for stat in pair_stats.values():
        stat["label_agreement_rate"] = (
            round(stat["label_agree"] / stat["items"], 4) if stat["items"] else None
        )
        stat["mean_total_variation"] = (
            round(stat["tv_sum"] / stat["items"], 4) if stat["items"] else None
        )
    for stat in teacher_stats.values():
        lat = stat.pop("latencies")
        stat["latency_mean_s"] = round(sum(lat) / len(lat), 4) if lat else None
        stat["latency_max_s"] = round(max(lat), 4) if lat else None
        stat["valid_rate"] = (
            round(stat["valid"] / stat["items"], 4) if stat["items"] else None
        )
    summary = {
        "n_items": len(items),
        "n_disagreements": len(disagreements),
        "disagreement_rate": round(len(disagreements) / len(items), 4)
        if items
        else 0.0,
        "pairwise_teacher_agreement": pair_stats,
        "teacher_stats": teacher_stats,
        "gold_policy": "independent adjudicated gold only; teacher consensus is never gold",
        "gold_reserved": True,
    }
    return reconciled, disagreements, queue, summary


# ---------------------------------------------------------------------------
# Atomic persistence, hashing and secret scanning
# ---------------------------------------------------------------------------


class SecretLeakError(RuntimeError):
    pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def jsonl_text(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{6,}"),
    re.compile(r"\brsk-[A-Za-z0-9]{12,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(
        r'(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*[\'"]?[A-Za-z0-9._\-]{6,}'
    ),
)


def scan_files_for_secrets(
    paths: Sequence[Path], secret_values: Sequence[str] = ()
) -> dict[str, Any]:
    """Scan artifact files for generic token patterns and known secret values."""
    hits = 0
    exact_hits = 0
    checked = 0
    filename_hits: list[str] = []
    known = [str(s) for s in secret_values if s and len(str(s)) >= 4]
    for path in paths:
        path = Path(path)
        if not path.exists() or not path.is_file():
            continue
        checked += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        file_hits = sum(len(pattern.findall(text)) for pattern in _SECRET_PATTERNS)
        exact = sum(text.count(value) for value in known)
        if file_hits or exact:
            filename_hits.append(path.name)
        hits += file_hits
        exact_hits += exact
    return {
        "passed": hits == 0 and exact_hits == 0,
        "files_checked": checked,
        "pattern_hits": hits,
        "known_secret_hits": exact_hits,
        "files_with_hits": filename_hits,
    }


# ---------------------------------------------------------------------------
# Novel generation with ALCF chat model and pipeline orchestration
# ---------------------------------------------------------------------------


class GenerationError(RuntimeError):
    pass


@dataclass
class GeneratorConfig:
    endpoint: str
    model: str
    api_key: str = field(default="", repr=False)
    pricing: Pricing = field(
        default_factory=lambda: Pricing(0.0, 0.0, "free ALCF provider")
    )
    rate_limit_rps: float = 0.5
    service: str = "generator"
    max_tokens: int = 4096
    temperature: float = 0.4
    batch_size: int = 12


def generate_novel_items(
    client: ApiClient,
    cfg: GeneratorConfig,
    count: int,
    seed: int,
    run_id: str,
    benchmark_index: BenchmarkIndex,
    *,
    max_rounds: int = 3,
    exclusion_threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate novel items, rejecting exact/near benchmark matches."""
    accepted: list[dict[str, Any]] = []
    generation_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    call_idx = 0
    batch_size = max(1, int(cfg.batch_size))
    max_calls = max(max_rounds, (count + batch_size - 1) // batch_size + 2)
    for round_idx in range(max_calls):
        need = count - len(accepted)
        if need <= 0:
            break
        batch_need = min(need, batch_size)
        call_idx += 1
        prompt = build_generation_prompt(batch_need, seed + round_idx * 1009)
        prompt_hash = _sha256_text(prompt)
        record: dict[str, Any] = {
            "call_idx": call_idx,
            "round": round_idx + 1,
            "timestamp": _utc_now(),
            "phase": "generation",
            "endpoint": sanitize_url(cfg.endpoint),
            "service": cfg.service,
            "model_requested": cfg.model,
            "model_returned": None,
            "response_id": None,
            "finish_reason": None,
            "prompt_sha256": prompt_hash,
            "prompt_constraints": {
                "novel_only": True,
                "benchmark_seeded": False,
                "forbidden": "existing benchmarks, exams, public datasets, question banks",
            },
            "status": None,
            "attempts": 0,
            "latency_s": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "cost_usd": 0.0,
            "pricing_basis": cfg.pricing.basis,
            "request_id": None,
            "content_sha256": None,
            "content_chars": 0,
            "content": "",
            "error": None,
        }
        headers = {}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        payload = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
        }
        try:
            data, meta = client.post_json(
                cfg.service,
                cfg.endpoint,
                payload,
                headers=headers,
                model_requested=cfg.model,
                pricing=cfg.pricing,
                record_extra={"phase": "generation", "call_idx": call_idx},
            )
        except ApiError as exc:
            record["status"] = exc.status
            record["attempts"] = exc.attempts
            record["error"] = str(exc)
            generation_records.append(record)
            continue
        choices = data.get("choices") if isinstance(data, Mapping) else None
        message = (
            choices[0].get("message")
            if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
            else {}
        )
        content = str((message or {}).get("content") or "")
        finish_reason = (
            choices[0].get("finish_reason")
            if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
            else None
        )
        record.update(
            {
                "status": meta.get("status"),
                "model_returned": data.get("model")
                if isinstance(data, Mapping)
                else meta.get("response_model"),
                "response_id": data.get("id") if isinstance(data, Mapping) else None,
                "finish_reason": finish_reason,
                "attempts": meta.get("attempts"),
                "latency_s": meta.get("latency_s"),
                "usage": meta.get("usage"),
                "cost_usd": meta.get("cost_usd"),
                "request_id": meta.get("request_id")
                or (data.get("id") if isinstance(data, Mapping) else None),
                "content_sha256": _sha256_text(content),
                "content_chars": len(content),
                "content": content,
                "has_reasoning_content": bool((message or {}).get("reasoning_content")),
            }
        )
        if not content.strip():
            record["error"] = "empty content (reasoning may have consumed token budget)"
            generation_records.append(record)
            continue
        try:
            parsed = extract_json_object(content)
            raw_items = parsed.get("items")
            if not isinstance(raw_items, list):
                raise ValueError("JSON object has no items list")
        except ValueError as exc:
            record["error"] = str(exc)
            generation_records.append(record)
            continue
        record["items_seen"] = len(raw_items)
        validation_failures = 0
        for raw in raw_items:
            if len(accepted) >= count:
                break
            valid = validate_generated_item(raw) if isinstance(raw, Mapping) else None
            if not valid:
                validation_failures += 1
                continue
            sig = signature_text(valid["state"], valid["question"])
            if sig in seen_sigs:
                rejected.append(
                    {
                        "reason": "duplicate_in_batch",
                        "topic": valid["topic"],
                        "state_preview": valid["state"][:160],
                    }
                )
                continue
            provisional = dict(valid)
            exclusion = exclusion_check(
                provisional, benchmark_index, threshold=exclusion_threshold
            )
            if not exclusion["accepted"]:
                rejected.append(
                    {
                        "reason": "benchmark_exclusion",
                        "exclusion": exclusion,
                        "topic": valid["topic"],
                        "state_preview": valid["state"][:160],
                    }
                )
                continue
            seen_sigs.add(sig)
            item_id = (
                f"novel-{run_id}-{len(accepted) + 1:04d}-{valid['question']['type']}"
            )
            accepted.append(
                {
                    "id": item_id,
                    "state": valid["state"],
                    "question": valid["question"],
                    "topic": valid["topic"],
                    "source": "novel_multiteacher",
                    "split": "train",
                    "group": item_id,
                    "provenance": None,
                    "label": None,
                    "gold": None,
                    "gold_status": "reserved_unadjudicated",
                    "schema_version": SCHEMA_VERSION,
                    "generation_ref": call_idx,
                    "generation_prompt_sha256": prompt_hash,
                    "generation_model_returned": record["model_returned"],
                    "exclusion": {
                        "accepted": True,
                        "minhash_max_jaccard": exclusion["minhash_max_jaccard"],
                        "exact_max_jaccard": exclusion["exact_max_jaccard"],
                    },
                }
            )
        record["items_accepted"] = len(
            [x for x in accepted if x.get("generation_ref") == call_idx]
        )
        record["validation_failures"] = validation_failures
        generation_records.append(record)
    if len(accepted) < count:
        errors = [str(r.get("error")) for r in generation_records if r.get("error")]
        suffix = f"; errors: {errors[:3]}" if errors else ""
        raise GenerationError(
            f"generated only {len(accepted)} usable novel items of {count} "
            f"after {len(generation_records)} calls{suffix}"
        )
    return accepted[:count], generation_records, rejected


def summarize_ledger(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate request ledger rows by service for manifest reporting."""
    services: dict[str, dict[str, Any]] = {}
    for row in rows:
        svc = str(row.get("service") or "unknown")
        stat = services.setdefault(
            svc,
            {
                "attempts_total": 0,
                "responses_ok": 0,
                "failures": 0,
                "retries": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "latency_s": [],
                "pricing_bases": set(),
                "statuses": {},
            },
        )
        stat["attempts_total"] += 1
        status = row.get("status")
        stat["statuses"][str(status)] = stat["statuses"].get(str(status), 0) + 1
        if int(row.get("attempt") or 1) > 1:
            stat["retries"] += 1
        if status == 200 and row.get("ok"):
            stat["responses_ok"] += 1
        else:
            stat["failures"] += 1
        stat["tokens_in"] += int(row.get("tokens_in") or 0)
        stat["tokens_out"] += int(row.get("tokens_out") or 0)
        stat["cost_usd"] += float(row.get("cost_usd") or 0.0)
        if row.get("pricing_basis"):
            stat["pricing_bases"].add(str(row["pricing_basis"]))
        if row.get("latency_s") is not None:
            stat["latency_s"].append(float(row["latency_s"]))
    summary = {}
    for svc, stat in services.items():
        lat = stat.pop("latency_s")
        stat["pricing_bases"] = sorted(stat["pricing_bases"])
        stat["cost_usd"] = round(stat["cost_usd"], 8)
        stat["latency_mean_s"] = round(sum(lat) / len(lat), 4) if lat else None
        stat["latency_max_s"] = round(max(lat), 4) if lat else None
        summary[svc] = stat
    return summary


@dataclass
class PipelineConfig:
    output_dir: str
    run_id: str
    count: int = 12
    seed: int = 20261218
    max_workers: int = 4
    max_attempts: int = 3
    timeout_s: float = 240.0
    benchmark_paths: list[Path] = field(default_factory=list)
    generator: GeneratorConfig | None = None
    teachers: list[TeacherConfig] = field(default_factory=list)
    dns_overrides: dict[str, str] = field(default_factory=dict)
    score_agree_tol: float = DEFAULT_SCORE_AGREE_TOL
    disagree_tv: float = DEFAULT_DISAGREE_TV
    max_rounds: int = 3
    exclusion_threshold: float = NEAR_DUP_THRESHOLD


def public_config_summary(config: PipelineConfig) -> dict[str, Any]:
    gen = config.generator
    return {
        "schema_version": SCHEMA_VERSION,
        "count": config.count,
        "seed": config.seed,
        "max_workers": config.max_workers,
        "max_attempts": config.max_attempts,
        "timeout_s": config.timeout_s,
        "score_agree_tol": config.score_agree_tol,
        "disagree_tv_threshold": config.disagree_tv,
        "exclusion": {
            "ngram": NEAR_DUP_NGRAM,
            "num_perm": NEAR_DUP_NUM_PERM,
            "bands": NEAR_DUP_BANDS,
            "threshold": config.exclusion_threshold,
            "seed": NEAR_DUP_SEED,
        },
        "generator": None
        if gen is None
        else {
            "service": gen.service,
            "endpoint": sanitize_url(gen.endpoint),
            "model": gen.model,
            "pricing": {
                "input_per_million": gen.pricing.input_per_million,
                "output_per_million": gen.pricing.output_per_million,
                "basis": gen.pricing.basis,
            },
            "rate_limit_rps": gen.rate_limit_rps,
            "max_tokens": gen.max_tokens,
            "temperature": gen.temperature,
            "batch_size": gen.batch_size,
        },
        "teachers": [
            {
                "key": t.key,
                "family": t.family,
                "endpoint": sanitize_url(t.endpoint),
                "model": t.model,
                "pricing": {
                    "input_per_million": t.pricing.input_per_million,
                    "output_per_million": t.pricing.output_per_million,
                    "basis": t.pricing.basis,
                },
                "rate_limit_rps": t.rate_limit_rps,
            }
            for t in config.teachers
        ],
        "benchmark_files": [str(Path(p)) for p in config.benchmark_paths],
    }


def persist_run(
    output_dir: str,
    run_id: str,
    *,
    items: Sequence[Mapping[str, Any]],
    generation_records: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]],
    reconciled: Sequence[Mapping[str, Any]],
    disagreements: Sequence[Mapping[str, Any]],
    gold_queue: Sequence[Mapping[str, Any]],
    agreement_summary: Mapping[str, Any],
    exclusion_summary: Mapping[str, Any],
    ledger_rows: Sequence[Mapping[str, Any]],
    config_summary: Mapping[str, Any],
    model_metadata: Mapping[str, Any] | None,
    secret_values: Sequence[str] = (),
) -> dict[str, Any]:
    """Write all artifacts atomically, hash them and run a secret scan."""
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {
        "novel_items.jsonl": jsonl_text(items).encode("utf-8"),
        "generation_raw.jsonl": jsonl_text(generation_records).encode("utf-8"),
        "teacher_labels.jsonl": jsonl_text(labels).encode("utf-8"),
        "reconciled.jsonl": jsonl_text(reconciled).encode("utf-8"),
        "disagreements.jsonl": jsonl_text(disagreements).encode("utf-8"),
        "gold_adjudication_queue.jsonl": jsonl_text(gold_queue).encode("utf-8"),
        "rate_cost_ledger.jsonl": jsonl_text(ledger_rows).encode("utf-8"),
        "exclusion_report.json": (
            json.dumps(exclusion_summary, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n"
        ).encode("utf-8"),
        "agreement_summary.json": (
            json.dumps(agreement_summary, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n"
        ).encode("utf-8"),
        "RETENTION.json": (
            json.dumps(RETENTION_POLICY, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n"
        ).encode("utf-8"),
    }
    written: list[Path] = []
    for name, data in files.items():
        path = run_dir / name
        atomic_write_bytes(path, data)
        written.append(path)
    scan = scan_files_for_secrets(written, secret_values)
    artifacts = {path.name: sha256_file(path) for path in written}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": _utc_now(),
        "process_pid": os.getpid(),
        "python_version": sys.version.split()[0],
        "config": config_summary,
        "counts": {
            "novel_items": len(items),
            "generation_calls": len(generation_records),
            "teacher_label_records": len(labels),
            "reconciled": len(reconciled),
            "disagreements": len(disagreements),
            "gold_adjudication_queue": len(gold_queue),
            "ledger_attempts": len(ledger_rows),
        },
        "model_provenance": model_metadata,
        "exclusion": exclusion_summary,
        "agreement": agreement_summary,
        "rate_cost": summarize_ledger(ledger_rows),
        "artifacts": artifacts,
        "secret_scan": scan,
        "retention": RETENTION_POLICY,
        "gold_policy": {
            "teacher_consensus_is_gold": False,
            "gold_reserved": True,
            "adjudication_queue_file": "gold_adjudication_queue.jsonl",
        },
    }
    manifest_path = run_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    manifest_scan = scan_files_for_secrets([manifest_path], secret_values)
    if not manifest_scan["passed"]:
        raise SecretLeakError(f"secret scan failed on manifest: {manifest_scan}")
    if not scan["passed"]:
        raise SecretLeakError(f"secret scan failed on artifacts: {scan}")
    artifacts["manifest.json"] = sha256_file(manifest_path)
    sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(artifacts.items()))
    sums_path = run_dir / "SHA256SUMS"
    atomic_write_text(sums_path, sums)
    return {
        "run_dir": str(run_dir),
        "manifest": manifest,
        "artifacts": artifacts,
        "sha256sums": sha256_file(sums_path),
    }


def run_pipeline(
    config: PipelineConfig,
    *,
    transport: Any | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    secret_values: Sequence[str] = (),
) -> dict[str, Any]:
    """Run generation -> labeling -> reconciliation -> atomic persistence."""
    if config.generator is None:
        raise ValueError("config.generator is required")
    if not config.teachers:
        raise ValueError("at least one teacher is required")
    install_dns_overrides(config.dns_overrides)
    benchmark_index = build_benchmark_index(config.benchmark_paths)
    rate_limits = {config.generator.service: config.generator.rate_limit_rps}
    for teacher in config.teachers:
        rate_limits[teacher.key] = teacher.rate_limit_rps
    client = ApiClient(
        transport=transport,
        timeout=config.timeout_s,
        max_attempts=config.max_attempts,
        rate_limits=rate_limits,
    )
    items, generation_records, rejected = generate_novel_items(
        client,
        config.generator,
        config.count,
        config.seed,
        config.run_id,
        benchmark_index,
        max_rounds=config.max_rounds,
        exclusion_threshold=config.exclusion_threshold,
    )
    labels = label_items(client, items, config.teachers, max_workers=config.max_workers)
    reconciled, disagreements, gold_queue, agreement_summary = reconcile_items(
        items,
        labels,
        score_tol=config.score_agree_tol,
        tv_threshold=config.disagree_tv,
    )
    exclusion_summary = {
        "benchmark_files": benchmark_index.files,
        "benchmark_rows": benchmark_index.rows,
        "benchmark_sources": benchmark_index.sources,
        "benchmark_families": benchmark_index.families,
        "near_dup_parameters": {
            "ngram": NEAR_DUP_NGRAM,
            "num_perm": NEAR_DUP_NUM_PERM,
            "bands": NEAR_DUP_BANDS,
            "threshold": config.exclusion_threshold,
            "seed": NEAR_DUP_SEED,
        },
        "generated_seen": len(items)
        + len([r for r in rejected if r.get("reason") == "benchmark_exclusion"]),
        "accepted": len(items),
        "rejected_total": len(rejected),
        "rejected_by_reason": {
            reason: sum(1 for r in rejected if r.get("reason") == reason)
            for reason in sorted({str(r.get("reason")) for r in rejected}) or []
        },
        "rejected": rejected[:50],
        "exact_state_hits": sum(
            1
            for r in rejected
            if "exact_state" in (r.get("exclusion") or {}).get("reasons", [])
        ),
        "minhash_hits": sum(
            1
            for r in rejected
            if "minhash_near_duplicate" in (r.get("exclusion") or {}).get("reasons", [])
        ),
        "note": "novel generation forbids benchmark seeding; this report verifies exact and MinHash/LSH exclusion",
    }
    ledger_rows = client.ledger.snapshot()
    persisted = persist_run(
        config.output_dir,
        config.run_id,
        items=items,
        generation_records=generation_records,
        labels=labels,
        reconciled=reconciled,
        disagreements=disagreements,
        gold_queue=gold_queue,
        agreement_summary=agreement_summary,
        exclusion_summary=exclusion_summary,
        ledger_rows=ledger_rows,
        config_summary=public_config_summary(config),
        model_metadata=model_metadata,
        secret_values=secret_values,
    )
    failed_labels = [
        r
        for r in labels
        if not (
            isinstance(r.get("normalized"), Mapping) and r["normalized"].get("valid")
        )
    ]
    persisted["summary"] = {
        "run_dir": persisted["run_dir"],
        "counts": persisted["manifest"]["counts"],
        "failed_teacher_labels": len(failed_labels),
        "disagreement_rate": agreement_summary["disagreement_rate"],
        "secret_scan": persisted["manifest"]["secret_scan"],
        "artifacts": persisted["artifacts"],
        "rate_cost": persisted["manifest"]["rate_cost"],
        "exclusion": {
            k: exclusion_summary[k]
            for k in (
                "benchmark_rows",
                "benchmark_sources",
                "benchmark_families",
                "accepted",
                "rejected_total",
                "rejected_by_reason",
                "exact_state_hits",
                "minhash_hits",
            )
        },
    }
    return persisted


def rejection_reasons(exclusion_summary: Mapping[str, Any]) -> list[str]:
    return sorted(str(k) for k in (exclusion_summary.get("rejected_by_reason") or {}))
