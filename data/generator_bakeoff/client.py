"""Rate-limited chat client for the gateway, with fail-closed model gating.

Credentials come from the process environment (``LLM_BASE_URL``, ``LLM_API_KEY``) or
from an env file the caller names.  Neither value is ever logged, stored in a
result record, or included in an exception message: errors are reduced to a short
class name plus the HTTP status.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data.generator_allowlist import require_allowed_generator


def load_gateway_env(env_file: str | None) -> tuple[str, str]:
    """Return ``(chat_completions_url, api_key)``.  The caller must never print them."""
    values = {k: os.environ[k] for k in ("LLM_BASE_URL", "LLM_API_KEY") if os.environ.get(k)}
    if env_file:
        for line in Path(env_file).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                if k in ("LLM_BASE_URL", "LLM_API_KEY") and k not in values:
                    values[k] = v.strip().strip("\"'")
    missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY") if k not in values]
    if missing:
        raise RuntimeError(f"gateway configuration missing: {', '.join(missing)}")
    base = values["LLM_BASE_URL"].rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base + "/chat/completions", values["LLM_API_KEY"]


@dataclass
class CallResult:
    ok: bool
    content: str = ""
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1
    error: str | None = None
    attempt_log: list[dict[str, Any]] = field(default_factory=list)


class GatewayClient:
    """Chat client with a global concurrency cap, per-model spacing and a circuit breaker."""

    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        global_concurrency: int = 4,
        per_model_concurrency: int = 2,
        min_spacing_s: float = 0.25,
        timeout_s: float = 240.0,
        max_transport_attempts: int = 3,
        breaker_threshold: int = 6,
        shared_rate_file: str | None = None,
        shared_rate_per_s: float = 18.0,
        shared_rate_burst: float | None = None,
        no_shared_limiter: bool = False,
    ) -> None:
        self._url, self._key = url, api_key
        self._global = asyncio.Semaphore(global_concurrency)
        self._per_model: dict[str, asyncio.Semaphore] = {}
        self._per_model_n = per_model_concurrency
        self._spacing = min_spacing_s
        self._last_start: dict[str, float] = {}
        self._timeout = timeout_s
        self._max_attempts = max_transport_attempts
        self._breaker_threshold = breaker_threshold
        self._consecutive_failures: dict[str, int] = {}
        self.blocked: set[str] = set()
        self._shared_gate = None
        offline_fake = os.environ.get("KRINO_OFFLINE_FAKE_TRANSPORT") == "1"
        rate_file = shared_rate_file or os.environ.get("KRINO_SHARED_RATE_FILE")
        if no_shared_limiter and rate_file:
            raise RuntimeError("no_shared_limiter cannot be combined with a shared rate file")
        if rate_file and not no_shared_limiter and not offline_fake:
            from data.v3.shared_limit import SharedRateLimiter
            self._shared_gate = SharedRateLimiter(rate_file, shared_rate_per_s, shared_rate_burst).acquire
        elif not rate_file and not no_shared_limiter and not offline_fake:
            raise RuntimeError("shared limiter is required for real gateway clients")

    def _sem(self, model: str) -> asyncio.Semaphore:
        return self._per_model.setdefault(model, asyncio.Semaphore(self._per_model_n))

    def _post(self, body: bytes) -> dict[str, Any]:
        req = urllib.request.Request(
            self._url, data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        return json.load(urllib.request.urlopen(req, timeout=self._timeout))

    async def chat(self, model: str, prompt: str, *, max_tokens: int, temperature: float, extra: dict[str, Any] | None = None) -> CallResult:
        require_allowed_generator(model)
        if model in self.blocked:
            return CallResult(ok=False, error="circuit_open", attempts=0)
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **(extra or {}),
        }).encode()
        loop = asyncio.get_running_loop()
        log: list[dict[str, Any]] = []
        for attempt in range(1, self._max_attempts + 1):
            # Per-model slot first: a slow model must not hold global slots while it waits.
            async with self._sem(model), self._global:
                wait = self._last_start.get(model, 0.0) + self._spacing - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last_start[model] = time.monotonic()
                t0 = time.monotonic()
                try:
                    if self._shared_gate is not None:
                        await self._shared_gate()
                    resp = await loop.run_in_executor(None, self._post, body)
                    latency = time.monotonic() - t0
                    choice = resp["choices"][0]
                    usage = resp.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    self._consecutive_failures[model] = 0
                    log.append({"attempt": attempt, "status": 200, "latency_s": round(latency, 3)})
                    return CallResult(
                        ok=True,
                        content=choice["message"].get("content") or "",
                        finish_reason=choice.get("finish_reason"),
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                        reasoning_tokens=int(details.get("reasoning_tokens", 0)),
                        latency_s=latency, attempts=attempt, attempt_log=log,
                    )
                except urllib.error.HTTPError as exc:
                    err = f"http_{exc.code}"
                except (urllib.error.URLError, TimeoutError, OSError):
                    err = "network"
                except (KeyError, IndexError, json.JSONDecodeError):
                    err = "bad_response"
                log.append({"attempt": attempt, "status": err, "latency_s": round(time.monotonic() - t0, 3)})
            self._consecutive_failures[model] = self._consecutive_failures.get(model, 0) + 1
            if self._consecutive_failures[model] >= self._breaker_threshold:
                self.blocked.add(model)
                break
            await asyncio.sleep(2 ** attempt)
        return CallResult(ok=False, error=log[-1]["status"], attempts=len(log), attempt_log=log)
