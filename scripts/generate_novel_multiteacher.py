#!/usr/bin/env python3
"""Generate novel decision items and label them with multiple decision teachers.

Generation uses an ALCF-hosted chat model through an OpenAI-compatible
endpoint. The same generated items are labeled with local open Drex, commercial
Drex and Jev preview through their System One endpoints. Outputs are written
atomically to a caller-supplied output directory with a manifest, hashes, a
rate/cost ledger, an exclusion report and a secret scan.

Environment keys are read from the process environment or an optional env file;
they are never printed or serialized.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.novel_decisions import (  # noqa: E402
    GeneratorConfig,
    PipelineConfig,
    Pricing,
    TeacherConfig,
    run_pipeline,
    sanitize_url,
)
from data.novel_decisions import UrllibTransport  # noqa: E402


def load_env_file(path: str | None) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path:
        return values
    file_path = Path(path)
    if not file_path.exists():
        raise SystemExit(f"env file not found: {file_path}")
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        values[key] = value
    return values


def resolve_env(env_file: str | None) -> dict[str, str]:
    merged = dict(load_env_file(env_file))
    for key, value in os.environ.items():
        if value:
            merged[key] = value
    return merged


def parse_resolve(items: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in items or []:
        if ":" not in item:
            raise SystemExit(f"--resolve expects HOST:IP, got {item!r}")
        host, ip = item.rsplit(":", 1)
        mapping[host.strip()] = ip.strip()
    return mapping


def fetch_models_metadata(
    base_url: str, api_key: str, wanted: set[str]
) -> dict[str, Any]:
    """Read model metadata from /v1/models; never raises and never returns keys."""
    if not base_url:
        return {}
    url = base_url.rstrip("/") + "/v1/models"
    headers = {}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    try:
        request = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception as exc:  # metadata is optional provenance
        return {
            "endpoint": sanitize_url(url),
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }
    rows = payload.get("data", payload) if isinstance(payload, dict) else payload
    selected = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            if str(row.get("id")) in wanted:
                selected.append(
                    {
                        "id": row.get("id"),
                        "owned_by": row.get("owned_by"),
                        "api_standard": row.get("api_standard"),
                        "type": row.get("type"),
                        "capabilities": row.get("capabilities"),
                    }
                )
    return {
        "endpoint": sanitize_url(url),
        "models": selected,
        "total_models": len(rows) if isinstance(rows, list) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", default=os.environ.get("KRINO_TEACHER_OUTPUT_DIR")
    )
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--benchmark-dir", default=str(ROOT / "data" / "benchmarks"))
    parser.add_argument("--benchmark-file", action="append", default=[])
    parser.add_argument(
        "--resolve",
        action="append",
        default=[],
        help="HOST:IP DNS override for HTTP requests",
    )
    parser.add_argument("--generator-base-url", default=None)
    parser.add_argument("--generator-model", default="mistral-large-4")
    parser.add_argument("--generator-key-env", default="LLM_API_KEY")
    parser.add_argument("--generator-rate-rps", type=float, default=0.5)
    parser.add_argument("--generator-max-tokens", type=int, default=4096)
    parser.add_argument("--generator-batch-size", type=int, default=12)
    parser.add_argument("--local-drex-url", default=None)
    parser.add_argument("--local-drex-model", default="drex-v2.0")
    parser.add_argument("--local-drex-key-env", default="DREX_API_KEY")
    parser.add_argument("--local-drex-rate-rps", type=float, default=2.0)
    parser.add_argument("--rosetta-base-url", default=None)
    parser.add_argument("--commercial-drex-model", default="drex-v2.0")
    parser.add_argument("--rosetta-key-env", default="LLM_API_KEY")
    parser.add_argument("--commercial-drex-rate-rps", type=float, default=3.0)
    parser.add_argument("--typesafe-base-url", default=None)
    parser.add_argument("--jev-preview-model", default="jev-preview")
    parser.add_argument("--typesafe-key-env", default="TYPESAFE_API_KEY")
    parser.add_argument("--jev-preview-rate-rps", type=float, default=8.0)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--score-agree-tol", type=float, default=0.5)
    parser.add_argument("--disagree-tv", type=float, default=0.25)
    args = parser.parse_args()

    env = resolve_env(args.env_file)
    if not args.output_dir:
        raise SystemExit("--output-dir or KRINO_TEACHER_OUTPUT_DIR is required")
    generator_base = args.generator_base_url or env.get("LLM_BASE_URL")
    rosetta_base = args.rosetta_base_url or env.get("LLM_BASE_URL")
    typesafe_base = args.typesafe_base_url or env.get("TYPESAFE_BASE_URL")
    local_drex_url = args.local_drex_url or env.get("LOCAL_DREX_URL")
    for name, value in (
        ("generator-base-url/LLM_BASE_URL", generator_base),
        ("local-drex-url/LOCAL_DREX_URL", local_drex_url),
        ("rosetta-base-url/LLM_BASE_URL", rosetta_base),
        ("typesafe-base-url/TYPESAFE_BASE_URL", typesafe_base),
    ):
        if not value:
            raise SystemExit(f"missing {name}")

    benchmark_paths = [Path(args.benchmark_dir)] + [
        Path(p) for p in args.benchmark_file
    ]
    generator = GeneratorConfig(
        endpoint=generator_base.rstrip("/") + "/v1/chat/completions",
        model=args.generator_model,
        api_key=env.get(args.generator_key_env, ""),
        pricing=Pricing(0.0, 0.0, "free ALCF provider via Rosetta gateway"),
        rate_limit_rps=args.generator_rate_rps,
        service="generator",
        max_tokens=args.generator_max_tokens,
        batch_size=args.generator_batch_size,
    )
    teachers = [
        TeacherConfig(
            key="local_drex_v2",
            family="open_drex",
            endpoint=local_drex_url,
            model=args.local_drex_model,
            api_key=env.get(args.local_drex_key_env, ""),
            pricing=Pricing(0.0, 0.0, "local open-weight model; no metered API cost"),
            rate_limit_rps=args.local_drex_rate_rps,
        ),
        TeacherConfig(
            key="commercial_drex_v2",
            family="commercial_drex",
            endpoint=rosetta_base,
            model=args.commercial_drex_model,
            api_key=env.get(args.rosetta_key_env, ""),
            pricing=Pricing(0.0, 0.0, "price unpublished; token usage recorded only"),
            rate_limit_rps=args.commercial_drex_rate_rps,
        ),
        TeacherConfig(
            key="jev_preview",
            family="jev_preview",
            endpoint=typesafe_base,
            model=args.jev_preview_model,
            api_key=env.get(args.typesafe_key_env, ""),
            pricing=Pricing(
                0.042, 0.0, "published Jev standard input rate estimate; output free"
            ),
            rate_limit_rps=args.jev_preview_rate_rps,
        ),
    ]
    config = PipelineConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        count=args.count,
        seed=args.seed,
        max_workers=args.max_workers,
        max_attempts=args.max_attempts,
        timeout_s=args.timeout,
        benchmark_paths=benchmark_paths,
        generator=generator,
        teachers=teachers,
        dns_overrides=parse_resolve(args.resolve),
        score_agree_tol=args.score_agree_tol,
        disagree_tv=args.disagree_tv,
        max_rounds=args.max_rounds,
    )
    metadata = {
        "generator": fetch_models_metadata(
            generator_base, env.get(args.generator_key_env, ""), {args.generator_model}
        ),
        "teachers": {
            "commercial_drex_v2": fetch_models_metadata(
                rosetta_base,
                env.get(args.rosetta_key_env, ""),
                {args.commercial_drex_model},
            ),
            "jev_preview": fetch_models_metadata(
                typesafe_base,
                env.get(args.typesafe_key_env, ""),
                {args.jev_preview_model},
            ),
        },
    }
    secret_values = [
        env.get(k, "")
        for k in {
            args.generator_key_env,
            args.local_drex_key_env,
            args.rosetta_key_env,
            args.typesafe_key_env,
        }
    ]
    try:
        result = run_pipeline(
            config,
            transport=UrllibTransport(),
            model_metadata=metadata,
            secret_values=secret_values,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
        )
        return 1
    summary = result["summary"]
    print(
        json.dumps(
            {
                "status": "ok" if summary["failed_teacher_labels"] == 0 else "partial",
                **summary,
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return 0 if summary["failed_teacher_labels"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
