"""Read-only Rosetta gateway model listing for generator provenance.

Prints a sanitised subset of /v1/models. The API key is read from the environment
and is never written or printed. This records identity, not licence or price:
the gateway reports no terms or free flag.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from data.v3.gateway import GATEWAY_HOST, TunnelTransport  # noqa: E402


def main() -> int:
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set")
    status, body = TunnelTransport().get("/v1/models", {"Authorization": f"Bearer {key}"}, timeout=30.0)
    payload = json.loads(body)
    data = payload.get("data", payload if isinstance(payload, list) else [])
    keep = {"id", "object", "created", "owned_by", "root", "parent"}
    models = [{k: v for k, v in m.items() if k in keep} for m in data]
    out = {
        "schema": "krino.v3.gateway_model_listing/v1",
        "gateway_host": GATEWAY_HOST,
        "http_status": status,
        "model_count": len(models),
        "models": sorted(models, key=lambda m: str(m.get("id"))),
        "evidence_limits": "Identity/availability only. No licence, price, free flag, provider ownership, or output terms is asserted by this endpoint.",
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
