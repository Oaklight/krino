"""Pinned gateway evidence fixtures; mutations target one validation rule at a time."""

from __future__ import annotations

import json
from pathlib import Path

PINNED = Path(__file__).resolve().parents[1] / "results/v3_production/shared/gateway_models_2026-12-24.json"


def write_gateway(path: Path, **changes) -> Path:
    path = Path(path)
    if changes:
        listing = json.loads(PINNED.read_text())
        listing.update(changes)
        path.write_text(json.dumps(listing, indent=1, sort_keys=True) + "\n")
    else:
        path.write_bytes(PINNED.read_bytes())
    return path
