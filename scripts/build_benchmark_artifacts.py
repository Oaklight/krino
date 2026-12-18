#!/usr/bin/env python3
"""Build Public Bench 1 and Krino Bench 1 with immutable manifests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.benchmark_artifacts import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
