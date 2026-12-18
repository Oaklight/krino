"""V3 external-source intake: audit, normalise, quality-gate, label, report.

Nothing in this package downloads data. Adapters read files an operator has
already placed on disk, and every adapter is capped at a small row limit
unless the source inventory marks the licence as verified.
"""

from __future__ import annotations

TARGET_TOTAL = 20_000
TARGET_MIX = {"choice": 0.45, "noul": 0.30, "score": 0.25}
TASK_TYPES = tuple(TARGET_MIX)
