"""Plain-text report: real retained counts against the 20k targets."""

from __future__ import annotations

from typing import Any


def render(manifest: dict[str, Any]) -> str:
    t = manifest["targets"]
    lines = [
        f"mode: {manifest['mode']}  sample_only: {manifest['sample_only']}  gates_passed: {manifest['gates_passed']}",
        f"rows written: {manifest['rows_written']}  quarantined: {manifest['quarantined']}",
        "",
        f"{'type':8} {'target':>7} {'retained':>9} {'shortfall':>10}",
    ]
    total = 0
    for k, quota in t["quota"].items():
        got = manifest["retained_toward_target"].get(k, 0)
        total += got
        lines.append(f"{k:8} {quota:7d} {got:9d} {quota - got:10d}")
    lines.append(f"{'total':8} {t['total']:7d} {total:9d} {t['total'] - total:10d}")
    lines.append("")
    lines.append("quarantine by reason: " + (", ".join(f"{k}={v}" for k, v in sorted(manifest["quarantine_by_reason"].items())) or "none"))
    for name, g in manifest["gates"].items():
        lines.append(f"gate {name}: {'PASS' if g['passed'] else 'FAIL'}")
    if manifest["sample_only"]:
        lines.append("sample mode: no row counts toward the target")
    return "\n".join(lines)
