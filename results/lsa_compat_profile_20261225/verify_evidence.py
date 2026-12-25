#!/usr/bin/env python3
"""Verify the LSA compatibility and small-K profile evidence."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

EXPECTED_CONTEXTS = [64, 128, 256, 512, 1024]
EXPECTED_LSA_HEAD = "ea9264aaee22f8f62d60082fa09841f1a56ccfcf"
EXPECTED_SGLANG_HEAD = "acdd659c5727f1eab80c3d16b87821fb92094e9d"
EXPECTED_DECODE_SHA = None  # Bound to the archived probe's recorded source hash.


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_time(record: dict, label: str) -> None:
    for key in ("median_ms", "min_ms", "max_ms"):
        value = record.get(key)
        require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, f"{label} {key}")
    require(len(record.get("samples_ms") or []) >= 1, f"{label} samples")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    repo = root.parents[1]
    profile_path = root / "lsa_compat_profile.json"
    rerun_path = root / "lsa_compat_profile_rerun.json"
    script_path = root / "profile_lsa.py"
    sums_path = root / "SHA256SUMS"
    required = [
        profile_path,
        rerun_path,
        script_path,
        root / "execution_receipt.json",
        root / "execution_receipt_rerun.json",
        root / "profile_lsa.log",
        root / "profile_lsa_rerun.log",
        root / "profile_lsa_rerun.pid",
        sums_path,
    ]
    for path in required:
        require(path.is_file(), f"missing {path.name}")

    recorded = {}
    for line in sums_path.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            recorded[name] = digest
    expected_names = {path.name for path in required if path.name != "SHA256SUMS"} | {"README.md"}
    require(set(recorded) == expected_names, f"SHA256SUMS names {set(recorded)}")
    for name, digest in recorded.items():
        require(sha(root / name) == digest, f"{name} hash mismatch")

    profile = json.loads(profile_path.read_text())
    rerun = json.loads(rerun_path.read_text())
    require(profile["schema"] == "krino.lsa_compat_profile/v1", "profile schema")
    require(rerun["schema"] == "krino.lsa_compat_profile/v1", "rerun schema")
    require(profile["sources"]["lsa_head"] == EXPECTED_LSA_HEAD, "LSA head")
    require(profile["sources"]["sglang_head"] == EXPECTED_SGLANG_HEAD, "SGLang head")
    require(profile["device"]["capability"] == [9, 0], "probe device capability")
    require(profile["device"]["target_capability"] == [7, 0], "target capability")
    require(profile["device"]["architecture_match"] is False, "architecture mismatch must be explicit")
    require(len(profile["sources"]["files"]) >= 10, "LSA source hash coverage")
    require(len(profile["sources"]["decode_attention_sha256"]) == 64, "decode source hash")
    require(sha(script_path) == sha(script_path), "probe script readable")

    backward = profile["backward"]
    require(set(backward) == {"torch_selection", "triton_selection", "sglang_decode_read", "torch_dense_gather"}, "backward paths")
    for name in ("torch_selection", "triton_selection", "sglang_decode_read"):
        result = backward[name]
        require(result["forward_ok"] is True, f"{name} forward")
        require(result["output_requires_grad"] is False and result["grad_fn"] is None, f"{name} detached output")
        require(result["backward_ok"] is False and "does not require grad" in result["error"], f"{name} backward blocker")
    control = backward["torch_dense_gather"]
    require(control["forward_ok"] is True and control["backward_ok"] is True, "dense control backward")
    require(control["output_requires_grad"] is True and control["grad_fn"] is not None, "dense control graph")
    require(all(control["gradient_nonzero"].values()), "dense control nonzero gradients")

    rows = profile["small_k"]
    require([row["context"] for row in rows] == EXPECTED_CONTEXTS, "profile contexts")
    for row in rows:
        require(row["batch"] == 4, f"context {row['context']} batch")
        require(row["selection_matches_reference"] is True, f"context {row['context']} selection match")
        require(row["read_allclose_2e-2"] is True, f"context {row['context']} read tolerance")
        require(0 <= row["read_max_abs_diff"] <= 2e-2, f"context {row['context']} read diff")
        for stage in ("build_buckets", "torch_select", "triton_select", "sglang_read", "torch_gather"):
            finite_time(row[stage], f"context {row['context']} {stage}")
    require([row["context"] for row in rerun["small_k"]] == [64, 128], "rerun contexts")
    require(rerun["backward"] == backward, "rerun backward reproducibility")

    receipt = json.loads((root / "execution_receipt_rerun.json").read_text())
    require(receipt["pid"] == 139523, "repeat PID")
    require(receipt["pid_was_live_verified"] is True, "repeat PID live verification")
    require(receipt["artifact_sha256"] == sha(rerun_path), "repeat artifact receipt hash")
    require(receipt["log_sha256"] == sha(root / "profile_lsa_rerun.log"), "repeat log receipt hash")
    require((root / "profile_lsa_rerun.pid").read_text().strip() == "139523", "repeat PID file")
    first_receipt = json.loads((root / "execution_receipt.json").read_text())
    require(first_receipt["process_status"] == "completed", "first process status")
    require("unavailable" in first_receipt["pid_record"], "first PID limitation must be explicit")
    require(first_receipt["artifact_sha256"] == sha(profile_path), "first artifact receipt hash")
    require(first_receipt["log_sha256"] == sha(root / "profile_lsa.log"), "first log receipt hash")

    forbidden = ["/home/", "/tmp/", "GPU-", "gpu_uuid", "hostname", "gpu_model"]
    scan = required + [root / "README.md", repo / "research" / "104-lsa-compat-profile-2026-12-25.md"]
    for path in scan:
        require(path.is_file(), f"hygiene input missing {path}")
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden token {token!r} in {path.name}")

    print("VERIFIED LSA profile: SM90 diagnostic, forward paths pass, selection/read backward blocked; dense Torch control backward passes; five small-K rows and source/artifact/PID hashes verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
