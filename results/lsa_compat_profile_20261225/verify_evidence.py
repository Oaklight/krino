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
EXPECTED_EVIDENCE_PREFIX = "results/lsa_compat_profile_20261225"
EXPECTED_LSA_ROOT = f"{EXPECTED_EVIDENCE_PREFIX}/sources/lsa-sm70"
EXPECTED_SGLANG_ROOT = f"{EXPECTED_EVIDENCE_PREFIX}/sources/sglang/python"
EXPECTED_DECODE_PATH = "sglang/kernels/ops/attention/decode_attention.py"
EXPECTED_DEVICE_NAME = "generic CUDA device"
EXPECTED_RECEIPT_GPU = "generic CUDA device (model and device assignment not recorded)"
EXPECTED_LSA_SOURCE_FILES = {
    "lsa_sm70/__init__.py": "075dac97a52771b5ec4302152c94ee66b69524f5fc3380cd0f7c861849b70a3a",
    "lsa_sm70/backend.py": "4f1557553c351ee914a08736880238a1c40631b5e834077e63f45bc80555aab9",
    "lsa_sm70/backend_registry.py": "3e69b1e6deefabf23dd059f6a0ada4fdb30bd1b26b09834e9c56735c9847b21b",
    "lsa_sm70/budget.py": "5af22a06ca01003bc52e528d726d0588f0e33042d9e00263c233072b280244b1",
    "lsa_sm70/constants.py": "fc189e49b3ad4225ac5e1701ed25828c74db51889595217dcf76032c5f82b201",
    "lsa_sm70/design.py": "2001f9fb5ee0bf0dc42f6c550090f7a52e832016e9a49931d86951a5a14516d6",
    "lsa_sm70/index_space.py": "d957232a5bdba5070d6bc847bce1bae796b6a4641cd72d1135a2f8d3c4ab2957",
    "lsa_sm70/kernels.py": "f19619a172bf1419695148e2614788ffd3f3d4ff628fb6de222a28c843534614",
    "lsa_sm70/read.py": "a5d91d41dbe3911ead2351cd525845d17647e5f314e0cf7de148168797cfe6a5",
    "lsa_sm70/reference.py": "02832375ee76feb79ed3859bbc7183ab3978e41cd171af40492cec00748c7a5a",
    "lsa_sm70/selection.py": "0a63444a63b9cb0a8715f17260847a4a13f951814710e8d6513305eb403c41be",
    "lsa_sm70/ward.py": "396b3de33c2945abd9fb0969df6838c1047adb4b274c91785904c9ded7e92440",
}
EXPECTED_DECODE_SHA = "7a3b66ce3daabbb027efd860411cd9abe4b399b1f2cfc3ed5c6c01731eb9fa0a"
EXPECTED_PROFILE_SCRIPT_SHA = "270b19d4bc484d6fb0b43209ae4135f3a1607afe087760c117321af7d2d8e604"
EXPECTED_SUM_FILES = {
    "README.md",
    "execution_receipt.json",
    "execution_receipt_rerun.json",
    "lsa_compat_profile.json",
    "lsa_compat_profile_rerun.json",
    "profile_lsa.log",
    "profile_lsa.py",
    "profile_lsa_rerun.log",
    "profile_lsa_rerun.pid",
    "sources/lsa-sm70/LICENSE",
    "sources/sglang/LICENSE",
    f"sources/sglang/python/{EXPECTED_DECODE_PATH}",
    *{f"sources/lsa-sm70/{rel}" for rel in EXPECTED_LSA_SOURCE_FILES},
}
# Split so the verifier source itself does not trip repository hygiene scans.
FORBIDDEN_TOKENS = (
    "".join(("r", "b", "h", "101")),
    "".join(("cuda_", "visible_", "devices")),
    "".join(("h", "100")),
    "".join(("n", "vl")),
    "".join(("/", "home/")),
    "".join(("/", "tmp/")),
    "".join(("gpu_", "uuid")),
    "".join(("host", "name")),
    "".join(("gpu_", "model")),
    "".join(("workspace/", "source")),
)
FORBIDDEN_EXACT_TOKENS = ("".join(("GPU", "-")),)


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
    require(set(recorded) == EXPECTED_SUM_FILES, f"SHA256SUMS names {set(recorded)}")
    for name, digest in recorded.items():
        path = root / name
        require(path.is_file(), f"SHA256SUMS missing file {name}")
        require(sha(path) == digest, f"{name} hash mismatch")

    # Bind the committed probe script and bundled upstream source bytes to pinned digests.
    require(sha(script_path) == EXPECTED_PROFILE_SCRIPT_SHA, "profile_lsa.py pinned hash mismatch")
    for rel, expected_sha in EXPECTED_LSA_SOURCE_FILES.items():
        path = repo / EXPECTED_LSA_ROOT / rel
        require(path.is_file(), f"missing bundled LSA source {rel}")
        require(sha(path) == expected_sha, f"bundled LSA source hash mismatch: {rel}")
    decode_path = repo / EXPECTED_SGLANG_ROOT / EXPECTED_DECODE_PATH
    require(decode_path.is_file(), "missing bundled SGLang decode source")
    require(sha(decode_path) == EXPECTED_DECODE_SHA, "bundled decode source hash mismatch")

    profile = json.loads(profile_path.read_text())
    rerun = json.loads(rerun_path.read_text())
    require(profile["schema"] == "krino.lsa_compat_profile/v1", "profile schema")
    require(rerun["schema"] == "krino.lsa_compat_profile/v1", "rerun schema")
    for name, artifact in (("profile", profile), ("rerun", rerun)):
        require(artifact["sources"]["lsa_head"] == EXPECTED_LSA_HEAD, f"{name} LSA head")
        require(artifact["sources"]["sglang_head"] == EXPECTED_SGLANG_HEAD, f"{name} SGLang head")
        require(artifact["sources"]["lsa_root"] == EXPECTED_LSA_ROOT, f"{name} LSA source root")
        require(artifact["sources"]["sglang_root"] == EXPECTED_SGLANG_ROOT, f"{name} SGLang source root")
        require(artifact["sources"]["files"] == EXPECTED_LSA_SOURCE_FILES, f"{name} recorded LSA source hashes")
        require(artifact["sources"]["decode_attention_sha256"] == EXPECTED_DECODE_SHA, f"{name} recorded decode hash")
        require(artifact["device"]["name"] == EXPECTED_DEVICE_NAME, f"{name} sanitized device name")
    require(profile["device"]["capability"] == [9, 0], "probe device capability")
    require(profile["device"]["target_capability"] == [7, 0], "target capability")
    require(profile["device"]["architecture_match"] is False, "architecture mismatch must be explicit")
    require(rerun["device"] == profile["device"], "rerun device metadata")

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
    require(receipt["artifact"] == f"{EXPECTED_EVIDENCE_PREFIX}/lsa_compat_profile_rerun.json", "repeat artifact path")
    require(receipt["log"] == f"{EXPECTED_EVIDENCE_PREFIX}/profile_lsa_rerun.log", "repeat log path")
    require(receipt["pid_file"] == f"{EXPECTED_EVIDENCE_PREFIX}/profile_lsa_rerun.pid", "repeat PID path")
    require(receipt["gpu"] == EXPECTED_RECEIPT_GPU, "repeat sanitized device record")
    require((root / "profile_lsa_rerun.pid").read_text().strip() == "139523", "repeat PID file")
    first_receipt = json.loads((root / "execution_receipt.json").read_text())
    require(first_receipt["process_status"] == "completed", "first process status")
    require("unavailable" in first_receipt["pid_record"], "first PID limitation must be explicit")
    require(first_receipt["artifact_sha256"] == sha(profile_path), "first artifact receipt hash")
    require(first_receipt["log_sha256"] == sha(root / "profile_lsa.log"), "first log receipt hash")
    require(first_receipt["artifact"] == f"{EXPECTED_EVIDENCE_PREFIX}/lsa_compat_profile.json", "first artifact path")
    require(first_receipt["log"] == f"{EXPECTED_EVIDENCE_PREFIX}/profile_lsa.log", "first log path")
    require(first_receipt["gpu"] == EXPECTED_RECEIPT_GPU, "first sanitized device record")

    def source_files(directory: Path) -> list[Path]:
        return [
            path for path in sorted(directory.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
        ]

    scan = required + [root / "README.md", repo / "research" / "104-lsa-compat-profile-2026-12-25.md"]
    scan += source_files(repo / EXPECTED_LSA_ROOT)
    scan += source_files(repo / EXPECTED_SGLANG_ROOT)
    for path in scan:
        require(path.is_file(), f"hygiene input missing {path}")
        raw = path.read_text()
        text = raw.lower()
        for token in FORBIDDEN_TOKENS:
            require(token not in text, f"forbidden token {token!r} in {path.name}")
        for token in FORBIDDEN_EXACT_TOKENS:
            require(token not in raw, f"forbidden token {token!r} in {path.name}")

    print("VERIFIED LSA profile: SM90 diagnostic, bundled source bytes and probe script match pinned hashes, forward paths pass, selection/read backward blocked; dense Torch control backward passes; five small-K rows and source/artifact/PID hashes verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
