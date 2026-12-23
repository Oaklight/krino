"""Bind executed runners, caches, and checkpoints to final raw artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROVENANCE = ROOT / "provenance"
RESULTS = ROOT / "results"
EXPECTED_RUNNERS = {
    "4b": "9aca4ebcd1239ecbd57646f795030a2c4d723c7b6ba92e6b6bf6a8b061ef4417",
    "06b": "44a30cd52fe15cf1d6d02e8eb9f65154168d3b3a95af4636317e62455f808add",
}
EXPECTED_MODELS = {
    "4b": ("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5", 2560),
    "06b": (
        "Qwen/Qwen3-Reranker-0.6B",
        "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        1024,
    ),
}
EXPECTED_CPU_RETRAIN_SHA256 = (
    "7aa3cabf05d218f59f1cf99f660db3bc3eb9a3eaa8ce91e7e9004faa9e0219fe"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.check == args.write:
        parser.error("choose exactly one of --check or --write")
    # The manifest covers every public provenance file except itself.
    manifest_lines = (PROVENANCE / "SHA256SUMS").read_text().splitlines()
    manifested = set()
    for line in manifest_lines:
        expected, relative = line.split("  ", 1)
        path = PROVENANCE / relative
        assert path.is_file(), path
        assert digest(path) == expected, (path, "provenance hash mismatch")
        manifested.add(relative)
    actual = {
        str(path.relative_to(PROVENANCE))
        for path in PROVENANCE.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    }
    assert manifested == actual, (manifested ^ actual, "unmanifested provenance file")

    runner_paths = {
        "4b": PROVENANCE / "code" / "extract_train_4b.py",
        "06b": PROVENANCE / "code" / "extract_train_eval_06b.py",
    }
    for scale, path in runner_paths.items():
        assert digest(path) == EXPECTED_RUNNERS[scale]

    raw = {
        scale: load_json(RESULTS / f"final_{scale}_random.json")
        for scale in ("4b", "06b")
    }
    checked_heads = 0
    checked_caches = 0
    for scale in ("4b", "06b"):
        model, revision, hidden = EXPECTED_MODELS[scale]
        metadata_by_arm = {
            (entry["representation"], entry["seed"]): entry
            for entry in raw[scale]["meta"]["heads"]
        }
        for representation in ("marker_local", "marker_causal", "tree"):
            cache_path = PROVENANCE / "caches" / scale / f"{representation}.npz"
            metadata_path = (
                PROVENANCE / "caches" / scale / f"{representation}.metadata.json"
            )
            metadata = load_json(metadata_path)
            cache_sha256 = digest(cache_path)
            assert metadata["cache_sha256"] == cache_sha256
            assert metadata["representation"] == representation
            assert metadata["model"] == model
            assert metadata["model_revision"] == revision
            assert metadata["dtype"] == "bfloat16"
            assert metadata["rows"] == 263
            assert metadata["hidden"] == hidden
            assert metadata["rows_sha256"] == raw[scale]["meta"]["train_rows_sha256"]
            assert metadata["runner_sha256"] == EXPECTED_RUNNERS[scale]
            checked_caches += 1
            for seed in (42, 43):
                head_path = (
                    PROVENANCE
                    / "heads"
                    / scale
                    / representation
                    / f"{representation}_s{seed}.pt"
                )
                sidecar = load_json(head_path.with_suffix(".json"))
                raw_metadata = metadata_by_arm[(representation, seed)]
                assert digest(head_path) == raw_metadata["sha256"]
                assert (
                    sidecar["cache_sha256"]
                    == cache_sha256
                    == raw_metadata["cache_sha256"]
                )
                assert sidecar["runner_sha256"] == EXPECTED_RUNNERS[scale]
                assert sidecar["model"] == model
                assert sidecar["model_revision"] == revision
                assert sidecar["rows_sha256"] == raw[scale]["meta"]["train_rows_sha256"]
                assert sidecar["hidden"] == hidden == raw_metadata["hidden"]
                assert sidecar["seed"] == seed
                assert sidecar["epochs"] == 5
                assert len(sidecar["history"]) == 5
                assert all(row["train_rows"] == 263 for row in sidecar["history"])
                assert sidecar["selection"] == "fixed_epochs_no_val_selection"
                checked_heads += 1
    assert checked_caches == 6 and checked_heads == 12

    retrain = load_json(PROVENANCE / "cpu-retraining" / "retrain-verification.json")
    assert retrain["status"] == "PASS"
    assert len(retrain["runs"]) == 12
    assert all(
        run["state_dict_exact"] and run["history_exact"] and run["metadata_exact"]
        for run in retrain["runs"]
    )
    assert all(not run["file_byte_identical"] for run in retrain["runs"])
    report = {
        "schema": "krino.matched_scale_provenance/verification-v1",
        "status": "PASS",
        "runners_verified": EXPECTED_RUNNERS,
        "caches_verified": checked_caches,
        "heads_verified": checked_heads,
        "cpu_retraining": {
            "status": retrain["status"],
            "runs": len(retrain["runs"]),
            "state_history_metadata_exact": True,
            "file_bytes_identical": False,
            "reason": "wall_s differs; model state, history, and registered metadata match",
        },
        "scope": "Checkpoint-backed evaluation and CPU head regeneration are reproducible from committed artifacts. GPU hidden-state extraction was not rerun in this verification.",
    }
    output = RESULTS / "final_provenance.verify.json"
    serialized = json.dumps(report, indent=2) + "\n"
    if args.check:
        assert output.is_file(), (output, "missing provenance report")
        assert output.read_text() == serialized, (output, "stale provenance report")
    else:
        output.write_text(serialized)
    print("PROVENANCE_PASS", checked_caches, "caches", checked_heads, "heads")
    print("CPU_RETRAIN_PASS", len(retrain["runs"]), "heads")
    print("REPORT", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
