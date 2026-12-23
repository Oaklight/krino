"""Reproduce final matched-scale verification from repository artifacts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"


def run(*args: str) -> None:
    subprocess.run([sys.executable, "-I", *args], cwd=REPOSITORY, check=True)


def relative(path: Path) -> str:
    return str(path.relative_to(REPOSITORY))


def main() -> int:
    raw = [
        RESULTS / f"final_{name}.json"
        for name in ("4b_random", "4b_hard", "06b_random", "06b_hard")
    ]
    for path in raw:
        if not path.is_file():
            raise FileNotFoundError(path)
    source = DATA / "source_train_val.jsonl"
    verifier = relative(ROOT / "verify_scale_matched_corrected.py")
    common = ["--require-final", "--source-rows", relative(source)]
    run(
        verifier,
        *(relative(path) for path in raw),
        *common,
        "--out",
        relative(RESULTS / "final_matched_4b_06b.verify.json"),
    )
    for scale in ("4b", "06b"):
        run(
            verifier,
            relative(RESULTS / f"final_{scale}_random.json"),
            relative(RESULTS / f"final_{scale}_hard.json"),
            *common,
            "--out",
            relative(RESULTS / f"final_{scale}_pairwise.verify.json"),
        )
    run(
        relative(ROOT / "compare_matched_scales.py"),
        "--small-random",
        relative(RESULTS / "final_06b_random.json"),
        "--small-hard",
        relative(RESULTS / "final_06b_hard.json"),
        "--large-random",
        relative(RESULTS / "final_4b_random.json"),
        "--large-hard",
        relative(RESULTS / "final_4b_hard.json"),
        "--resamples",
        "5000",
        "--out",
        relative(RESULTS / "final_matched_scale_comparison.json"),
    )
    run(
        relative(ROOT / "independent_recompute.py"), "--root", relative(ROOT), "--check"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
