"""Reproduce final matched-scale verification from repository artifacts."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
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
    with tempfile.TemporaryDirectory(prefix="krino-scale-verify-") as temporary:
        output = Path(temporary)
        run(
            verifier,
            *(relative(path) for path in raw),
            *common,
            "--out",
            str(output / "final_matched_4b_06b.verify.json"),
        )
        for scale in ("4b", "06b"):
            run(
                verifier,
                relative(RESULTS / f"final_{scale}_random.json"),
                relative(RESULTS / f"final_{scale}_hard.json"),
                *common,
                "--out",
                str(output / f"final_{scale}_pairwise.verify.json"),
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
            str(output / "final_matched_scale_comparison.json"),
        )

        def normalize(path: Path) -> str:
            return path.read_text().replace(str(output), str(RESULTS))

        def assert_json_close(actual: object, expected: object, path: str) -> None:
            if isinstance(expected, float):
                assert isinstance(actual, (int, float))
                assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12), (
                    path,
                    actual,
                    expected,
                )
            elif isinstance(expected, list):
                assert isinstance(actual, list) and len(actual) == len(expected), path
                for index, (left, right) in enumerate(
                    zip(actual, expected, strict=True)
                ):
                    assert_json_close(left, right, f"{path}[{index}]")
            elif isinstance(expected, dict):
                assert isinstance(actual, dict) and actual.keys() == expected.keys(), (
                    path
                )
                for key, value in expected.items():
                    assert_json_close(actual[key], value, f"{path}.{key}")
            else:
                assert actual == expected, (path, actual, expected)

        for name in (
            "final_matched_4b_06b.verify.json",
            "final_4b_pairwise.verify.json",
            "final_06b_pairwise.verify.json",
            "final_matched_scale_comparison.json",
        ):
            expected = RESULTS / name
            actual = output / name
            assert expected.is_file(), (expected, "missing committed report")
            assert_json_close(
                json.loads(normalize(actual)),
                json.loads(expected.read_text()),
                name,
            )
    run(
        relative(ROOT / "independent_recompute.py"), "--root", relative(ROOT), "--check"
    )
    run(relative(ROOT / "unique_scale_views.py"), "--root", relative(ROOT), "--check")
    run(relative(ROOT / "verify_provenance.py"), "--check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
