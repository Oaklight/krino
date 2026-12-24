import json
import random

import pytest

from model.evaluation.v3_batch.leakage_gate import (
    check_near,
    near_pairs,
    parse_rows,
)
from model.evaluation.v3_batch.near_index import NearIndexError, ReusableNearPairIndex


def _rows(prefix, pool, texts):
    return parse_rows(
        json.dumps(
            {
                "row_id": f"{prefix}{i}",
                "pool": pool,
                "split": "train" if pool == "train" else "eval",
                "text": text,
            }
        )
        for i, text in enumerate(texts)
    )


def _sample():
    rng = random.Random(7)
    words = [f"w{i}" for i in range(80)]

    def sentence():
        return " ".join(rng.choice(words) for _ in range(rng.randint(4, 25)))

    base = [sentence() for _ in range(80)]
    left = _rows("l", "train", base)
    right_texts = [
        text if i % 4 else text.replace("w1", "w2", 1) for i, text in enumerate(base)
    ]
    right_texts += [sentence() for _ in range(30)]
    right = _rows("r", "eval", right_texts)
    return left, right


def test_reusable_index_keeps_recall_when_query_has_unknown_tokens():
    right = _rows("r", "eval", ["alpha beta gamma delta epsilon zeta eta theta"])
    left = _rows(
        "l",
        "train",
        [
            "alpha beta gamma delta epsilon zeta eta theta",  # identical, must be excluded by norm hash
            "alpha beta gamma delta epsilon zeta eta theta kappa lambda mu nu xi omicron",
            "tau upsilon phi chi psi omega",
        ],
    )
    index = ReusableNearPairIndex.build(right, 0.5, 5, workers=1)
    got = sorted((a, b, c) for b, a, c in index.query(left))
    assert got == near_pairs(left, right, 0.5, 5)


def test_reusable_index_matches_exact_near_pairs():
    left, right = _sample()
    for threshold in (0.5, 0.7, 0.9):
        expected = near_pairs(left, right, threshold, 5)
        index = ReusableNearPairIndex.build(right, threshold, 5, workers=1)
        got = sorted(
            (left_id, right_id, jaccard)
            for right_id, left_id, jaccard in index.query(left)
        )
        assert got == expected


def test_cache_reuses_pins_source_and_rebuilds_on_change(tmp_path):
    left, right = _sample()
    path = tmp_path / "near.idx"
    first = ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)
    assert not first.reused
    raw = path.read_bytes()
    second = ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)
    assert second.reused
    assert path.read_bytes() == raw
    assert second.query(left) == first.query(left)

    changed = _rows(
        "r", "eval", [row.norm for row in right][:-1] + ["completely different text"]
    )
    rebuilt = ReusableNearPairIndex.load_or_build(path, changed, 0.7, 5, workers=1)
    assert not rebuilt.reused
    assert path.read_bytes() != raw
    got = sorted(
        (left_id, right_id, value) for right_id, left_id, value in rebuilt.query(left)
    )
    assert got == near_pairs(left, changed, 0.7, 5)


def test_cache_fails_closed_when_corrupt(tmp_path):
    left, right = _sample()
    path = tmp_path / "near.idx"
    ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(data)
    with pytest.raises(NearIndexError, match="checksum"):
        ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)


def test_parallel_build_is_deterministic_and_matches_serial():
    left, right = _sample()
    serial = ReusableNearPairIndex.build(right, 0.7, 5, workers=1)
    parallel = ReusableNearPairIndex.build(right, 0.7, 5, workers=2)
    assert parallel.query(left) == serial.query(left)
    assert parallel.vocabulary == serial.vocabulary


def test_check_near_cached_preserves_exact_gate_result(tmp_path):
    left, right = _sample()
    rows = left + right
    criteria = {"near_jaccard": 0.7, "near_shingle_chars": 5}
    plain = check_near(rows, criteria)
    cached = check_near(rows, criteria, cache_path=tmp_path / "near.idx")
    assert cached["status"] == plain["status"]
    assert cached["violations"] == plain["violations"]
    assert cached["examples"] == plain["examples"]


def test_check_near_caches_only_stable_pool_and_preserves_result(tmp_path):
    left, _ = _sample()
    reference_texts = [row.norm for row in left[:20]]
    reference = [
        {
            **json.loads(json.dumps(row.__dict__)),
            "row_id": f"ref{i}",
            "pool": "external",
            "split": "protected_eval",
        }
        for i, row in enumerate(_rows("x", "external", reference_texts))
    ]
    dynamic = _rows("e", "eval", [left[0].norm, "a different short state"])
    rows = left + parse_rows(json.dumps(r) for r in reference) + dynamic
    criteria = {"near_jaccard": 0.7, "near_shingle_chars": 5}
    plain = check_near(rows, criteria)
    cache = tmp_path / "reference.idx"
    cached = check_near(
        rows, criteria, cache_path=cache, cache_pools=frozenset({"external"})
    )
    assert cached == plain
    first = cache.read_bytes()
    cached_again = check_near(
        rows, criteria, cache_path=cache, cache_pools=frozenset({"external"})
    )
    assert cached_again == plain
    assert cache.read_bytes() == first
