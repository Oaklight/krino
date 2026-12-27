import json
import random

import pytest

from model.evaluation.v3_batch.leakage_gate import (
    check_near,
    near_pairs,
    parse_rows,
)
from model.evaluation.v3_batch import near_index as near_index_module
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
    assert got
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
    original = path.read_bytes()
    data = bytearray(original)
    data[-1] ^= 0x01
    path.write_bytes(data)
    with pytest.raises(NearIndexError, match="checksum"):
        ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)
    path.write_bytes(original[:20])
    with pytest.raises(NearIndexError, match="too short"):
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
    train_text = "alpha beta gamma delta epsilon zeta eta theta iota"
    reference_text = "alpha beta gamma delta epsilon zeta eta theta"
    eval_text = "alpha beta gamma delta epsilon zeta eta theta kappa"
    rows = [
        *parse_rows(
            json.dumps(
                {"row_id": "l0", "pool": "train", "split": "train", "text": train_text}
            )
            for _ in range(1)
        ),
        *parse_rows(
            json.dumps(
                {
                    "row_id": "r0",
                    "pool": "external",
                    "split": "protected_eval",
                    "text": reference_text,
                }
            )
            for _ in range(1)
        ),
        *parse_rows(
            json.dumps(
                {"row_id": "e0", "pool": "eval", "split": "eval", "text": eval_text}
            )
            for _ in range(1)
        ),
    ]
    criteria = {"near_jaccard": 0.7, "near_shingle_chars": 5}
    plain = check_near(rows, criteria)
    assert plain["violations"] > 0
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


def test_duplicate_row_id_across_pools_is_preserved(tmp_path):
    rows = parse_rows(
        json.dumps(row)
        for row in (
            {
                "row_id": "dup",
                "pool": "train",
                "split": "train",
                "text": "alpha beta gamma delta epsilon",
            },
            {
                "row_id": "dup",
                "pool": "eval",
                "split": "eval",
                "text": "alpha beta gamma delta zeta",
            },
            {
                "row_id": "dup",
                "pool": "abstention",
                "split": "abstention",
                "text": "alpha beta gamma delta eta",
            },
        )
    )
    train = [row for row in rows if row.pool == "train"]
    other = [row for row in rows if row.pool != "train"]
    path = tmp_path / "dup.idx"
    cached = check_near(
        rows, {"near_jaccard": 0.5, "near_shingle_chars": 5}, cache_path=path
    )
    assert cached == check_near(rows, {"near_jaccard": 0.5, "near_shingle_chars": 5})
    assert cached["violations"] > 0
    assert len(other) == 2 and len(train) == 1


def test_stale_format_version_rebuilds_instead_of_failing(tmp_path, monkeypatch):
    left, right = _sample()
    path = tmp_path / "near.idx"
    monkeypatch.setattr(near_index_module, "FORMAT_VERSION", 1)
    ReusableNearPairIndex.build(right, 0.7, 5, workers=1).save(path)
    monkeypatch.setattr(near_index_module, "FORMAT_VERSION", 2)
    rebuilt = ReusableNearPairIndex.load_or_build(path, right, 0.7, 5, workers=1)
    assert not rebuilt.reused
    got = sorted(
        (left_id, right_id, value) for right_id, left_id, value in rebuilt.query(left)
    )
    assert got
    assert got == near_pairs(left, right, 0.7, 5)
