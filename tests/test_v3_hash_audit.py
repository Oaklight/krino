"""Hash audit: intake-compatible item hashes, protected-list attribution, CLI."""

import json

import pytest

from model.evaluation.v3_batch import hash_audit as ha
from model.scripts import v3_hash_audit as cli

# Produced by data/intake/normalize.py@4f7cbc7 (norm_sha256, content_key) on these records.
VECTORS = [
    (
        {
            "state": "Plain state about invoices.",
            "question": {
                "type": "choice",
                "instructions": "Pick one.",
                "criteria": {"b": "second", "a": "first"},
            },
            "label": "a",
        },
        "eaf8b76e58a3f3151ec513d282daceb69689f2b0f7d1e7e995f22b9aa8777fed",
        "7937a18f3c75ed86c905ced093b940177b3ba3fac9b3c372c4c3e59618f4aeb4",
    ),
    (
        {
            "state": "Caf\u00e9  x\u00b2\u00a0+ 1\r\nline2\n\n\n\nend ",
            "question": {"type": "noul", "instructions": " Is it true?\u00a0"},
            "label": True,
        },
        "877f20a8fbfa323d45b0d77b7382842ad02e5370419b42ae9ea1448fdedacc68",
        "c21f548ca364f34dd4502eaf94768f92c5c8bc82a1e34a28fdb6b14a2b7a4cd3",
    ),
    (
        {
            "state": "Rate this.",
            "question": {
                "type": "score",
                "instructions": "Rate 1-5",
                "criteria": {"1": "poor", "2": "fair", "3": "good"},
            },
            "label": 2.0,
        },
        "50d6b50644b7ea51fd5f138ad089cd54e51498c75d9f6cad063eee9cd2bf64ba",
        "d20c0dd523e4400fe14c9df08fa6559a1052b6a8ed756acfc28ea1eef907ca01",
    ),
]


@pytest.mark.parametrize(("rec", "item", "content"), VECTORS)
def test_matches_intake_vectors(rec, item, content):
    assert ha.content_key(rec) == content
    assert ha.item_sha256(rec) == item


def test_normalisation_happens_inside_the_hash():
    rec = VECTORS[1][0]
    assert ha.item_sha256(rec) != ha.item_sha256(rec, normalise=False)
    assert ha.normalise_text(rec["state"]) == "Caf\u00e9 x2 + 1\nline2\n\nend"
    plain = VECTORS[0][0]
    assert ha.item_sha256(plain) == ha.item_sha256(plain, normalise=False)


def test_label_changes_the_item_hash_but_not_the_content_key():
    a, b = dict(VECTORS[0][0]), dict(VECTORS[0][0])
    b["label"] = "b"
    assert ha.content_key(a) == ha.content_key(b)
    assert ha.item_sha256(a) != ha.item_sha256(b)


def row(i, **kw):
    r = {
        "id": f"g{i}",
        "state": f"state number {i} about parcels",
        "question": {"type": "noul", "instructions": "True?"},
        "label": True,
    }
    r.update(kw)
    return r


def test_selfcheck_counts_mismatch_and_missing():
    rows = [row(1), row(2), row(3)]
    claimed = {"g1": ha.item_sha256(rows[0]), "g2": "0" * 64}
    out = ha.selfcheck(rows, claimed)
    assert (out["reproduced"], out["mismatched"], out["missing_claim"]) == (1, 1, 1)
    assert out["mismatched_ids"] == ["g2"]


def test_generated_audit_finds_protected_hits_and_overlap():
    rows = [row(1), row(2), row(3)]
    protected = {ha.item_sha256(rows[1])}
    out = ha.audit_generated(rows, protected, {"salvage": {ha.item_sha256(rows[2])}})
    assert out["protected_hit_count"] == 1 and out["protected_hits"] == ["g2"]
    assert out["overlap_with_salvage"] == 1 and out["distinct_hashes"] == 3


def test_generated_audit_flags_normalisation_sensitive_rows():
    sens = row(9, state="x\u00b2 and\u00a0more")
    out = ha.audit_generated([row(1), sens], set())
    assert out["normalisation_sensitive"] == 1


def test_generated_audit_counts_unhashable_rows():
    out = ha.audit_generated([row(1), {"id": "bad", "state": "s"}], set())
    assert out["unhashable"] == 1 and out["hashable"] == 1


def test_protected_hit_is_found_only_when_hashed_the_intake_way():
    rec = row(5, state="caf\u00e9\u00a0x\u00b2")
    protected = {ha.item_sha256(rec)}
    assert ha.audit_generated([rec], protected)["protected_hit_count"] == 1
    assert ha.item_sha256(rec, normalise=False) not in protected


def test_attribution_first_claim_residual_and_gap():
    a, b, c = row(1), row(2), row(3)
    jev = {
        "state": "jev state",
        "question": {"type": "choice", "instructions": "i"},
        "expected": "x",
    }
    protected = {ha.item_sha256(a), ha.item_sha256(b), "f" * 64}
    out = ha.attribute_protected(
        protected, {"one": [a, b], "two": [b, c], "jev": [jev]}
    )
    assert out["sources"]["one"]["first_claimed"] == 2
    assert out["sources"]["two"]["first_claimed"] == 0
    assert (
        out["sources"]["two"]["source_hashes_absent_from_list"] == 1
    )  # row c is unprotected
    assert out["sources"]["jev"]["source_hashes_absent_from_list"] == 1
    assert out["residual"] == 1 and out["residual_sample"] == ["f" * 64]
    assert out["explained"] == 2


def test_reference_record_reads_expected_and_rejects_unhashable():
    assert (
        ha.reference_record({"state": "s", "question": {"type": "t"}, "expected": "y"})[
            "label"
        ]
        == "y"
    )
    assert ha.reference_record({"state": "s", "question": {"type": "t"}}) is None
    assert ha.reference_record({"state": "s", "question": "nope", "label": 1}) is None


def test_seal_is_deterministic_and_covers_the_body():
    s1, s2 = ha.seal({"x": 1}), ha.seal({"x": 1})
    assert s1 == s2 and s1["intake_definition"] == ha.INTAKE_DEFINITION
    assert ha.seal({"x": 2})["report_sha256"] != s1["report_sha256"]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_cli_generated_clean_and_finding(tmp_path):
    gen = [row(1), row(2)]
    _write(tmp_path / "g.jsonl", gen)
    (tmp_path / "p.txt").write_text(ha.item_sha256(row(7)) + "\n")
    out = tmp_path / "r.json"
    assert (
        cli.main(
            [
                "generated",
                "--rows",
                str(tmp_path / "g.jsonl"),
                "--protected",
                str(tmp_path / "p.txt"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["protected_hit_count"] == 0
    (tmp_path / "p.txt").write_text(ha.item_sha256(gen[0]) + "\n")
    assert (
        cli.main(
            [
                "generated",
                "--rows",
                str(tmp_path / "g.jsonl"),
                "--protected",
                str(tmp_path / "p.txt"),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    assert json.loads(out.read_text())["finding"] is True


def test_cli_trace_reports_residual_and_v2_sources(tmp_path):
    held, legacy, other = (
        row(1, id="h1"),
        row(2, id="l1", split="test"),
        row(3, id="t1", split="train"),
    )
    _write(tmp_path / "v2.jsonl", [held, legacy, other])
    (tmp_path / "held.json").write_text(json.dumps({"ids": ["h1"]}))
    (tmp_path / "p.txt").write_text(
        "\n".join([ha.item_sha256(held), ha.item_sha256(legacy)]) + "\n"
    )
    out = tmp_path / "t.json"
    code = cli.main(
        [
            "trace",
            "--protected",
            str(tmp_path / "p.txt"),
            "--v2-corpus",
            str(tmp_path / "v2.jsonl"),
            "--heldout-ids",
            str(tmp_path / "held.json"),
            "--out",
            str(out),
        ]
    )
    rep = json.loads(out.read_text())
    assert code == 0 and rep["residual"] == 0
    assert rep["sources"]["v2_heldout_by_id"]["distinct_hashes"] == 1
    assert rep["sources"]["v2_legacy_nontrain_split"]["distinct_hashes"] == 1
    (tmp_path / "p.txt").write_text(ha.item_sha256(held) + "\n" + "e" * 64 + "\n")
    assert (
        cli.main(["trace", "--protected", str(tmp_path / "p.txt"), "--out", str(out)])
        == 1
    )


def test_cli_rejects_bad_arguments(tmp_path):
    (tmp_path / "p.txt").write_text("a\n")
    assert (
        cli.main(
            [
                "trace",
                "--protected",
                str(tmp_path / "p.txt"),
                "--source",
                "nopath",
                "--out",
                str(tmp_path / "o.json"),
            ]
        )
        == 2
    )
    assert (
        cli.main(
            [
                "trace",
                "--protected",
                str(tmp_path / "p.txt"),
                "--v2-corpus",
                "x",
                "--out",
                str(tmp_path / "o.json"),
            ]
        )
        == 2
    )


def test_protection_gap_reasons_and_candidate_overlap():
    held, ab, frac = (
        row(1, id="h"),
        row(2, id="x-abstain-y", provenance="execution"),
        row(3, id="f"),
    )
    frac["question"] = {"type": "score", "instructions": "r"}
    frac["label"] = 1.5
    protected = {ha.item_sha256(held)}
    cand = [row(9, state=ab["state"], id="c1", label=False), row(8, id="c2")]
    out = ha.protection_gap(
        [("heldout_id", held), ("heldout_id", ab), ("legacy_split", frac)],
        protected,
        {"cand": cand},
    )
    assert out["gap_rows"] == 2
    assert out["gap_by_basis_and_reason"] == {
        "heldout_id|abstention_constructed+provenance:execution": 1,
        "legacy_split|fractional_score": 1,
    }
    ov = out["candidate_overlap"]["cand"]
    assert ov["state_text"] == 1 and ov["item_hash"] == 0 and ov["content_key"] == 1


def test_cli_gap_finding_and_clean(tmp_path):
    held, ab = row(1, id="h1"), row(2, id="a-abstain-1")
    _write(tmp_path / "v2.jsonl", [held, ab, row(3, id="t", split="train")])
    (tmp_path / "held.json").write_text(json.dumps({"ids": ["h1", "a-abstain-1"]}))
    (tmp_path / "p.txt").write_text(ha.item_sha256(held) + "\n")
    _write(tmp_path / "c.jsonl", [row(7, id="c")])
    out = tmp_path / "g.json"
    args = [
        "gap",
        "--protected",
        str(tmp_path / "p.txt"),
        "--v2-corpus",
        str(tmp_path / "v2.jsonl"),
        "--heldout-ids",
        str(tmp_path / "held.json"),
        "--candidates",
        f"c={tmp_path / 'c.jsonl'}",
        "--out",
        str(out),
    ]
    assert cli.main(args) == 1 and json.loads(out.read_text())["gap_rows"] == 1
    (tmp_path / "p.txt").write_text(
        ha.item_sha256(held) + "\n" + ha.item_sha256(ab) + "\n"
    )
    assert cli.main(args) == 0
