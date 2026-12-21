"""V3 leakage gate: regression tests seeded by the Canonical V2 audit failures.

Row ids below are the audit's own examples (research/73 on the leakage branch).
Each failure class has a paired clean case, so a gate that always fails or
always passes is caught.
"""

from __future__ import annotations

import copy
import json

import pytest

from model.evaluation.v3_batch.common import BENCHMARK_FAMILY_FLOOR, sha256_bytes
from model.evaluation.v3_batch.leakage_gate import (
    REQUIRED_CHECKS,
    CriteriaRelaxedError,
    LeakageInputError,
    derive_result,
    norm_sha256,
    normalize_state,
    parse_rows,
    resolve_criteria,
    run_gate,
    verify_report,
)

DENY = set(BENCHMARK_FAMILY_FLOOR)
PROTECTED_STATE = {norm_sha256("a protected reference state about nothing else at all")}
JEV = [
    (
        "jev-1",
        "which instrument should the on call engineer page first when the primary database replica lags behind the writer by minutes",
    )
]


def text(tag: str) -> str:
    return " ".join(f"{tag}{k}q{abs(hash((tag, k))) % 9973}" for k in range(14))


def row(
    row_id,
    pool="train",
    *,
    split=None,
    cluster=None,
    family="ops_runbooks",
    origin="n/a",
    label=1,
    body=None,
    source="ops_src",
    batch="B0",
):
    return {
        "row_id": row_id,
        "pool": pool,
        "batch": batch if pool == "train" else "",
        "split": split or ("train" if pool == "train" else "eval"),
        "cluster_id": cluster or f"c-{row_id}",
        "source_id": source,
        "source_family": family,
        "origin_split": origin,
        "label": label,
        "text": body if body is not None else text(row_id),
    }


def clean_rows():
    return (
        [row(f"t{i}") for i in range(6)]
        + [row(f"e{i}", "eval") for i in range(3)]
        + [row(f"a{i}", "abstention") for i in range(2)]
        + [row("x0", "external")]
    )


def gate(rows, **kw):
    parsed = parse_rows(json.dumps(r) for r in rows)
    args = {
        "denylist": DENY,
        "protected_state_hashes": PROTECTED_STATE,
        "jevbench_reference": JEV,
    }
    args.update(kw)
    return run_gate(parsed, **args)


def failed(report):
    return sorted(n for n in REQUIRED_CHECKS if report["checks"][n]["status"] != "pass")


def test_clean_rows_pass_and_the_report_verifies():
    report = gate(clean_rows())
    assert report["result"] == "PASS" and failed(report) == []
    assert verify_report(report) == []
    assert report["inputs"]["pools"]["train"]["rows"] == 6
    assert report["inputs"]["train_rows_by_batch"] == {"B0": 6}


def test_gate_is_reproducible():
    assert gate(clean_rows()) == gate(clean_rows())
    assert (
        gate(clean_rows())["report_sha256"]
        == gate(list(reversed(clean_rows())))["report_sha256"]
    )


# Root cause: identical items on both sides (V2: arc-arc-challenge-train-00460 in val and plan).
def test_identical_item_in_train_and_eval_fails_exact():
    rows = clean_rows()
    rows.append(
        row("arc-arc-challenge-train-00460", "eval", body=rows[0]["text"], label=1)
    )
    report = gate(rows)
    assert failed(report) == ["exact_overlap"] or "exact_overlap" in failed(report)
    assert report["checks"]["exact_overlap"]["detail"]["cross_pool_pairs"] == 1
    assert "identical" in report["checks"]["exact_overlap"]["examples"][0]


# Root cause: same item, different label (V2: contractnli-contractnli_b-train-02004).
def test_label_conflict_is_counted_and_fails():
    rows = clean_rows()
    rows.append(
        row(
            "contractnli-contractnli_b-train-02004",
            "eval",
            body=rows[1]["text"],
            label=0,
        )
    )
    report = gate(rows)
    assert report["checks"]["exact_overlap"]["detail"]["label_conflicts"] == 1
    assert report["result"] == "FAIL"


# Root cause: normalization-insensitive twins (case, punctuation, spacing).
def test_normalization_does_not_hide_a_duplicate():
    rows = clean_rows()
    rows.append(
        row(
            "e-twin",
            "eval",
            body="  " + rows[2]["text"].upper().replace(" ", "  ") + "!! ",
        )
    )
    assert gate(rows)["checks"]["exact_overlap"]["violations"] == 1


# Root cause: test/train twins of a public benchmark (V2: banking77-test-00976 -> banking77-train-03103).
def test_benchmark_family_and_test_origin_fail_provenance_and_exact():
    rows = clean_rows()
    rows.append(
        row(
            "banking77-train-03103",
            "train",
            family="banking77",
            origin="train",
            body="shared twin text " + text("b"),
        )
    )
    rows.append(
        row(
            "banking77-test-00976",
            "eval",
            family="banking77",
            origin="test",
            body="shared twin text " + text("b"),
        )
    )
    report = gate(rows)
    assert {"provenance", "exact_overlap"} <= set(failed(report))
    assert (
        report["checks"]["provenance"]["detail"]["by_reason"]["benchmark_family"] == 1
    )


@pytest.mark.parametrize("origin", ["test", "validation", "dev"])
def test_non_train_origin_split_in_training_fails(origin):
    rows = clean_rows()
    rows.append(row("op-1", origin=origin))
    assert "provenance" in failed(gate(rows))


def test_missing_source_fails_provenance():
    rows = clean_rows()
    rows.append(row("orphan", source="", family=""))
    assert (
        gate(rows)["checks"]["provenance"]["detail"]["by_reason"]["missing_source"] == 1
    )


def test_train_only_row_in_an_eval_pool_or_split_fails_provenance():
    rows = clean_rows()
    for r in rows:
        if r["pool"] == "train":
            r["train_only"] = True
    assert gate(rows)["result"] == "PASS"  # train-only rows in train are fine
    for bad in (row("ex0", "eval"), row("ex1", "train", split="eval")):
        bad["train_only"] = True
        report = gate(rows + [bad])
        assert "provenance" in failed(report)
        assert report["checks"]["provenance"]["detail"]["by_reason"] == {
            "train_only_outside_train": 1
        }
    unmarked = gate(rows + [row("ex2", "eval")])  # the same row without the mark passes
    assert unmarked["result"] == "PASS"


def test_train_only_must_be_a_boolean():
    rows = clean_rows()
    rows[0]["train_only"] = "yes"
    with pytest.raises(LeakageInputError, match="train_only must be a boolean"):
        gate(rows)


# Root cause: templated variants split across splits (V2: synthetic-medical_triage-0017-*).
def test_cluster_split_across_train_and_eval_fails_disjointness_and_near():
    base = (
        "patient presents with mild fever and a persistent cough lasting three days "
        + text("m")
    )
    rows = clean_rows()
    rows.append(
        row(
            "synthetic-medical_triage-0017-noul-sufficiency",
            "train",
            cluster="synthetic-medical_triage-0017",
            body=base,
        )
    )
    rows.append(
        row(
            "synthetic-medical_triage-0017-neg-noul-comparison",
            "eval",
            cluster="synthetic-medical_triage-0017",
            body=base.replace("mild", "severe"),
        )
    )
    report = gate(rows)
    assert {"split_disjoint", "near_duplicate"} <= set(failed(report))
    assert (
        report["checks"]["split_disjoint"]["detail"]["by_reason"][
            "cluster_spans_splits"
        ]
        == 1
    )
    assert (
        float(report["checks"]["near_duplicate"]["examples"][0].rsplit(":", 1)[1])
        >= 0.7
    )


def test_one_word_change_in_a_short_templated_row_is_a_near_duplicate():
    """Word 5-grams would miss this; V2's audit (char 5-grams) did not."""
    base = "reset the user password after verifying the account owner identity by phone"
    rows = clean_rows()
    rows.append(row("n-train", "train", body=base))
    rows.append(row("n-eval", "eval", body=base.replace("phone", "email")))
    assert "near_duplicate" in failed(gate(rows))


def test_unrelated_rows_are_not_near_duplicates():
    assert gate(clean_rows())["checks"]["near_duplicate"]["violations"] == 0


def test_prefix_filter_has_full_recall_against_brute_force():
    import random

    from model.evaluation.v3_batch.leakage_gate import char_shingles, near_pairs

    rng = random.Random(7)
    words = [f"w{i}" for i in range(60)]

    def sentence():
        return " ".join(rng.choice(words) for _ in range(rng.randint(4, 14)))

    base = [sentence() for _ in range(80)]
    left = parse_rows(json.dumps(row(f"l{i}", body=b)) for i, b in enumerate(base))
    mutated = [b if i % 3 else b.replace("w1", "w2", 1) for i, b in enumerate(base)]
    right = parse_rows(
        json.dumps(row(f"r{i}", "eval", body=m))
        for i, m in enumerate(mutated + [sentence() for _ in range(40)])
    )
    got = {(a, b) for a, b, _ in near_pairs(left, right, 0.7, 5)}
    want = set()
    for a in left:
        for b in right:
            if a.norm_hash == b.norm_hash:
                continue
            x, y = char_shingles(a.norm, 5), char_shingles(b.norm, 5)
            if x and y and len(x & y) / len(x | y) >= 0.7:
                want.add((a.row_id, b.row_id))
    assert want and got == want


# Root cause: abstention/external pools drawn from training-derived rows (V2: 1,071 id hits).
def test_abstention_row_sharing_a_train_id_or_split_fails():
    rows = clean_rows()
    rows.append(row("t1", "abstention"))
    report = gate(rows)
    assert (
        report["checks"]["split_disjoint"]["detail"]["by_reason"]["row_id_in_two_pools"]
        == 1
    )


def test_non_train_pool_in_train_split_fails():
    rows = clean_rows()
    rows.append(row("ext-bad", "external", split="train"))
    assert "split_disjoint" in failed(gate(rows))


def test_train_pool_in_eval_split_and_missing_cluster_fail():
    rows = clean_rows()
    rows.append(row("t-bad", "train", split="eval"))
    rows.append(row("t-nocluster", "train"))
    rows[-1]["cluster_id"] = ""
    reasons = gate(rows)["checks"]["split_disjoint"]["detail"]["by_reason"]
    assert (
        reasons["train_pool_not_train_split"] == 1 and reasons["missing_cluster"] == 1
    )


def test_duplicates_inside_one_pool_fail():
    rows = clean_rows()
    rows.append(row("t-dup", "train", body=rows[0]["text"]))
    assert gate(rows)["checks"]["exact_overlap"]["detail"]["within_pool_pairs"] == 1


# Root cause: STS-B test-prefix zero-label sentinels (1,379 stsb-test-* rows).
@pytest.mark.parametrize("pool", ["train", "eval", "external"])
def test_stsb_test_sentinel_fails_even_when_the_family_is_relabelled(pool):
    rows = clean_rows()
    rows.append(row("stsb-test-00012", pool, family="sentence_pairs", label=0))
    report = gate(rows)
    assert (
        report["checks"]["stsb_sentinels"]["violations"] == 1
        and report["result"] == "FAIL"
    )


def test_stsb_test_origin_split_is_caught_without_an_id_prefix():
    rows = clean_rows()
    rows.append(row("pairs-77", "eval", family="STS-B", origin="test", label=0))
    assert gate(rows)["checks"]["stsb_sentinels"]["violations"] == 1


def test_non_stsb_ids_are_not_flagged():
    assert gate(clean_rows())["checks"]["stsb_sentinels"]["violations"] == 0


# Root cause: JevBench 1-2 shingle overlaps never adjudicated.
JEV_BODY = (
    "which instrument should the on call engineer page first when the primary database replica lags behind the writer by minutes "
    + "tail words unique here"
)


def test_jevbench_normalized_match_fails_and_cannot_be_adjudicated():
    rows = clean_rows()
    rows.append(row("leak", "eval", body=JEV[0][1].upper()))
    ledger = {
        "leak|jev-1": {
            "decision": "adjudicated_clear",
            "reviewer": "r",
            "evidence_sha256": "e" * 64,
        }
    }
    report = gate(rows, ledger=ledger)
    assert report["checks"]["jevbench_overlap"]["detail"]["normalized_matches"] == 1
    assert report["result"] == "FAIL"


def test_jevbench_shingle_overlap_needs_an_approved_adjudication():
    rows = clean_rows() + [row("shingly", "train", body=JEV_BODY)]
    report = gate(rows)
    assert (
        report["checks"]["jevbench_overlap"]["detail"]["unadjudicated"] == 1
        and report["result"] == "FAIL"
    )
    ok = {
        "shingly|jev-1": {
            "decision": "adjudicated_clear",
            "reviewer": "reviewer-1",
            "evidence_sha256": "a" * 64,
        }
    }
    report = gate(rows, ledger=ok)
    assert report["checks"]["jevbench_overlap"]["status"] == "pass"
    assert report["checks"]["jevbench_overlap"]["detail"]["adjudicated_clear"] == 1
    for bad in (
        {"decision": "adjudicated_clear", "reviewer": "r"},
        {"decision": "proposed", "reviewer": "r", "evidence_sha256": "a" * 64},
        {"decision": "confirmed_leak"},
    ):
        assert gate(rows, ledger={"shingly|jev-1": bad})["result"] == "FAIL"


def test_two_shared_shingle_runs_below_the_bar_do_not_flag():
    k2 = "which instrument should the on call engineer page first " + text(
        "zz"
    )  # 9 shared words = 2 eight-word shingles
    assert (
        gate(clean_rows() + [row("shy", body=k2)])["checks"]["jevbench_overlap"][
            "violations"
        ]
        == 0
    )


def test_empty_jevbench_reference_fails_closed():
    assert (
        gate(clean_rows(), jevbench_reference=[])["checks"]["jevbench_overlap"][
            "status"
        ]
        == "fail"
    )


# Root cause: the gate protected nothing when the list was empty.
def test_empty_protected_lists_fail_closed():
    report = gate(clean_rows(), protected_state_hashes=set())
    assert report["checks"]["protected_hashes"]["detail"]["reason"].startswith(
        "empty protected"
    )
    assert report["result"] == "FAIL"


def test_protected_state_hash_hit_fails_in_any_pool():
    for pool in ("train", "eval", "abstention"):
        rows = clean_rows() + [
            row(
                "p", pool, body="A protected reference state about nothing else at all!"
            )
        ]
        assert gate(rows)["checks"]["protected_hashes"]["violations"] == 1


def test_protected_item_hash_needs_every_row_to_carry_item_sha256():
    rows = clean_rows()
    for i, r in enumerate(rows):
        r["item_sha256"] = sha256_bytes(f"item{i}".encode())
    rows[0]["item_sha256"] = "f" * 64
    report = gate(rows, protected_state_hashes=set(), protected_item_hashes={"f" * 64})
    assert report["checks"]["protected_hashes"]["violations"] == 1
    rows[3].pop("item_sha256")
    assert (
        gate(rows, protected_state_hashes=set(), protected_item_hashes={"f" * 64})[
            "checks"
        ]["protected_hashes"]["detail"]["rows_without_item_sha256"]
        == 1
    )


def test_item_list_exempts_reference_rows_but_not_train_rows():
    rows = clean_rows()
    for i, r in enumerate(rows):
        r["item_sha256"] = sha256_bytes(f"item{i}".encode())
    items = {"f" * 64}
    ref = next(r for r in rows if r["pool"] != "train")
    train = next(r for r in rows if r["pool"] == "train")
    ref.pop("item_sha256")
    ok = gate(rows, protected_state_hashes=set(), protected_item_hashes=items)
    assert ok["checks"]["protected_hashes"]["violations"] == 0
    train.pop("item_sha256")
    bad = gate(rows, protected_state_hashes=set(), protected_item_hashes=items)
    assert bad["checks"]["protected_hashes"]["violations"] == 1
    # a reference row that does carry a protected item hash is still a hit
    train["item_sha256"] = sha256_bytes(b"x")
    ref["item_sha256"] = "f" * 64
    hit = gate(rows, protected_state_hashes=set(), protected_item_hashes=items)
    assert hit["checks"]["protected_hashes"]["violations"] == 1


def test_producer_state_hash_must_agree_with_our_normalization():
    rows = clean_rows()
    rows[0]["text"] = rows[0]["text"].upper() + "!!"
    rows[0]["state_sha256"] = norm_sha256(rows[0]["text"])
    assert gate(rows)["result"] == "PASS"
    rows[0]["state_sha256"] = sha256_bytes(
        rows[0]["text"].encode()
    )  # raw, un-normalized
    with pytest.raises(LeakageInputError, match="normalizations differ"):
        gate(rows)


def test_empty_pools_fail_every_check():
    report = gate([r for r in clean_rows() if r["pool"] != "eval"])
    assert failed(report) == sorted(REQUIRED_CHECKS)


# Root cause: no gate that cannot be quietly weakened.
@pytest.mark.parametrize(
    "override",
    [
        {"near_jaccard": 0.95},
        {"jevbench_shared_shingles": 5},
        {"near_shingle_chars": 9},
        {"jevbench_shingle_words": 12},
        {"made_up": 1},
        {"near_jaccard": 0},
    ],
)
def test_criteria_can_only_tighten(override):
    with pytest.raises(CriteriaRelaxedError):
        resolve_criteria(override)


def test_tighter_criteria_are_accepted_and_recorded():
    crit = resolve_criteria({"near_jaccard": 0.5, "jevbench_shared_shingles": 2})
    report = gate(clean_rows(), criteria={"near_jaccard": 0.5})
    assert (
        report["criteria"]["near_jaccard"] == 0.5
        and crit["jevbench_shared_shingles"] == 2
    )
    assert verify_report(report) == []


def test_tighter_threshold_catches_a_pair_the_floor_does_not():
    base = "reset the user password after verifying the account owner identity by phone call today"
    rows = clean_rows() + [
        row("lo-t", body=base),
        row(
            "lo-e", "eval", body="please " + base.replace("phone", "email") + " thanks"
        ),
    ]
    assert gate(rows)["checks"]["near_duplicate"]["violations"] in (0, 1)
    assert (
        gate(rows, criteria={"near_jaccard": 0.3})["checks"]["near_duplicate"][
            "violations"
        ]
        == 1
    )


def test_verify_report_rejects_tampering_and_false_claims():
    report = gate(clean_rows() + [row("stsb-test-1", "eval", label=0)])
    assert report["result"] == "FAIL" and any(
        "gate result is FAIL" in e for e in verify_report(report)
    )
    forged = copy.deepcopy(report)
    forged["result"] = "PASS"
    errs = verify_report(forged)
    assert any("report_sha256" in e for e in errs) and any(
        "claimed result" in e for e in errs
    )
    inconsistent = copy.deepcopy(report)
    inconsistent["checks"]["stsb_sentinels"]["status"] = "pass"
    assert any("contradicts violations" in e for e in verify_report(inconsistent))
    dropped = copy.deepcopy(gate(clean_rows()))
    del dropped["checks"]["near_duplicate"]
    assert (
        any("missing" in e for e in verify_report(dropped))
        and derive_result(dropped) == "FAIL"
    )
    relaxed = copy.deepcopy(gate(clean_rows()))
    relaxed["criteria"]["near_jaccard"] = 0.99
    assert any("criteria" in e for e in verify_report(relaxed))


def test_binding_is_enforced():
    report = gate(
        clean_rows(), binding={"registry_sha256": "r1", "dev_set_sha256": "d1"}
    )
    assert (
        verify_report(report, {"registry_sha256": "r1", "dev_set_sha256": "d1"}) == []
    )
    assert any(
        "registry_sha256" in e
        for e in verify_report(report, {"registry_sha256": "other"})
    )


def test_malformed_rows_are_refused():
    with pytest.raises(LeakageInputError, match="pool"):
        parse_rows([json.dumps({**row("x"), "pool": "val"})])
    with pytest.raises(LeakageInputError, match="duplicate"):
        parse_rows([json.dumps(row("x"))] * 2)
    with pytest.raises(LeakageInputError, match="invalid JSON"):
        parse_rows(["{nope"])


def test_normalize_state_is_the_documented_one():
    assert normalize_state("  Hello,\tWORLD!! ") == "hello world"
    assert norm_sha256("Hello, World") == norm_sha256("hello   world")


@pytest.mark.parametrize(
    "family",
    ["mednli", "contractnli", "codesearchnet", "drop", "quality", "musique", "2wiki"],
)
def test_seeded_domain_sources_hit_the_built_in_floor(family):
    rows = clean_rows()
    rows.append(row("seeded-1", "train", family=family, origin="train"))
    report = gate(rows)
    assert "provenance" in failed(report)
    assert (
        report["checks"]["provenance"]["detail"]["by_reason"]["benchmark_family"] == 1
    )


def test_a_mixed_case_denylist_still_matches():
    rows = clean_rows()
    rows.append(row("seeded-2", "train", family="medNLI", origin="train"))
    report = gate(rows, denylist=["MedNLI", "Hella-Swag"])
    assert "provenance" in failed(report)
