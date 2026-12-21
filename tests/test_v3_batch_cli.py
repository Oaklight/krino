"""End-to-end CLI: plan then decide, and the fail-closed exits."""

from __future__ import annotations

import json
from pathlib import Path

from model.scripts.v3_batch_eval import main
from model.scripts.v3_leakage_gate import main as gate_main
from tests.v3_batch_fixtures import (
    SPEC_DOC,
    leakage_rows,
    prediction_rows,
    registry_doc,
    run_rows,
)

BASE = {"choice": 0.5, "noul": 0.5, "score": 0.5, "tool_api": 0.5}


def test_plan_then_decide_round_trip(tmp_path: Path, capsys):
    spec_p, reg_p, man_p = (
        tmp_path / "spec.json",
        tmp_path / "reg.json",
        tmp_path / "man.json",
    )
    spec_p.write_text(json.dumps(SPEC_DOC))
    reg_p.write_text(json.dumps(registry_doc()))
    assert (
        main(
            [
                "plan",
                "--spec",
                str(spec_p),
                "--registry",
                str(reg_p),
                "--out",
                str(man_p),
                "--code-commit",
                "abc",
            ]
        )
        == 0
    )
    manifest = json.loads(man_p.read_text())
    again = tmp_path / "man2.json"
    main(
        [
            "plan",
            "--spec",
            str(spec_p),
            "--registry",
            str(reg_p),
            "--out",
            str(again),
            "--code-commit",
            "abc",
        ]
    )
    assert man_p.read_bytes() == again.read_bytes()

    pred, runs = tmp_path / "pred.jsonl", tmp_path / "runs.jsonl"
    acc = {"B0": BASE, "B1-replace": {**BASE, "choice": 0.8}}
    pred.write_text(
        "\n".join(
            json.dumps(r)
            for a, v in acc.items()
            for s in (0, 1, 2)
            for r in prediction_rows(a, s, acc=v)
        )
    )
    runs.write_text(
        "\n".join(json.dumps(r) for a in acc for r in run_rows(manifest, a, (0, 1, 2)))
    )
    rows_p, ref_p, prot_p, leak_p = (
        tmp_path / n for n in ("rows.jsonl", "ref.jsonl", "prot.txt", "leak.json")
    )
    rows_p.write_text("\n".join(json.dumps(r) for r in leakage_rows()))
    ref_p.write_text(
        json.dumps(
            {
                "id": "jev-1",
                "text": "an unrelated reference question about something else entirely in the bench",
            }
        )
    )
    prot_p.write_text("0" * 64 + "\n")
    gate_args = [
        "--rows",
        str(rows_p),
        "--spec",
        str(spec_p),
        "--registry",
        str(reg_p),
        "--jevbench-reference",
        str(ref_p),
        "--protected-state-hashes",
        str(prot_p),
        "--out",
        str(leak_p),
    ]
    assert gate_main(gate_args) == 0
    assert json.loads(leak_p.read_text())["result"] == "PASS"
    rep = tmp_path / "rep.json"
    assert (
        main(
            [
                "decide",
                "--leakage-report",
                str(leak_p),
                "--manifest",
                str(man_p),
                "--predictions",
                str(pred),
                "--runs",
                str(runs),
                "--out",
                str(rep),
            ]
        )
        == 0
    )
    report = json.loads(rep.read_text())
    assert (
        next(a for a in report["arms"] if a["arm_id"] == "B1-replace")["decision"]
        == "Promote"
    )
    assert report["summary"]["Promote"] == 1


def test_contract_violation_and_sealed_rows_exit_nonzero(tmp_path: Path, capsys):
    spec_p, reg_p, out = (
        tmp_path / "spec.json",
        tmp_path / "reg.json",
        tmp_path / "man.json",
    )
    spec_p.write_text(json.dumps(SPEC_DOC))
    reg = registry_doc()
    reg["batches"][1]["source_families"] = ["ARC"]
    reg_p.write_text(json.dumps(reg))
    assert (
        main(
            [
                "plan",
                "--spec",
                str(spec_p),
                "--registry",
                str(reg_p),
                "--out",
                str(out),
                "--code-commit",
                "abc",
            ]
        )
        == 2
    )
    assert "benchmark families" in capsys.readouterr().err and not out.exists()

    reg_p.write_text(json.dumps(registry_doc()))
    main(
        [
            "plan",
            "--spec",
            str(spec_p),
            "--registry",
            str(reg_p),
            "--out",
            str(out),
            "--code-commit",
            "abc",
        ]
    )
    rows = prediction_rows("B0", 0, acc=BASE)
    rows[0]["split"] = "heldout"
    pred, runs = tmp_path / "p.jsonl", tmp_path / "r.jsonl"
    pred.write_text("\n".join(json.dumps(r) for r in rows))
    runs.write_text("")
    assert (
        main(
            [
                "decide",
                "--manifest",
                str(out),
                "--predictions",
                str(pred),
                "--runs",
                str(runs),
                "--out",
                str(tmp_path / "x.json"),
            ]
        )
        == 2
    )
    assert "SealedDataError" in capsys.readouterr().err


def test_leakage_gate_cli_exits_nonzero_on_fail_and_on_relaxation(
    tmp_path: Path, capsys
):
    spec_p, reg_p = tmp_path / "spec.json", tmp_path / "reg.json"
    spec_p.write_text(json.dumps(SPEC_DOC))
    reg_p.write_text(json.dumps(registry_doc()))
    rows = leakage_rows() + [
        {
            **leakage_rows()[-1],
            "row_id": "stsb-test-00012",
            "text": "two short sentences about a quiet harbor at dawn",
        }
    ]
    rows_p, ref_p, prot_p = (
        tmp_path / "rows.jsonl",
        tmp_path / "ref.jsonl",
        tmp_path / "prot.txt",
    )
    rows_p.write_text("\n".join(json.dumps(r) for r in rows))
    ref_p.write_text(json.dumps({"id": "j", "text": "reference"}))
    prot_p.write_text("0" * 64)
    base = [
        "--rows",
        str(rows_p),
        "--spec",
        str(spec_p),
        "--registry",
        str(reg_p),
        "--jevbench-reference",
        str(ref_p),
        "--protected-state-hashes",
        str(prot_p),
    ]
    assert gate_main([*base, "--out", str(tmp_path / "o.json")]) == 1
    assert "stsb_sentinels" in capsys.readouterr().out
    assert (
        gate_main(
            [
                *base,
                "--tighten",
                "near_jaccard=0.95",
                "--out",
                str(tmp_path / "o2.json"),
            ]
        )
        == 2
    )
    assert "looser than the floor" in capsys.readouterr().err
    assert (
        gate_main(
            [
                *base,
                "--protected-state-hashes",
                str(tmp_path / "missing.txt"),
                "--out",
                str(tmp_path / "o3.json"),
            ]
        )
        == 2
    )


def test_leakage_gate_cli_binds_and_pins_the_protected_list_digest(
    tmp_path: Path, capsys
):
    from model.evaluation.v3_batch.hash_audit import digest

    spec_p, reg_p = tmp_path / "spec.json", tmp_path / "reg.json"
    spec_p.write_text(json.dumps(SPEC_DOC))
    reg_p.write_text(json.dumps(registry_doc()))
    rows_p, ref_p, prot_p = (
        tmp_path / "rows.jsonl",
        tmp_path / "ref.jsonl",
        tmp_path / "prot.txt",
    )
    rows_p.write_text("\n".join(json.dumps(r) for r in leakage_rows()))
    ref_p.write_text(
        json.dumps(
            {"id": "j", "text": "an unrelated reference about nothing else at all here"}
        )
    )
    prot_p.write_text("0" * 64 + "\n")
    base = [
        "--rows", str(rows_p), "--spec", str(spec_p), "--registry", str(reg_p),
        "--jevbench-reference", str(ref_p), "--protected-state-hashes", str(prot_p),
    ]  # fmt: skip
    good = digest({"0" * 64})
    out = tmp_path / "o.json"
    assert (
        gate_main([*base, "--expect-protected-state-sha256", good, "--out", str(out)])
        == 0
    )
    binding = json.loads(out.read_text())["binding"]
    assert binding["protected_state_hashes_sha256"] == good
    assert binding["protected_item_hashes_sha256"] == digest(set())
    assert (
        gate_main(
            [
                *base,
                "--expect-protected-state-sha256",
                "f" * 64,
                "--out",
                str(tmp_path / "o2.json"),
            ]
        )
        == 2
    )
    assert "is not the expected" in capsys.readouterr().err
    assert not (tmp_path / "o2.json").exists()
