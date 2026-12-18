"""End-to-end CLI: plan then decide, and the fail-closed exits."""

from __future__ import annotations

import json
from pathlib import Path

from model.scripts.v3_batch_eval import main
from tests.v3_batch_fixtures import SPEC_DOC, prediction_rows, registry_doc, run_rows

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
    rep = tmp_path / "rep.json"
    assert (
        main(
            [
                "decide",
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
