"""R5 Noul/Choice-only task-scoped PASS after independent audit binding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NC = ROOT / "results/calibration/r5_noul_choice_v3"
REPORT = NC / "reports/gate_noul_choice_task_scoped_report.json"
AUDIT = NC / "reports/r5_noul_choice_task_scoped_independent_audit.json"
CAL = NC / "manifests/calibration_manifest.json"
EVAL = NC / "manifests/eval_manifest.json"


def _digest(d):
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def test_nc_bound_manifests_and_audit_hashes():
    assert hashlib.sha256(CAL.read_bytes()).hexdigest() == (
        "e808b93eeebe306eb54e3858463d4d30360a58abe92d6246c264b2060a5da814"
    )
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest() == (
        "522e26036e8a575a56bc7c67d9a8b237d11fe99945e76cb20191a9140221fdf5"
    )
    assert hashlib.sha256(AUDIT.read_bytes()).hexdigest() == (
        "cc67e8ff1109aeb78938092e1461c11f930e5c7b21f2b6160696c2a6703c474e"
    )
    audit = json.loads(AUDIT.read_text())
    assert audit["report_sha256"] == (
        "9ead829e48cbf9e568cc5590ed790bb4e275dedbdd6b766ef03c74326be97b50"
    )
    for path, plan_sha in (
        (CAL, "0ca6425877cb88a9f89319f95710e036f8e8985357e740ef8c85bd4a399c37df"),
        (EVAL, "6c1297b9fa1d3d1a2f82bbaee762c7f537cdc8f7a3384ddc68553dfca88e4652"),
    ):
        m = json.loads(path.read_text())
        assert m["leakage_gate"] == "PASS"
        assert m["gate_status"] == "PASS"
        assert m["plan_sha256"] == plan_sha
        binding = m["independent_leakage_report"]
        assert binding["file_sha256"] == (
            "cc67e8ff1109aeb78938092e1461c11f930e5c7b21f2b6160696c2a6703c474e"
        )
        assert binding["report_sha256"] == (
            "9ead829e48cbf9e568cc5590ed790bb4e275dedbdd6b766ef03c74326be97b50"
        )
        assert binding["merge_pr"] == 421
        assert binding["merge_commit"] == (
            "1c9377991b43208c0c149a929a06f33f85e9ba70"
        )
        assert "task-scoped admission only" in binding["verdict"]
    assert json.loads((NC / "manifests/train_manifest.json").read_text())[
        "plan_sha256"
    ] == "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139"
    assert json.loads(
        (NC / "manifests/model_selection_manifest.json").read_text()
    )["plan_sha256"] == (
        "149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b"
    )


def test_nc_task_scoped_pass_report_scope_and_checks():
    d = json.loads(REPORT.read_text())
    assert hashlib.sha256(REPORT.read_bytes()).hexdigest() == (
        "ca72654047e2997642f8b76bdbccf3e77db559849ab10c53eeb86aef2766c54e"
    )
    assert d["report_sha256"] == _digest(d)
    assert d["report_sha256"] == (
        "3981fc09350ed83e6d4629876fca3d1ce35dc5a5c7740cc4ca6e99783ffd2ee7"
    )
    assert d["status"] == "PASS" and d["passed"] is True
    assert d["reasons"] == []
    p = d["policy"]
    assert p["gate_scope"] == "task_scoped"
    assert p["task_scope"] == ["noul", "choice"]
    assert p["required_tasks"] == ["noul", "choice"]
    assert p["full_contract_required_tasks"] == ["noul", "choice", "score"]
    assert p["task_scope_reason"] == (
        "R5 Noul/Choice independent admission; Score excluded due R5 scale design"
    )
    assert d["calibration"]["source_sha256"] == (
        "0ca6425877cb88a9f89319f95710e036f8e8985357e740ef8c85bd4a399c37df"
    )
    assert d["calibration"]["manifest_leakage_gate"] == "PASS"
    assert d["calibration"]["per_task_eligible"] == {"choice": 2279, "noul": 7956}
    assert all(v["passed"] for v in d["forbidden"].values())
    assert all(v["passed"] for v in d["forbidden_cross_role"].values())
    ev = d["forbidden"]["eval"]
    assert ev["checks"]["token_5gram_jaccard"]["n_pairs_ge_thresh"] == 0
    assert ev["checks"]["token_5gram_jaccard"]["max_jaccard"] == 0.7801
    assert ev["checks"]["option_text_overlap"]["non_role_n"] == 0
    assert ev["checks"]["id_overlap"]["n"] == 0
    assert ev["checks"]["state_key_overlap"]["n"] == 0
    assert ev["checks"]["state_sha256_overlap"]["n"] == 0


def test_nc_unverified_refusal_preserved_and_full_contract_separate():
    old = NC / "reports/gate_noul_choice_task_scoped_unverified.json"
    assert hashlib.sha256(old.read_bytes()).hexdigest() == (
        "9931efbd005f05dbd131d37f7d7429e1464935abee030ee32c915ad3dff014eb"
    )
    d = json.loads(old.read_text())
    assert d["status"] == "REFUSED"
    assert d["reasons"] == [
        "calibration manifest leakage_gate must be PASS, got 'UNVERIFIED'"
    ]
    full = json.loads(
        (
            ROOT
            / "results/calibration/r5_shared_rubric_v3/reports/gate_r5_v3_report.json"
        ).read_text()
    )
    assert full["status"] == "PASS"
    assert full["report_sha256"] == (
        "fdee29d6d2ccd49d36f92eb24f5a5a1ea79b33345e691b642ce41711f2f89890"
    )
    assert full["policy"]["required_tasks"] == ["noul", "choice", "score"]
    assert "gate_scope" not in full["policy"]


def test_pass_report_is_exact_field_diff_from_independently_reproduced_refusal():
    from model.scripts import rq2_calibration_gate as gate

    old = json.loads(
        (NC / "reports/gate_noul_choice_task_scoped_unverified.json").read_text()
    )
    new = json.loads(REPORT.read_text())

    def diff(a, b, path=""):
        out = []
        if type(a) is not type(b):
            return [(path, a, b)]
        if isinstance(a, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a:
                    out.append((path + "/" + k, "<missing>", b[k]))
                elif k not in b:
                    out.append((path + "/" + k, a[k], "<missing>"))
                else:
                    out += diff(a[k], b[k], path + "/" + k)
        elif isinstance(a, list):
            if len(a) != len(b):
                out.append((path + "/len", len(a), len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, path + f"/{i}")
        elif a != b:
            out.append((path, a, b))
        return out

    changes = {p for p, _, _ in diff(old, new)}
    assert changes == {
        "/calibration/manifest_leakage_gate",
        "/calibration/manifest_sha256",
        "/passed",
        "/reasons/len",
        "/report_sha256",
        "/status",
    }
    cal = json.loads(CAL.read_text())
    canonical = gate.sha256_bytes(gate.canonical_json(cal).encode())
    assert canonical == new["calibration"]["manifest_sha256"]
    assert canonical == "eec9d722909a0c014b2b025a21e013ebbe5297402a1f8dae75c11c56891371f6"
    # The audit copy in the PASS commit is byte-identical to the independently
    # audited artifact merged in PR #421.
    assert AUDIT.read_bytes() == (
        ROOT / "experiments/r5_noul_choice_task_scoped_independent_audit_2026-12-22.json"
    ).read_bytes()


def test_manifest_plan_stats_use_records_not_eligible_rows():
    # plan_stats.q_type_prompts counts prompt records; eligible counts are rows.
    cal = json.loads(CAL.read_text())
    ev = json.loads(EVAL.read_text())
    assert cal["plan_stats"]["q_type_prompts"] == {"choice": 9547, "noul": 7956}
    assert cal["plan_rows"] == 10235
    assert cal["plan_records"] == 17503
    assert ev["plan_stats"]["q_type_prompts"] == {"choice": 9370, "noul": 7828}
    assert ev["plan_rows"] == 10060
    assert ev["plan_records"] == 17198
    report = json.loads(REPORT.read_text())
    assert report["calibration"]["per_task_eligible"] == {
        "choice": 2279,
        "noul": 7956,
    }
    assert report["forbidden"]["eval"]["per_task_eligible"] == {
        "choice": 2232,
        "noul": 7828,
    }
