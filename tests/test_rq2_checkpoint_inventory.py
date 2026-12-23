"""High-K checkpoint inventory and the host verification record.

The adapters are host-only. These tests pin their committed hashes and the
independent host-side verification result; they do not read the host roots.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "results/rq2_highk_20261221/checkpoint_inventory.json"
VERIFY = ROOT / "experiments/rq2_checkpoint_verification_2026-12-23.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _self_hash(d: dict) -> str:
    body = {k: v for k, v in d.items() if k not in ("manifest_sha256", "report_sha256")}
    return hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()


def test_checkpoint_inventory_matches_cells_and_trains():
    assert _sha(INVENTORY) == (
        "88b54e69e60c6b631dcac18c16646b341841c1750da9d6f74d2570d75bb7740f"
    )
    inv = json.loads(INVENTORY.read_text())
    assert inv["schema"] == "krino.rq2.checkpoint_inventory/1"
    assert inv["manifest_sha256"] == _self_hash(inv)
    assert inv["n_checkpoints"] == len(inv["entries"]) == 16
    entries = {(e["seed"], e["arm"]): e for e in inv["entries"]}
    assert len(entries) == 16
    trains = json.loads((ROOT / "results/rq2_highk_20261221/trains.json").read_text())
    raw = json.loads(
        (
            ROOT / "results/rq2_highk_20261221/highk_raw_per_item_manifest.json"
        ).read_text()
    )
    by_sa = {}
    for e in raw["entries"]:
        by_sa.setdefault((e["seed"], e["arm"]), set()).add(e["adapter_sha256"])
    for seed in (42, 43):
        for arm in (
            "panel2",
            "marker_causal",
            "list_score_chain",
            "list_score_cand_tree",
        ):
            e = entries[(seed, arm)]
            assert e["study"] == "highk_baseline"
            assert e["root"] == "scratch/pbtrain"
            assert e["path"] == f"ig_run_d309efd_s{seed}/{arm}/adapter.pt"
            assert e["sha256"] == next(iter(by_sa[(seed, arm)]))
            assert e["bytes"] == 5263651
    for t in trains:
        e = entries[(t["seed"], t["arm"])]
        assert e["study"] == "highk_repeat"
        assert e["root"] == "scratch/rq2_scale_20261221"
        assert e["path"] == f"train/s{t['seed']}/{t['arm']}/adapter.pt"
        assert e["sha256"] == t["adapter_sha256"]
        assert t["status"] == "ok"


def test_host_verification_covers_highk_and_p0a_checkpoints():
    assert _sha(VERIFY) == (
        "c276861a81bbe159c43666e29c04d1d6dc47f66d96f141c58c53b4bb9a5fe177"
    )
    d = json.loads(VERIFY.read_text())
    assert d["schema"] == "krino.rq2.checkpoint_inventory_verification/1"
    assert d["report_sha256"] == _self_hash(d)
    assert d["n_expected"] == len(d["entries"]) == 28
    assert d["n_matching"] == 28
    assert d["n_mismatches"] == 0
    assert d["total_bytes"] == 28 * 5263651 == 147382228
    assert all(e["matches_committed"] is True for e in d["entries"])
    assert all(e["bytes"] == 5263651 for e in d["entries"])
    assert not [e for e in d["entries"] if not e["matches_committed"]]
    by_study = {}
    for e in d["entries"]:
        by_study[e["study"]] = by_study.get(e["study"], 0) + 1
    assert by_study == {
        "highk_baseline": 8,
        "highk_repeat": 8,
        "p0a_seed42": 8,
        "p0a_seed43": 4,
    }
    p0a = {
        "p0a_seed42": (
            "results/p0a_curriculum_pilot/raw_per_item_manifest.json",
            "scratch/rq2_scale_20261221/p0a_curriculum",
        ),
        "p0a_seed43": (
            "results/p0a_seed43_replication/raw_per_item_manifest.json",
            "scratch/rq2_scale_20261221/p0a_seed43",
        ),
    }
    for study, (rel, root) in p0a.items():
        manifest = json.loads((ROOT / rel).read_text())
        expected = {}
        for entry in manifest["entries"]:
            expected[entry["condition"]] = entry["adapter_sha256"]
        seen = [e for e in d["entries"] if e["study"] == study]
        assert len(seen) == len(expected)
        for e in seen:
            cond = e["path"].removesuffix("/adapter.pt")
            assert e["root"] == root
            assert e["sha256"] == expected[cond]
            assert e["matches_committed"] is True


def test_study_config_has_no_stale_running_status():
    cfg = json.loads(
        (ROOT / "experiments/rq2_scale_20261221/study_config.json").read_text()
    )
    assert cfg["round4_results"]["status"] == "completed"
    assert cfg["round4_results"]["all_rc0"] is True
    assert cfg["round4_results"]["n_jobs"] == 12
    assert cfg["round4_results"]["gate_fail"] == 12
    assert cfg["continuing_runs"]["status"] == "completed"
    assert cfg["running_round2"]["status"] == "completed"
    assert cfg["running_round2"]["completed_utc"] == "2026-12-22T04:47:55Z"
    assert cfg["running_round2"]["round2_results"] == cfg["round2_results"]
    assert cfg["tree_full_k512"]["status"] == "completed"
    assert cfg["tree_full_k512"]["cells_ok"] == 4
    assert cfg["tree_full_k512"]["per_item_rows"] == 2400
    assert cfg["artifacts"]["checkpoint_inventory"] == (
        "results/rq2_highk_20261221/checkpoint_inventory.json"
    )
    assert cfg["artifacts"]["checkpoint_verification"] == (
        "experiments/rq2_checkpoint_verification_2026-12-23.json"
    )
    joined = " ".join(cfg["limits"])
    assert "running" not in joined
    assert "304 space-prefixed" in joined
    assert "9,901 bare-form" in joined
    assert cfg["panel2_k512_capacity"]["max_single_token_codes_space"] == 304
    assert cfg["panel2_k512_capacity"]["bare_form_codes_untested"] == 9901
    assert cfg["panel2_k512_capacity"]["status"] == "refused"
    assert "tokenizer-wide" in cfg["panel2_k512_capacity"]["scope_note"]
