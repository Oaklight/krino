"""The RQ2 high-K raw per-item manifest maps every committed cell.

The raw 98 per-item logs are host-only. This test pins the committed
inventory, its full cell mapping, and the independent re-collection audit;
it does not read the host raw roots.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results/rq2_highk_20261221/highk_raw_per_item_manifest.json"
CELLS = ROOT / "results/rq2_highk_20261221/cells.json"
AUDIT = ROOT / "experiments/rq2_round4_recollect_independent_2026-12-22.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_hash_counts_and_unique_cells():
    assert _sha(MANIFEST) == (
        "eb8480396698b6088a59e9ad39e67c36d01358302511c8efcbf2ad933ef84d99"
    )
    m = json.loads(MANIFEST.read_text())
    cells = json.loads(CELLS.read_text())
    assert m["schema"] == "krino.rq2.highk_raw_per_item/1"
    assert m["root"] == "scratch/rq2_scale_20261221"
    assert m["cells_json_sha256"] == _sha(CELLS)
    assert m["n_cells"] == m["n_files"] == len(m["entries"]) == len(cells) == 98
    assert m["n_missing_specs"] == len(m["missing_specs"]) == 18
    assert len({e["cell"] for e in m["entries"]}) == 98
    counts = Counter(
        "ok"
        if c["status"] == "ok"
        else "budget"
        if c["status"] == "budget"
        else "pool_exhausted"
        if str(c["status"]).startswith("pool_exhausted")
        else "refused"
        for c in cells
    )
    assert counts == {"ok": 84, "refused": 4, "pool_exhausted": 8, "budget": 2}
    assert m["n_ok_cells"] == 84
    assert m["n_refused_cells"] == 12
    assert m["n_pool_exhausted_cells"] == 8
    assert m["n_budget_cells"] == 2
    assert m["n_item_rows"] == 205512
    assert m["n_ok_item_rows"] == 201600
    ok = {e["per_item_sha256"] for e in m["entries"] if e["status"] == "ok"}
    assert len(ok) == 84


def test_every_raw_entry_matches_committed_cell_bytes():
    m = json.loads(MANIFEST.read_text())
    cells = {c["cell"]: c for c in json.loads(CELLS.read_text())}
    assert {e["cell"] for e in m["entries"]} == set(cells)
    for e in m["entries"]:
        c = cells[e["cell"]]
        assert e["set"] == c["set"]
        assert e["seed"] == c["seed"]
        assert e["arm"] == c["arm"]
        assert e["k"] == c["k"]
        assert e["status"] == c["status"]
        assert e["per_item_sha256"] == c["per_item_sha256"], e["cell"]
        assert e["item_rows"] == c["per_item_rows"], e["cell"]
        assert e["adapter_sha256"] == c["adapter_sha256"], e["cell"]
        assert e["config_sha256"] == c["config_sha256"], e["cell"]
        assert (
            e["rows_sha256"]
            == c["rows_sha256"]
            == ("d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f")
        )
        assert (
            e["manifest_sha256"]
            == c["manifest_sha256"]
            == ("64f7815c95c753b681694ab7cf149c39e34912f75b14e9da80cb4ba6f2770070")
        )
        assert e["code_commit"] == c["code_commit"] == "cb2267a"
        assert e["lines"] == e["item_rows"] + 1
        assert e["item_rows"] == sum(e["rows_by_k"].values())
        if e["status"] == "ok":
            assert set(e["rows_by_k"]) == {e["k"]}
            assert e["item_rows"] == 2400
            assert e["distinct_items"] == 100
            assert e["orders_per_item"] == [24]
            assert c["gate_status"] == "FAIL"
        elif e["status"] == "budget":
            # Historical partial cells: 81/82 real items, not gated.
            assert set(e["rows_by_k"]) == {e["k"]}
            assert 0 < e["item_rows"] < 2400
            assert e["distinct_items"] == e["item_rows"] // 24
            assert c["n_items"] == e["distinct_items"]
            assert c["gate_status"] is None
        else:
            # Capacity/pool refusals: meta-only file, no score rows.
            assert e["rows_by_k"] == {}
            assert e["item_rows"] == 0
            assert e["distinct_items"] == 0
            assert e["per_item_bytes"] == 1103
            assert c["per_item_ok"] is True


def test_round4_entries_match_independent_audit_and_runs():
    m = json.loads(MANIFEST.read_text())
    audit = json.loads(AUDIT.read_text())
    by_cell = {e["cell"]: e for e in m["entries"]}
    for path, rec in audit["source_raw"]["round4_files"].items():
        base, k = path.rsplit("/gate_k", 1)
        e = by_cell[f"{base}/k{k.removesuffix('.json')}"]
        assert e["gate_path"] == f"runs/{path}"
        assert e["gate_sha256"] == rec["sha256"]
        assert e["per_item_sha256"] == rec["per_item_jsonl_sha256"]
        assert e["gate_bytes"] == rec["bytes"]
    assert audit["result"]["paired_contrasts"] == 150
    assert audit["collector_fix"]["byte_identical_aliases_remaining"] == 0
    with (ROOT / "results/rq2_highk_20261221/runs.tsv").open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        rows = [dict(zip(header, line.rstrip("\n").split("\t"))) for line in fh]
    assert len(rows) == 106
    assert {r["rc"] for r in rows} == {"0"}
    assert all(r["end_utc"] for r in rows)
