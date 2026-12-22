"""Offline tests for the matched four-arm latency analysis."""

from __future__ import annotations

import json

from model.scripts import rq2_matched_latency as ml


def _meta(arm="panel2", adapter=None):
    if adapter is None:
        adapter = {
            "panel2": "a" * 64,
            "marker_causal": "b" * 64,
            "list_score_chain": "c" * 64,
            "list_score_cand_tree": "d" * 64,
        }[arm]
    return {
        "meta": True,
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "adapter_sha256": adapter,
        "code_commit": "abc1234",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "hardware": {"gpu_name": "NVIDIA H100 NVL"},
        "env": {"torch_version": "2.11.0"},
    }


def _cell(arm, k, p50=10.0, p95=11.0, n_reps=20, status="ok"):
    return {
        "arm": arm,
        "k": k,
        "ctx": 1024,
        "option_tokens": 64,
        "status": status,
        "n_reps": n_reps,
        "wall_ms": {"p50": p50, "p95": p95, "p95_reliable": True},
        "peak_vram_gib": 1.5,
        "processed_tokens": 1000 + k,
    }


def _write(path, meta, cells):
    path.write_text("\n".join(json.dumps(r) for r in [meta, *cells]) + "\n")


def _complete_files(root, bad_tree=False):
    for seed in ml.SEEDS:
        for arm in ml.ARMS:
            cells = [_cell(arm, k, p50=10 + k, p95=11 + k) for k in ml.KS]
            name = f"matched_{arm}_s{seed}.jsonl"
            meta = _meta(arm)
            meta["adapter_sha256"] = f"{seed:02d}" + meta["adapter_sha256"][2:]
            _write(root / name, meta, cells)
    if bad_tree:
        cells = [_cell("list_score_tree", k) for k in ml.KS]
        _write(
            root / "matched_list_score_cand_tree_s42.jsonl",
            _meta("list_score_cand_tree"),
            cells,
        )


def test_split_records_drops_meta_end_and_controls():
    records = [
        _meta(),
        {"control": True, "arm": "panel2", "k": 8},
        _cell("panel2", 8),
        {"meta_end": True},
    ]
    meta, cells = ml.split_records(records)
    assert meta["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert len(cells) == 1 and cells[0]["k"] == 8


def test_summarise_file_uses_wall_percentiles(tmp_path):
    path = tmp_path / "matched_panel2_s42.jsonl"
    _write(path, _meta(), [_cell("panel2", 8, p50=23.1, p95=24.2)])
    meta, rows = ml.summarise_file(path)
    assert meta["adapter_sha256"] == "a" * 64
    assert rows[0]["p50_ms"] == 23.1 and rows[0]["p95_ms"] == 24.2
    assert rows[0]["peak_vram_gib"] == 1.5


def _rows_with_seeds(root):
    rows = []
    for path in sorted(root.glob("matched_*.jsonl")):
        _, file_rows = ml.summarise_file(path)
        seed = int(path.stem.rsplit("_s", 1)[1])
        for row in file_rows:
            row["seed"] = seed
        rows.extend(file_rows)
    return rows


def test_validate_grid_complete_is_ok(tmp_path):
    _complete_files(tmp_path)
    assert ml.validate_grid(_rows_with_seeds(tmp_path)) == []


def test_validate_grid_rejects_slot_only_tree(tmp_path):
    for arm in ml.ARMS:
        cells = [_cell(arm, k) for k in ml.KS]
        _write(tmp_path / f"matched_{arm}_s42.jsonl", _meta(arm), cells)
    cells = [_cell("list_score_tree", k) for k in ml.KS]
    _write(
        tmp_path / "matched_list_score_cand_tree_s42.jsonl",
        _meta("list_score_cand_tree"),
        cells,
    )
    problems = ml.validate_grid(_rows_with_seeds(tmp_path))
    assert any("slot-only list_score_tree" in p for p in problems)


def test_validate_grid_rejects_short_repetitions(tmp_path):
    for arm in ml.ARMS:
        cells = [
            _cell(arm, k, n_reps=10 if arm == "list_score_cand_tree" else 20)
            for k in ml.KS
        ]
        _write(tmp_path / f"matched_{arm}_s42.jsonl", _meta(arm), cells)
    problems = ml.validate_grid(_rows_with_seeds(tmp_path))
    assert any("too few repetitions" in p for p in problems)


def test_existing_evidence_identifies_unmatched_sources(tmp_path):
    latency_raw = tmp_path / "latency_raw.json"
    latency_raw.write_text(
        json.dumps(
            {
                "v2arch": [
                    {"arm": "panel2"},
                    {"arm": "marker_causal"},
                    {"arm": "list_score_chain"},
                    {"arm": "list_score_tree"},
                ]
            }
        )
    )
    candtree = tmp_path / "candtree_timing.json"
    candtree.write_text(
        json.dumps(
            {
                "seeds": {
                    "42": [{"arm": "list_score_tree"}, {"arm": "list_score_cand_tree"}]
                }
            }
        )
    )
    inv = ml.existing_evidence(latency_raw, candtree)
    assert inv["matched_four_arm_with_candidate_tree"] is False
    lr = inv["sources"][latency_raw.name]
    assert lr["has_candidate_tree"] is False and lr["has_panel2_marker_chain"] is True
    ct = inv["sources"][candtree.name]
    assert ct["has_candidate_tree"] is True and ct["has_panel2_marker_chain"] is False


def test_build_summary_end_to_end_and_mutation_check(tmp_path):
    _complete_files(tmp_path)
    good = ml.build_summary(tmp_path)
    assert good["verification"]["ok"] is True
    assert len(good["rows"]) == len(ml.ARMS) * len(ml.SEEDS) * len(ml.KS)
    assert good["cand_tree_vs_chain_p50"]
    # Mutation: replace candidate-wise Tree with the slot-only layout.  The
    # verifier must fail rather than let the wrong tree into the table.
    _complete_files(tmp_path, bad_tree=True)
    bad = ml.build_summary(tmp_path)
    assert bad["verification"]["ok"] is False
    assert any("slot-only" in p for p in bad["verification"]["problems"])


def test_ratios_are_computed_per_seed_and_k(tmp_path):
    _complete_files(tmp_path)
    ratios = ml.ratios_to_chain(_rows_with_seeds(tmp_path))
    assert len(ratios) == len(ml.SEEDS) * len(ml.KS)
    assert all(r["p50_ratio"] > 0 for r in ratios)


def test_validate_grid_rejects_duplicate_cells_and_bad_provenance(tmp_path):
    rows = []
    for arm in ml.ARMS:
        for seed in ml.SEEDS:
            meta = _meta(arm)
            meta["adapter_sha256"] = f"{seed}" + "b" * 63
            cells = [_cell(arm, k) for k in ml.KS]
            path = tmp_path / f"matched_{arm}_s{seed}.jsonl"
            _write(path, meta, cells)
            _, file_rows = ml.summarise_file(path)
            for row in file_rows:
                row["seed"] = seed
            rows.extend(file_rows)
    assert ml.validate_grid(rows) == []

    duplicate = rows + [dict(rows[0])]
    assert any("duplicate cell" in p for p in ml.validate_grid(duplicate))

    bad = [dict(r) for r in rows]
    bad[0]["model"] = "other/model"
    assert any("model mismatch" in p for p in ml.validate_grid(bad))

    bad = [dict(r) for r in rows]
    bad[0]["code_commit"] = "different"
    assert any("code commit mismatch" in p for p in ml.validate_grid(bad))

    bad = [dict(r) for r in rows]
    bad[0]["dtype"] = "float32"
    assert any("dtype mismatch" in p for p in ml.validate_grid(bad))

    bad = [dict(r) for r in rows]
    bad[0]["attn_implementation"] = "eager"
    assert any("attention mismatch" in p for p in ml.validate_grid(bad))

    bad = [dict(r) for r in rows if not (r["arm"] == "panel2" and r["seed"] == 42)]
    assert any("adapter provenance for panel2" in p for p in ml.validate_grid(bad))
