#!/usr/bin/env python3
"""Collect RQ2 high-K and repeat-seed probe cells into sanitized summaries.

Every cell in this study is EXPLORATORY: the matched rows file carries
``leakage_gate = UNVERIFIED`` and all runs passed ``--smoke``.  The raw probe
metadata sets ``data.exploratory = false`` for ``--items-file`` runs even when
smoke is true; this collector overrides that field and records the raw value.
"""

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("panel2", "marker_causal", "list_score_chain", "list_score_cand_tree")
KEEP_POINT = (
    "accuracy",
    "top1_flip",
    "primacy_gap",
    "slot_tv",
    "gold_rank",
    "ece",
    "modal_agreement",
    "family_acc_canonical",
    "family_acc_reverse",
    "family_acc_rot",
    "family_acc_bal",
    "family_acc_rand",
    "family_spread",
    "debiased_accuracy",
    "debiased_accuracy",
    "n_items",
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cell(js_path, pi_path, set_name, seed, tag, repeat_k=None):
    d = json.loads(Path(js_path).read_text())
    c = d["cells"][0]
    rep = c.get("report") or {}
    pt_all = rep.get("point") or {}
    pt = {k: pt_all.get(k) for k in KEEP_POINT if k in pt_all}
    tiers = {}
    for t, s in (c.get("by_tier") or {}).items():
        tiers[t] = {k: s.get(k) for k in KEEP_POINT if k in s}
    raw_data = d.get("data") or {}
    lines = Path(pi_path).read_text().splitlines() if Path(pi_path).exists() else []
    meta = json.loads(lines[0]) if lines else {}
    per_item_rows_actual = max(0, len(lines) - 1)
    per_item_ok = bool(
        lines
        and meta.get("record") == "meta"
        and per_item_rows_actual == (c.get("per_item_rows") or 0)
    )
    entry = {
        "set": set_name,
        "cell": tag,
        "seed": seed,
        "arm": c.get("arm"),
        "k": str(c.get("k")),
        "head": c.get("head"),
        "distractors": c.get("distractors"),
        "long_factor": c.get("long_factor"),
        "status": c.get("status"),
        "item_status": c.get("item_status"),
        "exploratory": True,
        "study_status": "EXPLORATORY",
        "exploratory_reason": "matched rows manifest leakage_gate=UNVERIFIED; --smoke pipeline run; not held-out evidence",
        "raw_data_exploratory_flag": raw_data.get("exploratory"),
        "raw_smoke": raw_data.get("smoke"),
        "raw_study_note": "probe sets data.exploratory=false for --items-file even with smoke=true; overridden here",
        "data_kind": raw_data.get("kind"),
        "rows_sha256": raw_data.get("rows_sha256"),
        "manifest_sha256": raw_data.get("manifest_sha256"),
        "n_test": raw_data.get("n_test"),
        "n_pool": raw_data.get("n_pool"),
        "adapter_sha256": d.get("adapter_sha256"),
        "adapter_name": d.get("adapter"),
        "config_sha256": (d.get("per_item") or {}).get("config_sha256"),
        "per_item_sha256": sha256(pi_path) if Path(pi_path).exists() else None,
        "per_item_rows": per_item_rows_actual,
        "per_item_rows_expected": c.get("per_item_rows"),
        "per_item_ok": per_item_ok,
        "wall_s": c.get("wall_s"),
        "peak_vram_gib": c.get("peak_vram_gib"),
        "n_items": rep.get("n_items"),
        "min_runs": rep.get("min_runs"),
        "required_runs": rep.get("required_runs"),
        "gate_status": (c.get("gate") or {}).get("status"),
        "gate": c.get("gate"),
        "point": pt,
        "ci95": {
            k: v
            for k, v in (rep.get("ci95") or {}).items()
            if k in ("accuracy", "top1_flip")
        },
        "by_tier": tiers or None,
        "provenance": d.get("_provenance", {}).get("model_id"),
        "model_revision": d.get("_provenance", {}).get("revision"),
        "code_commit": d.get("_provenance", {}).get("code_commit"),
        "probe_seed": (d.get("_provenance", {}).get("args") or {}).get("seed"),
        "n_random": (d.get("_provenance", {}).get("args") or {}).get("n_random"),
        "budget_min": (d.get("_provenance", {}).get("args") or {}).get("budget_min"),
    }
    return entry, meta, lines[1:] if len(lines) > 1 else []


def compact_rows(meta, item_rows, entry):
    by = {}
    for line in item_rows:
        r = json.loads(line)
        by.setdefault(r["sample_id"], []).append(r)
    out = []
    for sid, rs in by.items():
        rs = sorted(rs, key=lambda r: r["run_index"])
        canon = [r for r in rs if r["order_family"] == "canonical"]
        c0 = canon[0] if canon else rs[0]
        preds = [
            max(range(len(r["scores"])), key=lambda i: (r["scores"][i], -i)) for r in rs
        ]
        pairs = [(i, j) for i in range(len(preds)) for j in range(i + 1, len(preds))]
        flip = (
            sum(preds[i] != preds[j] for i, j in pairs) / len(pairs) if pairs else 0.0
        )
        acc = sum(p == r["gold"] for p, r in zip(preds, rs)) / len(rs)
        out.append(
            {
                "set": entry["set"],
                "cell": entry["cell"],
                "arm": entry["arm"],
                "k": entry["k"],
                "sample_id": sid,
                "tier": (c0.get("group") or {}).get("tier"),
                "status": entry["status"],
                "gold": c0["gold"],
                "top1": c0["top1"],
                "correct": c0["top1"] == c0["gold"],
                "n_orders": len(rs),
                "item_mean_acc": acc,
                "item_top1_flip": flip,
                "exploratory": True,
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat-ks", default="8,32,64,128,256,512")
    ap.add_argument("--train-root", default=None)
    args = ap.parse_args()
    root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, compact = [], []
    expected, missing = [], []
    specs = []
    for seed in (42, 43):
        for arm in ARMS:
            specs.append(
                (f"highk_s{seed}/{arm}_k512", "highk", seed, f"s{seed}/{arm}/k512", 512)
            )
    for seed in (44, 45):
        for arm in ARMS:
            for k in [int(x) for x in args.repeat_ks.split(",")]:
                # K=304 is collected explicitly below for both lf1 and lf4.
                # Skipping it here avoids byte-identical aliases when callers
                # include 304 in --repeat-ks.
                if k == 304:
                    continue
                specs.append(
                    (
                        f"repeat_s{seed}/{arm}_k{k}",
                        "repeat",
                        seed,
                        f"s{seed}/{arm}/k{k}",
                        k,
                    )
                )
    for seed in (42, 43, 44, 45):
        specs.append(
            (
                f"tree_full_s{seed}/list_score_cand_tree_k512",
                "tree_full",
                seed,
                f"tree_full_s{seed}/list_score_cand_tree/k512",
                512,
            )
        )
    for seed in (44, 45):
        for arm in ARMS:
            specs.append(
                (
                    f"length_k64_lf4_s{seed}/{arm}",
                    "length_k64_lf4",
                    seed,
                    f"length_k64_lf4_s{seed}/{arm}/k64",
                    64,
                )
            )
    for seed in (44, 45):
        for arm in ARMS:
            specs.append(
                (
                    f"order_s1_k256_s{seed}/{arm}",
                    "order_s1_k256",
                    seed,
                    f"order_s1_k256_s{seed}/{arm}/k256",
                    256,
                )
            )
            specs.append(
                (
                    f"length_k256_lf4_s{seed}/{arm}",
                    "length_k256_lf4",
                    seed,
                    f"length_k256_lf4_s{seed}/{arm}/k256",
                    256,
                )
            )
    for seed in (44, 45):
        for arm in ("marker_causal", "list_score_chain"):
            specs.append(
                (
                    f"order_s1_k512_s{seed}/{arm}",
                    "order_s1_k512",
                    seed,
                    f"order_s1_k512_s{seed}/{arm}/k512",
                    512,
                )
            )
    for seed in (44, 45):
        for arm in ARMS:
            specs.append(
                (
                    f"repeat_s{seed}/{arm}_k304",
                    "repeat_k304",
                    seed,
                    f"repeat_k304_s{seed}/{arm}/k304",
                    304,
                )
            )
            specs.append(
                (
                    f"length_k304_lf4_s{seed}/{arm}",
                    "length_k304_lf4",
                    seed,
                    f"length_k304_lf4_s{seed}/{arm}/k304",
                    304,
                )
            )
    for seed in (44, 45):
        for arm in ARMS:
            specs.append(
                (
                    f"order_s1_k304_s{seed}/{arm}",
                    "order_s1_k304",
                    seed,
                    f"order_s1_k304_s{seed}/{arm}/k304",
                    304,
                )
            )
        for k in (256, 304):
            specs.append(
                (
                    f"codeshuf_k{k}_s{seed}/panel2_codeshuf",
                    f"codeshuf_k{k}",
                    seed,
                    f"codeshuf_k{k}_s{seed}/panel2_codeshuf/k{k}",
                    k,
                )
            )
    seen_bases = set()
    for rel, set_name, seed, tag, k in specs:
        base = root / rel
        if str(base) in seen_bases:
            continue
        seen_bases.add(str(base))
        js = base / f"gate_k{k}.json"
        pi = base / f"gate_k{k}.per_item.jsonl"
        name = f"{set_name}:{tag}"
        expected.append(name)
        if not js.exists():
            missing.append(name)
            continue
        entry, meta, item_rows = collect_cell(js, pi, set_name, seed, tag)
        cells.append(entry)
        compact.extend(compact_rows(meta, item_rows, entry))
    (out_dir / "cells.json").write_text(
        json.dumps(cells, indent=1, sort_keys=True) + "\n"
    )
    with open(out_dir / "per_item_canonical.jsonl", "w") as fh:
        for row in compact:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema": "krino.rq2.highk_study/1",
        "study_status": "EXPLORATORY",
        "exploratory_reason": "matched rows manifest leakage_gate=UNVERIFIED; all probe runs --smoke; not formal evidence",
        "n_expected": len(expected),
        "n_collected": len(cells),
        "missing": missing,
        "n_ok_cells": sum(1 for c in cells if c["status"] == "ok"),
        "n_refused_cells": sum(
            1
            for c in cells
            if str(c["status"]).startswith("refused")
            or str(c["status"]).startswith("pool_exhausted")
        ),
        "n_pool_exhausted_cells": sum(
            1 for c in cells if str(c["status"]).startswith("pool_exhausted")
        ),
        "n_budget_cells": sum(1 for c in cells if c["status"] == "budget"),
        "n_compact_rows": len(compact),
        "full_per_item_logs": "host-only; sha256 recorded per cell in cells.json",
        "code_commit": "cb2267a",
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "rows_sha256": "d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f",
        "rows_manifest_sha256": "64f7815c95c753b681694ab7cf149c39e34912f75b14e9da80cb4ba6f2770070",
        "manifest_leakage_gate": "UNVERIFIED",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    )

    if args.train_root:
        trains = []
        troot = Path(args.train_root)
        for seed in (44, 45):
            for arm in ARMS:
                base = troot / f"s{seed}" / arm
                rp = base / "result.json"
                ap = base / "adapter.pt"
                if not rp.exists():
                    continue
                r = json.loads(rp.read_text())
                trains.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "status": "ok" if ap.exists() else "missing_adapter",
                        "exploratory": True,
                        "study_status": "EXPLORATORY",
                        "smoke": r.get("smoke"),
                        "rows_sha256": r.get("rows_sha256"),
                        "plan_sha256": r.get("plan_sha256"),
                        "code_commit": r.get("code_commit"),
                        "n_train": r.get("n_train"),
                        "n_val": r.get("n_val"),
                        "n_test_protected": r.get("n_test_protected"),
                        "wall_s": r.get("wall_s"),
                        "final": r.get("final"),
                        "val_sanity": r.get("val_sanity"),
                        "adapter_sha256": sha256(ap) if ap.exists() else None,
                    }
                )
        (out_dir / "trains.json").write_text(
            json.dumps(trains, indent=1, sort_keys=True) + "\n"
        )
        print(f"trains collected: {len(trains)}")
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "n_expected",
                    "n_collected",
                    "n_ok_cells",
                    "n_refused_cells",
                    "n_budget_cells",
                    "n_compact_rows",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
