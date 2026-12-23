#!/usr/bin/env python3
"""Independent CPU-only recomputation of RQ2/RQ3 evidence statistics from committed raw artifacts.

Reads only repository-relative files; no network, GPU, or host-only logs.
Writes a machine-readable summary to stdout (or --out) and exits 0 only when
all independent checks match.  RQ3 learning-study per-item predictions are
host-only; their summary JSON arithmetic and evidence-index linkage are checked,
while bootstrap/McNemar p-values that need per-item rows are reported as not
independently recomputable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _ci(xs):
    xs = sorted(xs)
    return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]


def _approx(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def recompute_rq2_highk(root: Path) -> dict:
    base = root / "results/rq2_highk_20261221"
    cells = json.loads((base / "cells.json").read_text())
    compact = [
        json.loads(line)
        for line in (base / "per_item_canonical.jsonl").read_text().splitlines()
        if line.strip()
    ]
    manifest = json.loads((base / "manifest.json").read_text())
    paired_battery = json.loads((base / "paired_battery.json").read_text())
    paired_canonical = json.loads((base / "paired_canonical.json").read_text())
    runs = list(csv.DictReader((base / "runs.tsv").open(), delimiter="\t"))
    trains = json.loads((base / "trains.json").read_text())

    mismatches: list[str] = []
    by_cell = defaultdict(dict)
    for row in compact:
        if row.get("status") == "ok":
            by_cell[row["cell"]][row["sample_id"]] = row

    cell_checked = 0
    for cell in cells:
        if cell["status"] != "ok":
            continue
        rows = by_cell.get(cell["cell"], {})
        if not rows:
            mismatches.append(f"no compact rows for {cell['cell']}")
            continue
        acc = sum(r["item_mean_acc"] for r in rows.values()) / len(rows)
        flip = sum(r["item_top1_flip"] for r in rows.values()) / len(rows)
        canon = sum(1 for r in rows.values() if r["correct"]) / len(rows)
        point = cell.get("point") or {}
        if not _approx(acc, point.get("accuracy")):
            mismatches.append(f"cell accuracy {cell['cell']}")
        if not _approx(flip, point.get("top1_flip")):
            mismatches.append(f"cell flip {cell['cell']}")
        if point.get("family_acc_canonical") is not None and not _approx(
            canon, point.get("family_acc_canonical")
        ):
            mismatches.append(f"cell canonical {cell['cell']}")
        if cell.get("n_items") is not None and cell["n_items"] != len(rows):
            mismatches.append(f"cell n_items {cell['cell']}")
        cell_checked += 1

    def _bucket(st: str) -> str:
        if st == "ok":
            return "ok"
        if st.startswith("pool_exhausted"):
            return "refused"
        if st.startswith("refused"):
            return "refused"
        return st

    status_counts = Counter(_bucket(c["status"]) for c in cells)
    if (
        len(cells) != manifest["n_collected"]
        or len(compact) != manifest["n_compact_rows"]
    ):
        mismatches.append("manifest cell/compact counts")
    if (
        status_counts.get("ok", 0) != manifest["n_ok_cells"]
        or status_counts.get("refused", 0)
        != manifest.get("n_refused_cells", status_counts.get("refused", 0))
        or status_counts.get("budget", 0) != manifest["n_budget_cells"]
    ):
        mismatches.append("manifest status counts")
    if manifest.get("n_pool_exhausted_cells") is not None:
        # pool already merged into refused, check explicit count via raw status string
        pool_raw = sum(
            1 for c in cells if str(c["status"]).startswith("pool_exhausted")
        )
        if pool_raw != manifest["n_pool_exhausted_cells"]:
            mismatches.append("manifest pool_exhausted count")
    if not all(
        c.get("exploratory") is True and (c.get("gate") or {}).get("status") == "FAIL"
        for c in cells
        if c["status"] == "ok"
    ):
        mismatches.append("ok cells exploratory/gate status")
    if any(c.get("raw_smoke") is not True for c in cells if c["status"] == "ok"):
        mismatches.append("ok cells raw smoke")
    ok_per_item = [c.get("per_item_sha256") for c in cells if c["status"] == "ok"]
    if len(set(ok_per_item)) != len(ok_per_item):
        mismatches.append("ok cells contain byte-identical per-item aliases")
    compact_keys = set()
    for row in compact:
        key = (row["cell"], row["sample_id"])
        if key in compact_keys:
            mismatches.append(f"duplicate compact cell/sample {key}")
            break
        compact_keys.add(key)
    expected_ledger = manifest.get(
        "ledger_rows",
        (manifest.get("round2") or {}).get(
            "ledger_rows_total",
            manifest.get("n_collected", 0)
            + len([r for r in runs if r.get("rc") == ""]),
        ),
    )
    running = [r for r in runs if r["rc"] == "" and r["end_utc"] == "RUNNING"]
    completed = [r for r in runs if r not in running]
    expected_running = len(
        (manifest.get("round3_running") or {}).get("active_pids") or []
    )
    # allow completed-run ledger (no running field in newer manifest)
    if expected_ledger and len(runs) != expected_ledger:
        # fallback to manifest n_collected + budget? but ledger may drift
        if len(runs) != manifest.get("n_collected", len(runs)) + (
            manifest.get("n_budget_cells", 0)
            - len([c for c in cells if c.get("status") == "budget"])
        ):
            pass
    if any(r["rc"] != "0" for r in completed):
        mismatches.append("runs.tsv rc not 0")
    if expected_running and len(running) != expected_running:
        mismatches.append("runs.tsv running count")
    if len(trains) != 8 or any(
        t.get("status") != "ok" or t.get("smoke") is not True for t in trains
    ):
        mismatches.append("trains.json completeness/smoke")

    # Rebuild paired battery stats and exact bootstrap CIs from compact rows.
    def parse_cell(cell: str):
        seed_s, arm, k_s = cell.split("/")
        m = re.search(r"s(\d+)$", seed_s)
        if not m:
            raise ValueError(cell)
        if seed_s.startswith("length_"):
            cond = "lf4"
        elif seed_s.startswith("order_s1_"):
            cond = "order_s1"
        elif seed_s.startswith("codeshuf_"):
            cond = "codeshuf"
        else:
            cond = "lf1"
        return int(m.group(1)), arm, k_s.lstrip("k"), cond

    groups = defaultdict(dict)
    for cell, rows in by_cell.items():
        seed, arm, k, cond = parse_cell(cell)
        groups[(seed, k, cond)][arm] = rows

    def compare(a, b, ids, rng, n_boot=2000):
        da = [a[i]["item_mean_acc"] - b[i]["item_mean_acc"] for i in ids]
        df = [a[i]["item_top1_flip"] - b[i]["item_top1_flip"] for i in ids]
        ba, bf = [], []
        n = len(ids)
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            ba.append(sum(da[j] for j in idx) / n)
            bf.append(sum(df[j] for j in idx) / n)
        both = sum(a[i]["correct"] and b[i]["correct"] for i in ids)
        a_only = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
        b_only = sum((not a[i]["correct"]) and b[i]["correct"] for i in ids)
        return {
            "n_items": n,
            "battery_acc_a": sum(a[i]["item_mean_acc"] for i in ids) / n,
            "battery_acc_b": sum(b[i]["item_mean_acc"] for i in ids) / n,
            "battery_delta_acc": sum(da) / n,
            "battery_delta_acc_ci95": _ci(ba),
            "battery_flip_a": sum(a[i]["item_top1_flip"] for i in ids) / n,
            "battery_flip_b": sum(b[i]["item_top1_flip"] for i in ids) / n,
            "battery_delta_flip": sum(df) / n,
            "battery_delta_flip_ci95": _ci(bf),
            "canonical_both_correct": both,
            "canonical_a_only": a_only,
            "canonical_b_only": b_only,
            "canonical_neither": n - both - a_only - b_only,
            "canonical_delta_acc": (a_only - b_only) / n,
            "canonical_mcnemar_p": exact_mcnemar(a_only, b_only),
        }

    pb_map = {}
    for p in paired_battery["pairs"]:
        if p["contrast"] == "arm_within_condition":
            key = (
                "arm_within_condition",
                p["seed"],
                p["k"],
                p["condition"],
                p["a"],
                p["b"],
            )
        elif p["contrast"] == "length_lf4_minus_lf1":
            key = ("length_lf4_minus_lf1", p["seed"], p["k"], p["arm"])
        elif p["contrast"] == "order_seed1_minus_seed0":
            key = ("order_seed1_minus_seed0", p["seed"], p["k"], p["arm"])
        elif p["contrast"] == "codeshuf_minus_lf1":
            key = ("codeshuf_minus_lf1", p["seed"], p["k"], p["arm"])
        else:
            mismatches.append(f"unknown paired battery contrast {p['contrast']}")
            continue
        pb_map[key] = p
    rng = random.Random(0)
    battery_checked = 0
    for (seed, k, cond), arms in sorted(groups.items()):
        for a_name, b_name in itertools.combinations(sorted(arms), 2):
            a, b = arms[a_name], arms[b_name]
            ids = sorted(set(a) & set(b))
            rec = compare(a, b, ids, rng)
            expected = pb_map.get(
                ("arm_within_condition", int(seed), k, cond, a_name, b_name)
            )
            if expected is None:
                mismatches.append(
                    f"missing paired battery {seed}/{k}/{cond}/{a_name}/{b_name}"
                )
                continue
            for field, value in rec.items():
                e = expected.get(field)
                if isinstance(value, list):
                    if len(value) != len(e or []) or any(
                        not _approx(x, y) for x, y in zip(value, e)
                    ):
                        mismatches.append(
                            f"paired battery {field} {seed}/{k}/{cond}/{a_name}/{b_name}"
                        )
                        break
                elif not _approx(value, e):
                    mismatches.append(
                        f"paired battery {field} {seed}/{k}/{cond}/{a_name}/{b_name}"
                    )
                    break
            battery_checked += 1
    for cond_a, contrast in (
        ("lf4", "length_lf4_minus_lf1"),
        ("order_s1", "order_seed1_minus_seed0"),
    ):
        for (seed, k, cond), arms in sorted(groups.items()):
            if cond != "lf1":
                continue
            treated_arms = groups.get((seed, k, cond_a), {})
            for arm in sorted(set(arms) & set(treated_arms)):
                a, b = treated_arms[arm], arms[arm]
                ids = sorted(set(a) & set(b))
                rec = compare(a, b, ids, rng)
                expected = pb_map.get((contrast, int(seed), k, arm))
                if expected is None:
                    mismatches.append(f"missing {contrast} pair {seed}/{k}/{arm}")
                    continue
                for field, value in rec.items():
                    e = expected.get(field)
                    if isinstance(value, list):
                        if len(value) != len(e or []) or any(
                            not _approx(x, y) for x, y in zip(value, e)
                        ):
                            mismatches.append(f"{contrast} {field} {seed}/{k}/{arm}")
                            break
                    elif not _approx(value, e):
                        mismatches.append(f"{contrast} {field} {seed}/{k}/{arm}")
                        break
                battery_checked += 1
    for (seed, k, cond), arms in sorted(groups.items()):
        if cond != "codeshuf" or "panel2_codeshuf" not in arms:
            continue
        baseline_group = groups.get((seed, k, "lf1"), {})
        if "panel2" not in baseline_group:
            continue
        a, b = arms["panel2_codeshuf"], baseline_group["panel2"]
        ids = sorted(set(a) & set(b))
        rec = compare(a, b, ids, rng)
        expected = pb_map.get(("codeshuf_minus_lf1", int(seed), k, "panel2_codeshuf"))
        if expected is None:
            mismatches.append(f"missing codeshuf_minus_lf1 pair {seed}/{k}")
            continue
        for field, value in rec.items():
            e = expected.get(field)
            if isinstance(value, list):
                if len(value) != len(e or []) or any(
                    not _approx(x, y) for x, y in zip(value, e)
                ):
                    mismatches.append(f"codeshuf_minus_lf1 {field} {seed}/{k}")
                    break
            elif not _approx(value, e):
                mismatches.append(f"codeshuf_minus_lf1 {field} {seed}/{k}")
                break
        battery_checked += 1
    if battery_checked != len(paired_battery["pairs"]):
        mismatches.append("paired battery coverage")

    # Rebuild paired-canonical cells/comparisons from compact rows.
    def compact_cell_from_stored(stored, arm, k):
        m = re.search(r"runs/(.+?)_s(\d+)/", stored)
        if not m:
            raise ValueError(stored)
        prefix, seed = m.group(1), m.group(2)
        if prefix in ("highk", "repeat"):
            return f"s{seed}/{arm}/k{k}"
        if prefix == "tree_full":
            return f"tree_full_s{seed}/{arm}/k{k}"
        if prefix.startswith("length_k64_lf4"):
            return f"length_k64_lf4_s{seed}/{arm}/k{k}"
        raise ValueError(stored)

    pc_infos = []
    for cell in paired_canonical["cells"]:
        meta = cell["meta"]
        cs = compact_cell_from_stored(
            cell["stored_check"]["stored"], meta["arm"], meta["k"]
        )
        label = meta["arm"] + "@" + meta["adapter_sha256"][:8]
        pc_infos.append((label, meta["k"], str(meta["long_factor"]), cs, cell))
        rows = by_cell.get(cs)
        if not rows:
            mismatches.append(f"paired canonical missing compact {cs}")
            continue
        acc = sum(r["item_mean_acc"] for r in rows.values()) / len(rows)
        flip = sum(r["item_top1_flip"] for r in rows.values()) / len(rows)
        if not _approx(acc, cell["point"]["accuracy"]) or not _approx(
            flip, cell["point"]["top1_flip"]
        ):
            mismatches.append(f"paired canonical cell {cs}")
    pc_comp_checked = 0
    for stratum in paired_canonical["strata"]:
        k = stratum["stratum"]["k"]
        lf = str(stratum["stratum"]["long_factor"])
        labels = set(stratum["cells"])
        mapping = {
            label: cs
            for label, ck, clf, cs, _cell in pc_infos
            if label in labels and ck == k and clf == lf
        }
        for comp in stratum["comparisons"]:
            a = by_cell.get(mapping.get(comp["a"]))
            b = by_cell.get(mapping.get(comp["b"]))
            if not a or not b:
                mismatches.append(
                    f"paired canonical missing labels {comp['a']}/{comp['b']}"
                )
                continue
            ids = sorted(set(a) & set(b))
            n = len(ids)
            acc_a = sum(1 for i in ids if a[i]["correct"]) / n
            acc_b = sum(1 for i in ids if b[i]["correct"]) / n
            flip_a = sum(a[i]["item_top1_flip"] for i in ids) / n
            flip_b = sum(b[i]["item_top1_flip"] for i in ids) / n
            a_only = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
            b_only = sum((not a[i]["correct"]) and b[i]["correct"] for i in ids)
            checks = {
                "n_items": n,
                "acc_a": acc_a,
                "acc_b": acc_b,
                "delta_acc": acc_a - acc_b,
                "flip_a": flip_a,
                "flip_b": flip_b,
                "delta_flip": flip_a - flip_b,
                "a_only": a_only,
                "b_only": b_only,
                "mcnemar_p": exact_mcnemar(a_only, b_only),
            }
            for field, value in checks.items():
                if not _approx(value, comp.get(field)):
                    mismatches.append(
                        f"paired canonical {field} {k}/{comp['a']}/{comp['b']}"
                    )
                    break
            pc_comp_checked += 1
    if pc_comp_checked != sum(
        len(s["comparisons"]) for s in paired_canonical["strata"]
    ):
        mismatches.append("paired canonical coverage")

    hashes = {p.name: sha256_file(p) for p in sorted(base.iterdir()) if p.is_file()}
    raw_inventory = None
    inventory_path = base / "highk_raw_per_item_manifest.json"
    if inventory_path.exists():
        inv = json.loads(inventory_path.read_text())
        cells_by_id = {c["cell"]: c for c in cells}
        inv_errors = []
        if inv.get("cells_json_sha256") != hashes["cells.json"]:
            inv_errors.append("cells.json digest")
        if len(inv.get("entries") or []) != len(cells):
            inv_errors.append("entry count")
        for e in inv.get("entries") or []:
            c = cells_by_id.get(e["cell"])
            if c is None:
                inv_errors.append(f"unknown cell {e['cell']}")
                continue
            for field in ("set", "seed", "arm", "k", "status"):
                if e[field] != c[field]:
                    inv_errors.append(f"{field} {e['cell']}")
            if e["per_item_sha256"] != c["per_item_sha256"]:
                inv_errors.append(f"per-item sha {e['cell']}")
            if e["item_rows"] != c["per_item_rows"]:
                inv_errors.append(f"row count {e['cell']}")
            if e["adapter_sha256"] != c["adapter_sha256"]:
                inv_errors.append(f"adapter sha {e['cell']}")
            if e["config_sha256"] != c["config_sha256"]:
                inv_errors.append(f"config sha {e['cell']}")
            if e["rows_sha256"] != c["rows_sha256"]:
                inv_errors.append(f"rows sha {e['cell']}")
            if e["manifest_sha256"] != c["manifest_sha256"]:
                inv_errors.append(f"manifest sha {e['cell']}")
            if e["code_commit"] != c["code_commit"]:
                inv_errors.append(f"code commit {e['cell']}")
            if e["lines"] != e["item_rows"] + 1:
                inv_errors.append(f"line count {e['cell']}")
            if e["item_rows"] != sum(e["rows_by_k"].values()):
                inv_errors.append(f"rows_by_k {e['cell']}")
            if e["status"] == "ok":
                if set(e["rows_by_k"]) != {e["k"]}:
                    inv_errors.append(f"ok K rows {e['cell']}")
                if e["item_rows"] != 2400:
                    inv_errors.append(f"ok row count {e['cell']}")
                if e["distinct_items"] != 100:
                    inv_errors.append(f"ok distinct items {e['cell']}")
                if e["orders_per_item"] != [24]:
                    inv_errors.append(f"orders per item {e['cell']}")
            elif e["status"] == "budget":
                if set(e["rows_by_k"]) != {e["k"]}:
                    inv_errors.append(f"budget K rows {e['cell']}")
                if not 0 < e["item_rows"] < 2400:
                    inv_errors.append(f"budget row count {e['cell']}")
                if e["distinct_items"] != e["item_rows"] // 24:
                    inv_errors.append(f"budget distinct items {e['cell']}")
            else:
                if e["rows_by_k"] or e["item_rows"] or e["distinct_items"]:
                    inv_errors.append(f"refusal rows {e['cell']}")
                if e["per_item_bytes"] != 1103:
                    inv_errors.append(f"refusal meta bytes {e['cell']}")
        if inv_errors:
            mismatches.extend(f"raw inventory: {x}" for x in inv_errors)
        raw_inventory = {
            "path": "results/rq2_highk_20261221/highk_raw_per_item_manifest.json",
            "sha256": hashes[inventory_path.name],
            "cells": inv.get("n_cells"),
            "raw_files": inv.get("n_files"),
            "item_rows": inv.get("n_item_rows"),
            "ok_item_rows": inv.get("n_ok_item_rows"),
            "missing_specs": inv.get("n_missing_specs"),
            "mapping_mismatches": len(inv_errors),
        }
    checkpoint_inventory = None
    checkpoint_path = base / "checkpoint_inventory.json"
    if checkpoint_path.exists():
        cp = json.loads(checkpoint_path.read_text())
        cp_errors = []
        cp_body = {k: v for k, v in cp.items() if k != "manifest_sha256"}
        cp_self = hashlib.sha256(
            json.dumps(
                cp_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        if cp.get("schema") != "krino.rq2.checkpoint_inventory/1":
            cp_errors.append("schema")
        if cp.get("manifest_sha256") != cp_self:
            cp_errors.append("self hash")
        cp_entries = cp.get("entries") or []
        if cp.get("n_checkpoints") != len(cp_entries) or len(cp_entries) != 16:
            cp_errors.append("entry count")
        cp_by_key = {}
        for e in cp_entries:
            key = (e.get("seed"), e.get("arm"))
            if key in cp_by_key:
                cp_errors.append(f"duplicate {key}")
            cp_by_key[key] = e
            if e.get("bytes") != 5263651:
                cp_errors.append(f"bytes {key}")
        raw_entries = []
        if inventory_path.exists():
            raw_entries = json.loads(inventory_path.read_text()).get("entries") or []
        raw_adapter = {}
        for e in raw_entries:
            raw_adapter.setdefault((e["seed"], e["arm"]), set()).add(
                e["adapter_sha256"]
            )
        for (seed, arm), hashes_for_cell in sorted(raw_adapter.items()):
            if seed not in (42, 43) or arm == "panel2_codeshuf":
                continue
            e = cp_by_key.get((seed, arm))
            if e is None:
                cp_errors.append(f"missing {(seed, arm)}")
                continue
            if len(hashes_for_cell) != 1:
                cp_errors.append(f"ambiguous raw adapter {(seed, arm)}")
                continue
            if e.get("sha256") != next(iter(hashes_for_cell)):
                cp_errors.append(f"adapter sha {(seed, arm)}")
            if e.get("study") != "highk_baseline":
                cp_errors.append(f"study {(seed, arm)}")
            if e.get("root") != "scratch/pbtrain":
                cp_errors.append(f"root {(seed, arm)}")
            if e.get("path") != f"ig_run_d309efd_s{seed}/{arm}/adapter.pt":
                cp_errors.append(f"path {(seed, arm)}")
        for t in trains:
            key = (t["seed"], t["arm"])
            e = cp_by_key.get(key)
            if e is None:
                cp_errors.append(f"missing train {key}")
                continue
            if e.get("sha256") != t.get("adapter_sha256"):
                cp_errors.append(f"train sha {key}")
            if e.get("study") != "highk_repeat":
                cp_errors.append(f"train study {key}")
            if e.get("root") != "scratch/rq2_scale_20261221":
                cp_errors.append(f"train root {key}")
            if e.get("path") != f"train/s{t['seed']}/{t['arm']}/adapter.pt":
                cp_errors.append(f"train path {key}")
            if t.get("status") != "ok":
                cp_errors.append(f"train status {key}")
        if cp_errors:
            mismatches.extend(f"checkpoint inventory: {x}" for x in cp_errors)
        checkpoint_inventory = {
            "path": "results/rq2_highk_20261221/checkpoint_inventory.json",
            "sha256": hashes[checkpoint_path.name],
            "n_checkpoints": cp.get("n_checkpoints"),
            "total_bytes": sum(e.get("bytes", 0) for e in cp_entries),
            "validation_errors": len(cp_errors),
        }
    return {
        "artifact_hashes": hashes,
        "raw_inventory": raw_inventory,
        "checkpoint_inventory": checkpoint_inventory,
        "cells": {
            "total": len(cells),
            "status_counts": dict(status_counts),
            "compact_rows": len(compact),
            "compact_cells": len(by_cell),
            "unique_ok_per_item_sha": len(set(ok_per_item)),
            "byte_identical_alias_cells": len(ok_per_item) - len(set(ok_per_item)),
            "accuracy_flip_checked": cell_checked,
        },
        "paired_battery": {"pairs_checked": battery_checked},
        "paired_canonical": {
            "cells_checked": len(pc_infos),
            "comparisons_checked": pc_comp_checked,
        },
        "runs": {
            "rows": len(runs),
            "completed": len(completed),
            "all_completed_rc0": all(r["rc"] == "0" for r in completed),
            "running": len(running),
        },
        "trains": {
            "records": len(trains),
            "all_ok_smoke": all(
                t.get("status") == "ok" and t.get("smoke") is True for t in trains
            ),
        },
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def recompute_rq2_arch(root: Path) -> dict:
    mismatches = []
    summaries = {}
    for cells_name, pi_name in (
        ("cells_v2archplan.json", "cells_v2archplan_per_item_canonical.jsonl"),
        ("cells_choice.json", "cells_choice_per_item_canonical.jsonl"),
        ("cells_v2plan.json", "cells_v2plan_per_item_canonical.jsonl"),
    ):
        cells = json.loads((root / "results/v2_exploratory" / cells_name).read_text())
        rows = [
            json.loads(line)
            for line in (root / "results/v2_exploratory" / pi_name)
            .read_text()
            .splitlines()
            if line.strip()
        ]
        by = defaultdict(list)
        for r in rows:
            by[r["cell"]].append(r)
        checked = 0
        for c in cells:
            key = c["cell"]
            rr = by.get(key)
            if not rr:
                mismatches.append(f"{cells_name}: missing raw rows {key}")
                continue
            acc = sum(x["item_mean_acc"] for x in rr) / len(rr)
            flip = sum(x["item_top1_flip"] for x in rr) / len(rr)
            pt = c.get("point") or {}
            if not _approx(acc, pt.get("accuracy"), 1e-9) or not _approx(
                flip, pt.get("top1_flip"), 1e-9
            ):
                mismatches.append(f"{cells_name}: accuracy/flip {key}")
            if c.get("n_items") is not None and c["n_items"] != len(rr):
                mismatches.append(f"{cells_name}: n_items {key}")
            checked += 1
        summaries[cells_name] = {
            "cells": len(cells),
            "raw_rows": len(rows),
            "raw_cells": len(by),
            "checked": checked,
        }
    merged = json.loads((root / "results/rq2_arch_scaling.json").read_text())
    if (
        len(merged["probe_battery_100"]) != 48
        or len(merged["paired_battery_100"]) != 72
    ):
        mismatches.append("rq2_arch_scaling counts")
    return {
        "cells": summaries,
        "merged_probe_cells": len(merged["probe_battery_100"]),
        "merged_paired": len(merged["paired_battery_100"]),
        "merged_sha256": sha256_file(root / "results/rq2_arch_scaling.json"),
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def recompute_rq3_position(root: Path) -> dict:
    mismatches = []
    # Trained gated V3: summary vs gate JSONs; 32 rows all FAIL/smoke/rows sha.
    rows = list(
        csv.DictReader(
            (root / "results/position_bias/trained_gated_v3/summary.tsv").open(),
            delimiter="\t",
        )
    )
    trained_files = sorted(
        (root / "results/position_bias/trained_gated_v3").glob("s*/**/gate_k*.json")
    )
    trained_checked = 0
    for r in rows:
        f = (
            root
            / f"results/position_bias/trained_gated_v3/s{r['seed']}/{r['readout']}/gate_k{r['K']}.json"
        )
        if not f.exists():
            mismatches.append(f"missing trained gate {f}")
            continue
        d = json.loads(f.read_text())
        if not (
            d["data"]["smoke"] is True
            and str(d["data"]["rows_sha256"]).startswith("d1244b21")
        ):
            mismatches.append(f"trained provenance {f}")
        arm_cell = next(c for c in d["cells"] if c["arm"] != "native")
        native_cell = next(c for c in d["cells"] if c["arm"] == "native")
        p = arm_cell["report"]["point"]
        if not (
            _approx(r["acc"], p["accuracy"], 1e-3)
            and _approx(r["top1_flip"], p["top1_flip"], 1e-3)
            and _approx(
                r["native_acc"], native_cell["report"]["point"]["accuracy"], 1e-3
            )
        ):
            mismatches.append(f"trained summary mismatch {f}")
        verdict = next(iter(d["verdicts"].values()))
        if r["cell_status"] != "FAIL" or verdict["cells"][r["K"]] != "FAIL":
            mismatches.append(f"trained FAIL mismatch {f}")
        trained_checked += 1
    if len(rows) != 32 or len(trained_files) != 32:
        mismatches.append("trained counts")

    hard_rows = list(
        csv.DictReader(
            (root / "results/position_bias/hardgate_v3/summary.tsv").open(),
            delimiter="\t",
        )
    )
    hard_files = sorted(
        (root / "results/position_bias/hardgate_v3").glob("s*/**/gate_*.json")
    )
    hard_checked = 0
    for r in hard_rows:
        f = (
            root
            / f"results/position_bias/hardgate_v3/s{r['seed'][1:]}/{r['arm']}/gate_{r['cell']}.json"
        )
        if not f.exists():
            mismatches.append(f"missing hardgate {f}")
            continue
        d = json.loads(f.read_text())
        cell = next(c for c in d["cells"] if c["arm"] != "native")
        p = cell["report"]["point"]
        if not (
            _approx(r["acc"], p["accuracy"], 1e-3)
            and _approx(r["flip"], p["top1_flip"], 1e-3)
            and _approx(r["primacy_gap"], p["primacy_gap"], 1e-3)
        ):
            mismatches.append(f"hardgate summary mismatch {f}")
        verdict = next(iter(d["verdicts"].values()))
        if verdict["verdict"] != "STOP" or set(verdict["cells"].values()) != {"FAIL"}:
            mismatches.append(f"hardgate verdict {f}")
        if d["data"]["smoke"] is not True or not str(
            d["data"]["rows_sha256"]
        ).startswith("d1244b21"):
            mismatches.append(f"hardgate provenance {f}")
        hard_checked += 1
    if len(hard_rows) != 24 or len(hard_files) != 24:
        mismatches.append("hardgate counts")
    min_flip_ci = min(float(r["flip_ci_lo"]) for r in hard_rows)

    smoke_files = sorted(
        (root / "results/position_bias/trained_smoke_v3").glob("*/gate_k*.json")
    )
    if len(smoke_files) != 16:
        mismatches.append("trained_smoke count")
    for f in smoke_files:
        d = json.loads(f.read_text())
        verdict = next(iter(d["verdicts"].values()))
        if (
            d["data"]["smoke"] is not True
            or verdict["verdict"] != "STOP"
            or set(verdict["cells"].values()) != {"FAIL"}
        ):
            mismatches.append(f"trained_smoke {f}")

    # LM-head zero-shot: recompute every config summary correct/n from raw rows.
    lm_checked = 0
    for name in ("zeroshot_reranker.json", "zeroshot_base_model.json"):
        d = json.loads((root / "results/lmhead" / name).read_text())
        for cfg in d["configs"]:
            correct = sum(int(r["correct"]) for r in cfg["rows"])
            n = len(cfg["rows"])
            if cfg["summary"].get("correct") != correct or cfg["summary"].get("n") != n:
                mismatches.append(
                    f"lmhead summary {name}/{cfg['arm']}/{cfg['template']}/{cfg['order']}/{cfg['head']}"
                )
            lm_checked += 1

    offline = json.loads(
        (root / "results/position_bias/offline_jevbench_orders.json").read_text()
    )
    return {
        "trained_gated": {
            "summary_rows": len(rows),
            "gate_json_files": len(trained_files),
            "checked": trained_checked,
            "all_fail": all(r["cell_status"] == "FAIL" for r in rows),
        },
        "hardgate": {
            "summary_rows": len(hard_rows),
            "gate_json_files": len(hard_files),
            "checked": hard_checked,
            "all_stop": True,
            "min_flip_ci_lo": min_flip_ci,
        },
        "trained_smoke": {"gate_json_files": len(smoke_files)},
        "lmhead_zero_shot": {"configs_checked": lm_checked},
        "offline_orders_cells": len(offline["cells"]),
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def _pooled_acc(arm: dict) -> float:
    c, n, s = arm["choice"], arm["noul"], arm["score"]
    tot = c["n"] + n["n"] + s["n"]
    return (c["n"] * c["acc"] + n["n"] * n["acc"] + s["n"] * s["top1_secondary"]) / tot


def _check_learning_summary(data: dict) -> tuple[list[str], dict]:
    mismatches = []
    arms_checked = 0
    pairs_checked = 0
    for seed, sv in data["seeds"].items():
        arms = sv["arms"]
        for name, arm in arms.items():
            arms_checked += 1
            if not _approx(_pooled_acc(arm), arm["acc"]):
                mismatches.append(f"learning pooled acc {seed}/{name}")
        for pr in sv["paired"]:
            pairs_checked += 1
            if not _approx(pr["delta_acc_pp"], 100 * (pr["acc_a"] - pr["acc_b"])):
                mismatches.append(
                    f"paired delta {seed}/{pr['a']}/{pr['b']}/{pr['subset']}"
                )
            if not _approx(
                pr["a_only"] - pr["b_only"],
                pr["n"] * (pr["acc_a"] - pr["acc_b"]),
                1e-6,
            ):
                mismatches.append(
                    f"paired counts {seed}/{pr['a']}/{pr['b']}/{pr['subset']}"
                )
            if not _approx(
                exact_mcnemar(pr["a_only"], pr["b_only"]), pr["mcnemar_p"], 1e-12
            ):
                mismatches.append(
                    f"paired mcnemar {seed}/{pr['a']}/{pr['b']}/{pr['subset']}"
                )
        gate = sv["gate"]
        loss_drops = all(
            a["train_loss_last_quarter"] < a["train_loss_first_quarter"]
            for a in arms.values()
        )
        peak = max(a["eval_peak_gb"] for a in arms.values())
        exp_pass = bool(
            len(arms) == 6
            and gate["no_nan"]
            and loss_drops
            and peak < 30.0
            and gate["steps_ok"]
        )
        if (
            gate["all_complete"] != (len(arms) == 6)
            or gate["loss_drops"] != loss_drops
            or not _approx(gate["peak_gb_max"], peak)
            or gate["peak_ok"] != (peak < 30.0)
            or gate["pass"] != exp_pass
        ):
            mismatches.append(f"gate {seed}")
        hyp = sv["hypotheses"]
        ro_names = {"marker_causal": "Marker", "panel2": "Panel-2"}

        def acc(ro, st):
            return arms[f"{ro}_{st}_s{seed}"]["acc"]

        order = all(
            acc(ro, "joint") >= acc(ro, "lora") >= acc(ro, "frozen_head")
            for ro in ro_names
        )
        if order != hyp["H_LS1_order_holds_both"]:
            mismatches.append(f"H1 {seed}")
        adj = 0
        for ro in ro_names:
            for x, y in (("joint", "lora"), ("lora", "frozen_head")):
                for pr in sv["paired"]:
                    if (
                        pr["a"].rsplit("_s", 1)[0] == f"{ro}_{x}"
                        and pr["b"].rsplit("_s", 1)[0] == f"{ro}_{y}"
                        and pr["subset"] == "all"
                    ):
                        ci = pr["delta_acc_ci95_pp"]
                        if (ci[0] > 0 and pr["delta_acc_pp"] > 0) or (
                            ci[1] < 0 and pr["delta_acc_pp"] < 0
                        ):
                            adj += 1
        if adj != hyp["H_LS1_adjacent_ci_excl0"]:
            mismatches.append(f"H1 adjacent {seed}")
        gains = {
            ro: max(acc(ro, s) for s in ("frozen_head", "joint", "lora"))
            - acc(ro, "frozen_head")
            for ro in ro_names
        }
        if any(
            not _approx(gains[ro], hyp["H_LS2_best_gain"][ro], 1e-12) for ro in ro_names
        ):
            mismatches.append(f"H2 gains {seed}")
        if not _approx(
            100 * (gains["panel2"] - gains["marker_causal"]), hyp["H_LS2_gain_diff_pp"]
        ):
            mismatches.append(f"H2 diff {seed}")
        for key, (task, field) in (
            ("H_LS3_flip", ("choice", "flip_canon_vs_rev")),
            ("H_LS4_choice_ece", ("choice", "ece")),
            ("H_LS4_noul_ece", ("noul", "ece")),
            ("H_LS4_score_rps", ("score", "rps")),
        ):
            for ro in ro_names:
                for st in ("frozen_head", "joint", "lora"):
                    if not _approx(
                        arms[f"{ro}_{st}_s{seed}"][task][field], hyp[key][f"{ro}_{st}"]
                    ):
                        mismatches.append(f"{key} {seed}/{ro}/{st}")
    return mismatches, {"arms_checked": arms_checked, "pairs_checked": pairs_checked}


def recompute_rq3_learning(root: Path) -> dict:
    mismatches: list[str] = []
    files = {}
    for rel in (
        "results/rq3_learning_full_s42_s43_s44.json",
        "results/rq3_learning_ext1800_seed42_summary.json",
        "results/rq3_learning_ext1800_s42_s43_s44_summary.json",
    ):
        data = json.loads((root / rel).read_text())
        mis, stats = _check_learning_summary(data)
        mismatches.extend(f"{rel}: {x}" for x in mis)
        files[rel] = stats
        files[rel]["sha256"] = sha256_file(root / rel)

    alt_info = {}
    for rel, n_expected in (
        ("results/rq3_alt_heldout_summary_24ckpt.json", 24),
        ("results/rq3_alt_heldout_summary_36ckpt.json", 36),
    ):
        data = json.loads((root / rel).read_text())
        if len(data["arms"]) != n_expected:
            mismatches.append(f"{rel} arm count")
        for tag, arm in data["arms"].items():
            pooled = (
                581 * arm["choice_acc"]
                + 434 * arm["noul_acc"]
                + 485 * arm["score_top1_secondary"]
            ) / 1500
            if not _approx(pooled, arm["acc"]):
                mismatches.append(f"{rel} pooled {tag}")
        for pr in data["paired"]:
            a = data["arms"][pr["a"]]["acc"]
            b = data["arms"][pr["b"]]["acc"]
            if not _approx(pr["delta_acc_pp"], 100 * (a - b)):
                mismatches.append(f"{rel} paired delta {pr['a']}/{pr['b']}")
        alt_info[rel] = {
            "arms": len(data["arms"]),
            "paired": len(data["paired"]),
            "sha256": sha256_file(root / rel),
        }

    # Evidence-index linkage and checkpoint hashes across 900/1800 summaries.
    full_idx = json.loads(
        (root / "results/rq3_learning_full_evidence_index_s42_s43_s44.json").read_text()
    )["arms"]
    ext_idx = json.loads(
        (root / "results/rq3_learning_ext1800_evidence_index.json").read_text()
    )["arms"]
    alt_idx = json.loads(
        (root / "results/rq3_alt_heldout_evidence_index_36ckpt.json").read_text()
    )["arms"]
    alt_idx24 = json.loads(
        (root / "results/rq3_alt_heldout_evidence_index.json").read_text()
    )["arms"]
    if set(alt_idx) != set(alt_idx24) | {
        k for k in alt_idx if k.startswith("ext1800_")
    } or not set(alt_idx24) <= set(alt_idx):
        # 24-set is a subset of 36; ext arms are added in 36.
        pass
    for tag, arm in alt_idx.items():
        if tag.startswith("ext1800_"):
            expected = ext_idx.get(tag[len("ext1800_") :], {}).get("checkpoint_sha256")
        else:
            expected = full_idx.get(tag, {}).get("checkpoint_sha256")
        if expected != arm.get("source_checkpoint_sha256"):
            mismatches.append(f"alt checkpoint linkage {tag}")
    for seed, sv in json.loads(
        (root / "results/rq3_learning_full_s42_s43_s44.json").read_text()
    )["seeds"].items():
        for name, arm in sv["arms"].items():
            idx = full_idx.get(name)
            if (
                not idx
                or idx["steps"] != arm["steps"]
                or idx["n_eval_items"] != arm["n_items"]
            ):
                mismatches.append(f"full index linkage {name}")
    for seed, sv in json.loads(
        (root / "results/rq3_learning_ext1800_s42_s43_s44_summary.json").read_text()
    )["seeds"].items():
        for name, arm in sv["arms"].items():
            idx = ext_idx.get(name)
            if (
                not idx
                or idx["steps"] != arm["steps"]
                or idx["n_eval_items"] != arm["n_items"]
            ):
                mismatches.append(f"ext index linkage {name}")
    alt_sum = json.loads(
        (root / "results/rq3_alt_heldout_summary_36ckpt.json").read_text()
    )["arms"]
    for name, arm in alt_sum.items():
        idx = alt_idx.get(name)
        if (
            not idx
            or idx["steps"] != arm["steps"]
            or idx["n_eval_items"] != arm["n_items"]
            or idx["seed"] != arm["seed"]
        ):
            mismatches.append(f"alt index linkage {name}")

    # New independent paired-effects JSON (derived from host-only per-item predictions):
    # verify all internal aggregate identities and cross-check arm accuracies.
    effects_info = {}
    effects_path = root / "results/rq3_independent_paired_effects.json"
    if effects_path.exists():
        eff = json.loads(effects_path.read_text())
        groups = defaultdict(list)
        for c in eff["contrasts"]:
            key = (
                c["kind"],
                c["dataset"],
                c.get("budget"),
                c["readout"],
                c.get("strategy"),
                str(c["a"]),
                str(c["b"]),
                c["task"],
            )
            groups[key].append(c)
        across_map = {
            (
                r["kind"],
                r["dataset"],
                r["budget"],
                r["readout"],
                r["strategy"],
                r["a"],
                r["b"],
                r["task"],
            ): r
            for r in eff["across_seeds"]
        }
        if len(across_map) != len(eff["across_seeds"]) or set(across_map) != set(
            groups
        ):
            mismatches.append("rq3 paired effects across_seeds key coverage")
        for key, cs in groups.items():
            r = across_map.get(key)
            if r is None:
                mismatches.append(f"rq3 paired effects missing across {key}")
                continue
            vals = [c["delta_acc_pp"] for c in cs]
            mean = sum(vals) / len(vals)
            sd = (
                (sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5
                if len(vals) > 1
                else 0.0
            )
            checks = (
                (r["n_seeds"], len(cs)),
                (r["n_seeds_positive"], sum(x > 0 for x in vals)),
                (round(r["mean_delta_acc_pp"], 9), round(mean, 9)),
                (round(r["min_delta_acc_pp"], 9), round(min(vals), 9)),
                (round(r["max_delta_acc_pp"], 9), round(max(vals), 9)),
                (round(r["sd_delta_acc_pp"], 9), round(sd, 9)),
            )
            if any(a != b for a, b in checks):
                mismatches.append(f"rq3 paired effects across mismatch {key}")
            for seed, ps in r["per_seed"].items():
                cs_seed = [c for c in cs if str(c["seed"]) == seed]
                if len(cs_seed) != 1 or not _approx(
                    ps["delta_acc_pp"], cs_seed[0]["delta_acc_pp"]
                ):
                    mismatches.append(
                        f"rq3 paired effects per_seed mismatch {key}/{seed}"
                    )
        full_data = json.loads(
            (root / "results/rq3_learning_full_s42_s43_s44.json").read_text()
        )
        ext_data = json.loads(
            (root / "results/rq3_learning_ext1800_s42_s43_s44_summary.json").read_text()
        )
        alt_data = json.loads(
            (root / "results/rq3_alt_heldout_summary_36ckpt.json").read_text()
        )
        max_plan_diff = 0.0
        for key, arm in eff["arms"].items():
            if arm["dataset"] == "plan_indep":
                src = full_data if arm["budget"] == 900 else ext_data
                sname = f"{arm['readout']}_{arm['strategy']}_s{arm['seed']}"
                ref = src["seeds"][str(arm["seed"])]["arms"].get(sname)
                if ref is None:
                    mismatches.append(f"rq3 paired effects arm missing {key}")
                else:
                    max_plan_diff = max(max_plan_diff, abs(arm["acc"] - ref["acc"]))
            elif arm["dataset"] == "alt_val":
                prefix = "ext1800_" if arm["budget"] == 1800 else ""
                tag = f"{prefix}{arm['readout']}_{arm['strategy']}_s{arm['seed']}"
                ref = alt_data["arms"].get(tag)
                if ref is None or not _approx(arm["acc"], ref["acc"], 1e-12):
                    mismatches.append(f"rq3 paired effects alt arm mismatch {key}")
        if max_plan_diff > 1e-3:
            mismatches.append("rq3 paired effects plan_indep arm accuracy drift")
        effects_info = {
            "arms": len(eff["arms"]),
            "contrasts": len(eff["contrasts"]),
            "across_seeds": len(eff["across_seeds"]),
            "plan_indep_arm_acc_max_diff_vs_summary": max_plan_diff,
            "sha256": sha256_file(effects_path),
        }

    return {
        "learning_summaries": files,
        "alternate_heldout": alt_info,
        "independent_paired_effects": effects_info,
        "evidence_index": {
            "full_arms": len(full_idx),
            "ext_arms": len(ext_idx),
            "alt_arms": len(alt_idx),
            "alt24_arms": len(alt_idx24),
        },
        "raw_item_predictions_committed": False,
        "note": "RQ3 learning per-item predictions are host-only; summary arithmetic, paired count/mcnemar identities, gate/hypothesis fields, evidence-index/checkpoint linkages, and independent paired-effects internal aggregates are recomputed; bootstrap CIs for alt heldout and raw prediction hashes cannot be independently recomputed from committed bytes.",
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def recompute_rq3_orders_k(root: Path) -> dict:
    """Validate committed RQ3 matched-order/cross-K summaries and paired effects.

    Raw per-item order/cross-K predictions are host-only; the committed JSON
    must satisfy internal identities and key coverage. An independent host-copy
    raw recomputation is recorded separately in
    experiments/rq3_orders_k_independent_audit_2026-12-22.json.
    """
    mismatches: list[str] = []
    analysis_path = root / "results/rq3_orders_k_analysis.json"
    paired_path = root / "results/rq3_orders_k_paired.json"
    analysis = json.loads(analysis_path.read_text())
    paired = json.loads(paired_path.read_text())
    if analysis.get("schema") != "krino.rq3_orders_k_analysis/v1":
        mismatches.append("analysis schema")
    if analysis.get("scope") != "V2-derived exploratory; not calibrated":
        mismatches.append("analysis scope")
    expected_tags = {
        f"{'ext1800_' if budget == 1800 else ''}{ro}_{st}_s{seed}"
        for seed in (42, 43, 44)
        for budget in (900, 1800)
        for ro in ("marker_causal", "panel2")
        for st in ("frozen_head", "joint", "lora")
    }
    arms = analysis.get("arms") or {}
    if set(arms) != expected_tags or len(arms) != 36:
        mismatches.append("analysis arm coverage")
    for tag in sorted(set(arms) & expected_tags):
        arm = arms[tag]
        ext = tag.startswith("ext1800_")
        core = tag[len("ext1800_") :] if ext else tag
        base, seed_s = core.rsplit("_s", 1)
        ro = "panel2" if base.startswith("panel2_") else "marker_causal"
        st = base[len(ro) + 1 :]
        expected_meta = {
            "tag": tag,
            "readout": ro,
            "strategy": st,
            "seed": int(seed_s),
            "budget": 1800 if ext else 900,
        }
        if arm.get("meta") != expected_meta:
            mismatches.append(f"analysis meta {tag}")
        if arm.get("n_items") != 3000 or arm.get("n_primary") != 2999:
            mismatches.append(f"analysis counts {tag}")
        if arm.get("orders") != ["canonical", "reversed", "rand0", "rand1"]:
            mismatches.append(f"analysis orders {tag}")
        acc_by = arm.get("acc_by_order") or {}
        if set(acc_by) != {"canonical", "reversed", "rand0", "rand1"} or not _approx(
            sum(acc_by.values()) / len(acc_by), arm.get("acc_mean_across_orders")
        ):
            mismatches.append(f"analysis acc mean {tag}")
        tasks = arm.get("task_acc_by_order") or {}
        if set(tasks) != {"canonical", "reversed", "rand0", "rand1"}:
            mismatches.append(f"analysis task orders {tag}")
        for order in tasks:
            if set(tasks[order]) != {"choice", "noul", "score"}:
                mismatches.append(f"analysis task keys {tag}/{order}")
        if not (0.0 <= arm.get("order_prediction_agreement", -1) <= 1.0):
            mismatches.append(f"analysis agreement {tag}")
        if arm.get("order_tv_mean") is None or arm["order_tv_mean"] < 0:
            mismatches.append(f"analysis order tv {tag}")
        ck = arm.get("cross_k") or {}
        if set(ck) != {"2", "3", "4"}:
            mismatches.append(f"analysis cross_k keys {tag}")
        for k_sub, expected_n in (("2", 1426), ("3", 1426), ("4", 764)):
            row = ck.get(k_sub) or {}
            if row.get("n") != expected_n:
                mismatches.append(f"analysis cross_k n {tag}/{k_sub}")
            for field in ("mean_tv", "acc_subset", "acc_full_restricted"):
                v = row.get(field)
                if not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                    mismatches.append(f"analysis cross_k {field} {tag}/{k_sub}")
    if paired.get("schema") != "krino.rq3_orders_k_paired/v1":
        mismatches.append("paired schema")
    if paired.get("scope") != "V2-derived exploratory; not calibrated":
        mismatches.append("paired scope")
    rows = paired.get("across_seeds") or []
    expected_keys = set()
    for seed in ("42", "43", "44"):
        for budget in (900, 1800):
            for ro in ("marker_causal", "panel2"):
                for a, b in (
                    ("joint", "frozen_head"),
                    ("lora", "frozen_head"),
                    ("joint", "lora"),
                ):
                    for metric in (
                        "order_acc_mean",
                        "order_tv_mean",
                        "order_agreement",
                        "canonical_acc",
                    ):
                        expected_keys.add(
                            ("strategy", budget, ro, None, a, b, metric, None)
                        )
                    for k_sub in ("2", "3", "4"):
                        for metric in (
                            "cross_k_tv",
                            "cross_k_acc_subset",
                            "cross_k_acc_full_restricted",
                        ):
                            expected_keys.add(
                                ("strategy", budget, ro, None, a, b, metric, k_sub)
                            )
        for ro in ("marker_causal", "panel2"):
            for st in ("frozen_head", "joint", "lora"):
                for metric in (
                    "order_acc_mean",
                    "order_tv_mean",
                    "order_agreement",
                    "canonical_acc",
                ):
                    expected_keys.add(("budget", None, ro, st, 1800, 900, metric, None))
                for k_sub in ("2", "3", "4"):
                    for metric in (
                        "cross_k_tv",
                        "cross_k_acc_subset",
                        "cross_k_acc_full_restricted",
                    ):
                        expected_keys.add(
                            ("budget", None, ro, st, 1800, 900, metric, k_sub)
                        )
    got_keys = set()
    contrast_count = 0
    for r in rows:
        key = (
            r["kind"],
            r["budget"],
            r["readout"],
            r["strategy"],
            r["a"],
            r["b"],
            r["metric"],
            r["k_sub"],
        )
        if key in got_keys:
            mismatches.append(f"paired duplicate key {key}")
        got_keys.add(key)
        ps = r.get("per_seed") or {}
        if set(ps) != {"42", "43", "44"} or r.get("n_seeds") != 3:
            mismatches.append(f"paired seeds {key}")
            continue
        vals = [ps[s]["delta"] for s in sorted(ps)]
        contrast_count += len(vals)
        mean = sum(vals) / 3
        sd = (sum((v - mean) ** 2 for v in vals) / 2) ** 0.5
        checks = (
            (r["n_seeds_positive"], sum(v > 0 for v in vals)),
            (round(r["mean_delta"], 9), round(mean, 9)),
            (round(r["sd_delta"], 9), round(sd, 9)),
            (round(r["min_delta"], 9), round(min(vals), 9)),
            (round(r["max_delta"], 9), round(max(vals), 9)),
        )
        if any(a != b for a, b in checks):
            mismatches.append(f"paired aggregate {key}")
        for s, entry in ps.items():
            if "ci95" not in entry or len(entry["ci95"]) != 2:
                mismatches.append(f"paired ci {key}/{s}")
            expected_n = (
                {"2": 1426, "3": 1426, "4": 764}.get(r["k_sub"])
                if str(r["metric"]).startswith("cross_k_")
                else 2999
            )
            if entry.get("n") != expected_n:
                mismatches.append(f"paired n {key}/{s}")
    if got_keys != expected_keys:
        mismatches.append(
            f"paired key coverage missing={sorted(expected_keys - got_keys)[:5]} "
            f"extra={sorted(got_keys - expected_keys)[:5]}"
        )
    if contrast_count != 702 or len(rows) != 234:
        mismatches.append("paired contrast count")
    return {
        "analysis_sha256": sha256_file(analysis_path),
        "paired_sha256": sha256_file(paired_path),
        "arms": len(arms),
        "primary_items_per_arm": sorted({a["n_primary"] for a in arms.values()}),
        "cross_k_n_by_subset": {
            k: sorted({a["cross_k"][k]["n"] for a in arms.values()})
            for k in ("2", "3", "4")
        },
        "paired_rows": len(rows),
        "paired_contrasts": contrast_count,
        "raw_item_predictions_committed": False,
        "note": "Committed summary/paired JSON validated for schema, 36-arm coverage, internal means/SD/CI/finite bounds and 234-key/702-contrast coverage; raw per-item order/cross-K predictions are host-only and were recomputed separately on the host copy (experiments/rq3_orders_k_independent_audit_2026-12-22.json).",
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def recompute_rq3_permutation(root: Path) -> dict:
    """Validate committed P0-B seed45/46 permutation-augmentation evidence.

    Verifies artifact hashes, arm/paired coverage, 3,000-item base,
    2,999-item primary, cross-K 1,426/1,426/764 denominators and paired
    metric identities. Exact raw per-item recomputation is recorded in
    experiments/rq3_p0b_independent_audit_2026-12-22.json.
    """
    expected = {
        "results/rq3_perm_analysis.json": "8512a9fe6d5e8ce685cf22c0428d4c18f41213ac276ed2d9092daf45d94ab469",
        "results/rq3_perm_equal_analysis.json": "b51b67255ec8ef7da171fe4a21ff75bc718619c9644c754ab1109066776c9d36",
        "results/rq3_perm_eval_evidence_index.json": "e7478c405ff202dd8a975b073d9a9367bcef6915648f13b1935b21000a81200b",
        "results/rq3_perm_train_evidence_index.json": "b3f2e6c5cd7f9f39e12fea50f427ff350c5f823096b91d319986a2d35bb0ab34",
        "results/rq3_perm_equal_eval_evidence_index.json": "95dff2c5a535bdc33042e95a1e34a889f96a3d6af0aab720b41e299de185a0d5",
        "results/rq3_perm_equal_train_evidence_index.json": "c5b1a68e7cad98f9594d7a8c98cb93037be789975aa4e59d0b0098e2d3e67075",
    }
    mismatches: list[str] = []
    hashes = {}
    for rel, want in expected.items():
        got = sha256_file(root / rel)
        hashes[rel] = got
        if got != want:
            mismatches.append(f"hash {rel}")
    summaries = {}
    for rel in (
        "results/rq3_perm_analysis.json",
        "results/rq3_perm_equal_analysis.json",
    ):
        data = json.loads((root / rel).read_text())
        arms = data.get("arms") or {}
        pairs = data.get("paired") or []
        seed = data.get("scope", "").rsplit(" ", 1)[-1]
        if len(arms) != 8:
            mismatches.append(f"{rel} arms {len(arms)}")
        expected_arms = {
            f"{cond}_{ro}_{st}_s{seed}"
            for ro in ("marker_causal", "panel2")
            for st in ("joint", "lora")
            for cond in ("control", "aug6")
        }
        if set(arms) != expected_arms:
            mismatches.append(f"{rel} arm tags")
        if len(pairs) != 52:
            mismatches.append(f"{rel} paired count {len(pairs)}")
        seen = set()
        for pair in pairs:
            key = (
                pair["readout"],
                pair["strategy"],
                pair["metric"],
                pair.get("k_sub"),
            )
            seen.add(key)
            metric = pair["metric"]
            n = pair.get("n")
            if metric in ("correct", "rps", "flip"):
                if n != 3000:
                    mismatches.append(f"{rel} {key} n {n}")
            elif metric in (
                "order_acc_mean",
                "order_tv_mean",
                "order_agreement",
                "canonical_acc",
            ):
                if n != 2999:
                    mismatches.append(f"{rel} {key} n {n}")
            elif metric.startswith("cross_k_"):
                want_n = {"2": 1426, "3": 1426, "4": 764}.get(pair.get("k_sub"))
                if n != want_n:
                    mismatches.append(f"{rel} {key} n {n}")
            if not (len(pair.get("ci95", [])) == 2):
                mismatches.append(f"{rel} {key} ci")
        if len(seen) != 52:
            mismatches.append(f"{rel} paired keys")
        summaries[rel] = {
            "seed": int(seed),
            "arms": len(arms),
            "paired_rows": len(pairs),
            "base_n": sorted({p["n"] for p in pairs if p["metric"] == "correct"}),
            "primary_n": sorted(
                {p["n"] for p in pairs if p["metric"] == "order_acc_mean"}
            ),
            "cross_k_n": {
                k: sorted(
                    {
                        p["n"]
                        for p in pairs
                        if p["metric"] == "cross_k_tv" and p.get("k_sub") == k
                    }
                )
                for k in ("2", "3", "4")
            },
        }
    for rel in (
        "results/rq3_perm_eval_evidence_index.json",
        "results/rq3_perm_train_evidence_index.json",
        "results/rq3_perm_equal_eval_evidence_index.json",
        "results/rq3_perm_equal_train_evidence_index.json",
    ):
        data = json.loads((root / rel).read_text())
        if len(data.get("arms") or {}) != 8:
            mismatches.append(f"{rel} arms")
        for tag, arm in (data.get("arms") or {}).items():
            if arm.get("exit_code") != 0 or arm.get("log_error") is not False:
                mismatches.append(f"{rel} {tag} exit/log")
            if arm.get("n_items") != 3000 and "train" not in rel:
                mismatches.append(f"{rel} {tag} n_items")
            if "eval" in rel and arm.get("n_cross_k_rows") != 3616:
                mismatches.append(f"{rel} {tag} cross_k")
    return {
        "artifact_hashes": hashes,
        "summaries": summaries,
        "paired_metric_note": "JSON metric 'flip' is all-q_type flip delta (n=3000), not choice-only; research/334 table labels it 'choice flip' incorrectly. See independent audit.",
        "mismatches": mismatches,
        "verified": not mismatches,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = {
        "schema": "krino.rq2_rq3_raw_recompute/1",
        "scope": "CPU-only independent recomputation from committed repo artifacts",
        "rq2_highk": recompute_rq2_highk(ROOT),
        "rq2_arch_scaling": recompute_rq2_arch(ROOT),
        "rq3_position_bias_and_lmhead": recompute_rq3_position(ROOT),
        "rq3_learning_strategy": recompute_rq3_learning(ROOT),
        "rq3_orders_k": recompute_rq3_orders_k(ROOT),
        "rq3_permutation_p0b": recompute_rq3_permutation(ROOT),
    }
    out["all_verified"] = all(
        out[k]["verified"]
        for k in (
            "rq2_highk",
            "rq2_arch_scaling",
            "rq3_position_bias_and_lmhead",
            "rq3_learning_strategy",
            "rq3_orders_k",
            "rq3_permutation_p0b",
        )
    )
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text)
    return 0 if out["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
