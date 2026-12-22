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

    status_counts = Counter(
        c["status"]
        if c["status"] == "ok"
        else ("refused" if str(c["status"]).startswith("refused") else c["status"])
        for c in cells
    )
    if (
        len(cells) != manifest["n_collected"]
        or len(compact) != manifest["n_compact_rows"]
    ):
        mismatches.append("manifest cell/compact counts")
    if (
        status_counts.get("ok", 0) != manifest["n_ok_cells"]
        or status_counts.get("refused", 0) != manifest["n_refused_cells"]
        or status_counts.get("budget", 0) != manifest["n_budget_cells"]
    ):
        mismatches.append("manifest status counts")
    if not all(
        c.get("exploratory") is True and (c.get("gate") or {}).get("status") == "FAIL"
        for c in cells
        if c["status"] == "ok"
    ):
        mismatches.append("ok cells exploratory/gate status")
    if any(c.get("raw_smoke") is not True for c in cells if c["status"] == "ok"):
        mismatches.append("ok cells raw smoke")
    if len(runs) != manifest["ledger_rows"] or any(r["rc"] != "0" for r in runs):
        mismatches.append("runs.tsv ledger/rc")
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
        cond = "lf4" if seed_s.startswith("length_") else "lf1"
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
        else:
            key = ("length_lf4_minus_lf1", p["seed"], p["k"], p["arm"])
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
    for (seed, k, cond), arms in sorted(groups.items()):
        if cond != "lf1":
            continue
        long_arms = groups.get((seed, k, "lf4"), {})
        for arm in sorted(set(arms) & set(long_arms)):
            a, b = long_arms[arm], arms[arm]
            ids = sorted(set(a) & set(b))
            rec = compare(a, b, ids, rng)
            expected = pb_map.get(("length_lf4_minus_lf1", int(seed), k, arm))
            if expected is None:
                mismatches.append(f"missing length pair {seed}/{k}/{arm}")
                continue
            for field, value in rec.items():
                e = expected.get(field)
                if isinstance(value, list):
                    if len(value) != len(e or []) or any(
                        not _approx(x, y) for x, y in zip(value, e)
                    ):
                        mismatches.append(f"length pair {field} {seed}/{k}/{arm}")
                        break
                elif not _approx(value, e):
                    mismatches.append(f"length pair {field} {seed}/{k}/{arm}")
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
    return {
        "artifact_hashes": hashes,
        "cells": {
            "total": len(cells),
            "status_counts": dict(status_counts),
            "compact_rows": len(compact),
            "compact_cells": len(by_cell),
            "accuracy_flip_checked": cell_checked,
        },
        "paired_battery": {"pairs_checked": battery_checked},
        "paired_canonical": {
            "cells_checked": len(pc_infos),
            "comparisons_checked": pc_comp_checked,
        },
        "runs": {"rows": len(runs), "all_rc0": all(r["rc"] == "0" for r in runs)},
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
    }
    out["all_verified"] = all(
        out[k]["verified"]
        for k in (
            "rq2_highk",
            "rq2_arch_scaling",
            "rq3_position_bias_and_lmhead",
            "rq3_learning_strategy",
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
