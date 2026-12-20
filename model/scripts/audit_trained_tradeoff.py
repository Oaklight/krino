"""Audit results/trained_tradeoff/table*.json against the raw gate files (read-only, torch-free).

The raw gate files hold host paths and stay out of the repository; pass their directories.
Usage: audit_trained_tradeoff.py <results-dir> <gates-dir> <hard-gates-dir> [out.json]

Checks are independent of tradeoff_table.py: the raw JSON is read again with its own field walk.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ("panel2", "list_score_chain", "marker_causal", "list_score_cand_tree")
SEEDS = (42, 43)
TOL = 1e-12


def load(p):
    return json.loads(Path(p).read_text())


def trained_cell(g, arm):
    cs = [c for c in g["cells"] if c["arm"] == arm and c["status"] == "ok"]
    assert len(cs) == 1, (arm, [c["arm"] for c in g["cells"]])
    return cs[0]


def native_cell(g):
    cs = [c for c in g["cells"] if c["arm"] == "native" and c["status"] == "ok"]
    assert len(cs) == 1
    return cs[0]


def main(results, gates, hard, out=None):
    results, gates, hard = Path(results), Path(gates), Path(hard)
    t = load(results / "trained_tradeoff" / "table.json")
    th = load(results / "trained_tradeoff" / "table_hard.json")
    problems, facts = [], {}

    def need(cond, msg):
        if not cond:
            problems.append(msg)

    # 1. table.json: 4 arms x 2 seeds x K in (32, 256) = 16 rows, each equal to the raw cell
    need(len(t) == 16, f"table.json has {len(t)} rows, expected 16")
    need(Counter((r["seed"], r["arm"], r["k"]) for r in t) == Counter((s, a, k) for s in SEEDS for a in ARMS for k in (32, 256)),
         "table.json (seed, arm, K) set is not the full 2x4x2 grid")
    for r in t:
        g = load(gates / f"s{r['seed']}" / r["arm"] / f"gate_k{r['k']}.json")
        c = trained_cell(g, r["arm"])
        pt = c["report"]["point"]
        for a, b in ((r["acc"], pt["accuracy"]), (r["flip"], pt["top1_flip"]), (r["primacy_gap"], pt["primacy_gap"]),
                     (r["acc_ci"][0], c["report"]["ci95"]["accuracy"][0]), (r["acc_ci"][1], c["report"]["ci95"]["accuracy"][1])):
            need(abs(a - b) < TOL, f"table.json {r['seed']}/{r['arm']}/K{r['k']} differs from raw: {a} vs {b}")
        need(r["verdict"] == g["verdicts"][f"retained/{r['arm']}"]["verdict"], f"verdict mismatch {r['seed']}/{r['arm']}/K{r['k']}")
        need(c["distractors"] == "random" and c["long_factor"] == 1 and int(c["k"]) == r["k"], f"cell condition mismatch {r['seed']}/{r['arm']}/K{r['k']}")

    # 2. table_hard.json: 4 arms x 2 seeds x 3 configurations = 24 rows
    confs = (("hard", 1, 32), ("hard", 1, 256), ("random", 3, 32))
    need(Counter((r["seed"], r["arm"], r["distractors"], r["long_factor"], r["k"]) for r in th) ==
         Counter((s, a, d, lf, k) for s in SEEDS for a in ARMS for d, lf, k in confs), "table_hard.json is not the full 2x4x3 grid")
    for r in th:
        d, lf, k = r["distractors"], r["long_factor"], r["k"]
        g = load(hard / f"s{r['seed']}" / r["arm"] / f"gate_{d}_lf{lf}_k{k}.json")
        for who, c in (("trained", trained_cell(g, r["arm"])), ("native", native_cell(g))):
            pt = c["report"]["point"]
            need(abs(r[who]["acc"] - pt["accuracy"]) < TOL and abs(r[who]["flip"] - pt["top1_flip"]) < TOL
                 and abs(r[who]["primacy_gap"] - pt["primacy_gap"]) < TOL, f"table_hard {who} differs {r['seed']}/{r['arm']}/{d}/{lf}/{k}")
            need((c["distractors"], c["long_factor"], int(c["k"])) == (d, lf, k), f"table_hard cell condition mismatch {r['seed']}/{r['arm']}")

    # 3. comparability across the random (table.json) and hard/long (table_hard.json) source files
    prov = defaultdict(set)
    files = [(f"s{s}/{a}/gate_k{k}.json", gates / f"s{s}" / a / f"gate_k{k}.json", "random") for s in SEEDS for a in ARMS for k in (32, 256)]
    files += [(f"s{s}/{a}/gate_{d}_lf{lf}_k{k}.json", hard / f"s{s}" / a / f"gate_{d}_lf{lf}_k{k}.json", "hard") for s in SEEDS for a in ARMS for d, lf, k in confs]
    for name, p, group in files:
        g = load(p)
        a = g["_provenance"]["args"]
        for key in ("n_items", "n_null", "n_random", "n_boot", "budget_min", "seed", "dtype", "base_head", "model"):
            prov[(group, key)].add(str(a.get(key)))
        prov[(group, "rows_sha256")].add(g["data"]["rows_sha256"])
        prov[(group, "n_test")].add(str(g["data"]["n_test"]))
        prov[(group, "smoke")].add(str(g["data"]["smoke"]))
        prov[(group, "code_commit")].add(str(g["_provenance"]["code_commit"]))
        prov[(group, "revision")].add(str(g["_provenance"]["revision"]))
        prov[(group, "merged_modules")].add(str(g["adapter_layers_merged"]))
        prov[(group, "null_runs")].add(str(len(g["null"])))
    diff = {}
    for key in sorted({k for (_, k) in prov}):
        a, b = prov.get(("random", key), set()), prov.get(("hard", key), set())
        diff[key] = {"random_group": sorted(a), "hard_group": sorted(b), "same": a == b and len(a) == 1}
    facts["provenance_by_group"] = diff
    for key in ("n_items", "seed", "dtype", "rows_sha256", "n_test", "smoke", "revision", "merged_modules", "model", "base_head"):
        need(diff[key]["same"], f"{key} differs between the random-group and hard-group gate files: {diff[key]}")
    facts["not_comparable"] = [k for k in ("n_null", "n_random", "n_boot", "budget_min") if not diff[k]["same"]]
    facts["unresolved_code_commit"] = diff["code_commit"]["random_group"] + diff["code_commit"]["hard_group"]
    facts["null_runs_present"] = {k: v for k, v in diff["null_runs"].items() if k != "same"}

    # 4. training-side comparability: split sizes and plan digests per seed (result.json next to the random-group gates)
    res = {s: {a: load(gates / f"s{s}" / a / "result.json") for a in ARMS} for s in SEEDS}
    for s in SEEDS:
        need(len({res[s][a]["plan_sha256"] for a in ARMS}) == 1, f"seed {s}: plan digest differs across arms")
        need(len({(res[s][a]["n_train"], res[s][a]["n_val"], res[s][a]["n_test_protected"]) for a in ARMS}) == 1, f"seed {s}: split sizes differ across arms")
        need(len({res[s][a]["args"]["steps"] for a in ARMS}) == 1 and len({res[s][a]["args"]["lr"] for a in ARMS}) == 1, f"seed {s}: budget differs across arms")
    need(res[42]["panel2"]["plan_sha256"] != res[43]["panel2"]["plan_sha256"], "plans of seeds 42 and 43 are identical")
    facts["plan_sha256_by_seed"] = {s: res[s]["panel2"]["plan_sha256"][:16] for s in SEEDS}
    facts["split_sizes"] = {s: [res[s]["panel2"]["n_train"], res[s]["panel2"]["n_val"], res[s]["panel2"]["n_test_protected"]] for s in SEEDS}
    facts["train_wall_s"] = {f"s{s}/{a}": res[s][a]["wall_s"] for s in SEEDS for a in ARMS}
    facts["train_final_loss"] = {f"s{s}/{a}": round(res[s][a]["final"]["loss"], 3) for s in SEEDS for a in ARMS}

    # 5. are the two seeds independent evidence? same test items and probe seed in every gate file
    facts["seed_independence"] = ("both seeds gate the same protected test rows with the same 100 items and probe seed 0; "
                                  "they differ in training plan and adapter only")

    # 6. claims in note 319 recomputed from the tables
    tn = [r for r in t if r["k"] == 256]
    facts["k256_acc_by_arm"] = {a: sorted(round(r["acc"], 2) for r in tn if r["arm"] == a) for a in ARMS}
    facts["k256_flip_by_arm"] = {a: sorted(round(r["flip"], 2) for r in tn if r["arm"] == a) for a in ARMS}
    nat = []
    for s in SEEDS:
        for a in ARMS:
            for k in (32, 256):
                nat.append((k, native_cell(load(gates / f"s{s}" / a / f"gate_k{k}.json"))["report"]["point"]["accuracy"]))
    facts["native_acc_range_by_k"] = {k: [round(min(v for kk, v in nat if kk == k), 3), round(max(v for kk, v in nat if kk == k), 3)] for k in (32, 256)}
    need(all(r["verdict"] == "STOP" for r in t) and all(r["verdict"] == "STOP" for r in th), "not every verdict is STOP")
    # trained accuracy below the same file's native cell everywhere?
    below = [(r["seed"], r["arm"], r["k"], r["distractors"], r["long_factor"]) for r in th if r["trained"]["acc"] >= r["native"]["acc"]]
    facts["cells_where_trained_acc_ge_native"] = below
    out_doc = {"problems": problems, "facts": facts, "n_files_read": len(files) + len(SEEDS) * len(ARMS)}
    if out:
        Path(out).write_text(json.dumps(out_doc, indent=1, sort_keys=True))
    print(json.dumps(out_doc, indent=1, sort_keys=True))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
