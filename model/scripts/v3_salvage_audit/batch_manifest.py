# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
import json
import hashlib
import collections as C
import sys
from pathlib import Path

d = Path(sys.argv[1])
pre = Path(sys.argv[2])
gate = json.load(open(sys.argv[3]))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = [json.loads(l) for l in open(d / "train.jsonl")]
rep = json.load(open(d / "repair_manifest.json"))
pm = json.load(open(pre / "manifest.json"))
cnt = lambda key, rs: dict(
    sorted(C.Counter(key(r) for r in rs).items(), key=lambda x: -x[1])
)
tiers = {}
for t in ("strict", "exploratory_benchmark_derived"):
    rs = [r for r in rows if r["tier"] == t]
    tiers[t] = {
        "rows": len(rs),
        "by_task": cnt(lambda r: r["task_type"], rs),
        "by_source": cnt(lambda r: r["source"], rs),
        "by_license_verdict": cnt(lambda r: r["license_verdict"], rs),
        "by_license_blocker": cnt(lambda r: r["license_blocker"], rs),
        "by_benchmark_tag": cnt(lambda r: r["benchmark_tag"], rs),
        "label_repaired": sum(r["label_repaired"] for r in rs),
    }
man = {
    "schema": "krino.v3.v2_salvage_batch/2",
    "admitted": False,
    "status": "SCREENED AND GATE-REPAIRED, NOT ADMITTED: generator terms unresolved; no licence approved; owner authorisation required; exploratory tier is benchmark-derived and train-only",
    "v2_corpus_sha256": pm["v2_corpus_sha256"],
    "v2_status": "FAIL (unchanged); V2 corpus, ledger and heldout manifest untouched",
    "recipe_sha256": pm["recipe_sha256"],
    "split_seed": pm["split_seed"],
    "eval_fraction": pm["eval_fraction"],
    "files": {
        "train.jsonl": {"rows": len(rows), "sha256": sha(d / "train.jsonl")},
        "withheld_global_split_eval.jsonl": {
            "sha256": sha(d / "withheld_global_split_eval.jsonl")
        },
        "gate_excluded.jsonl": {
            "rows": rep["excluded"],
            "sha256": sha(d / "gate_excluded.jsonl"),
        },
    },
    "tiers": tiers,
    "gate_exclusions": {
        "by_tier_reason": rep["excluded_by_tier_reason"],
        "note": "every excluded row is preserved in gate_excluded.jsonl with its reason; siblings share the state of an excluded row",
    },
    "independent_gate_strict_tier": {
        "result": gate["result"],
        "report_sha256": gate["report_sha256"],
        "binding": gate["binding"],
        "checks": {
            k: [v["status"], v["violations"]] for k, v in gate["checks"].items()
        },
    },
    "references_independent": [
        "jevbench (231, reference)",
        "dev_800 (789 states)",
        "authored_holdout (198)",
        "authored144 (108)",
        "V2 official heldout ids + V2 non-train rows (item hashes)",
    ],
    "references_v2_derived_not_used_to_block": [
        "abstention_eval (11,262 rows: donors are V2 train rows)",
        "refs_external_val (58,708 rows: all V2 ids)",
    ],
    "inputs_ledgers": {
        "strict": pm["strict_ledger_sha256"],
        "exploratory": pm["exploratory_ledger_sha256"],
    },
}
(d / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
print(
    json.dumps(
        {k: man[k] for k in ("files", "independent_gate_strict_tier")}, indent=1
    )[:1800]
)
print({t: (v["rows"], v["by_task"]) for t, v in tiers.items()})
