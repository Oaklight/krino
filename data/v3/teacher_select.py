"""Per-task teacher selection from a matched-gold ledger.

Rule (fixed before any result was read, policy ``teacher-policy/v1``):
  * matched rows only: a row counts for a type if every teacher has a usable original answer
    (and, for choice, a usable reversed answer);
  * choice teachers whose argmax flips under option reversal on > 20% of rows are disqualified;
  * the winner has the best gold accuracy AND the best mean NLL, and its paired NLL advantage over
    the runner-up has a bootstrap CI95 that excludes 0;
  * otherwise the type is ``tie_default`` and uses ``jev`` (the project's reference teacher).
No mixing or averaging: one teacher per type.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "probing" / "scripts"))
import drex_pilot as dp  # noqa: E402

POLICY = "teacher-policy/v1"
FLIP_MAX = 0.20


def load(ledger: Path) -> dict:
    recs: dict = defaultdict(dict)
    for line in ledger.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == 200 and not r.get("error"):
                recs[r["teacher"]][(r["id"], r["variant"])] = r
    return recs


def select(rows: list[dict], recs: dict, teachers: list[str], seed: int = 0) -> dict:
    import random
    rng = random.Random(seed)
    out: dict = {"policy": POLICY, "flip_max": FLIP_MAX, "types": {}}
    for kind in ("choice", "noul", "score"):
        items = []
        for row in rows:
            if row["question"]["type"] != kind:
                continue
            gold = dp.gold_index(row)
            need = [("original",)] + ([("reversed",)] if kind == "choice" else [])
            if gold is None or any((row["id"], v[0]) not in recs[t] for t in teachers for v in need):
                continue
            item = {"gold": gold, "source": row["source"]}
            for t in teachers:
                item[t] = recs[t][(row["id"], "original")]["parsed"]["probs"]
                if kind == "choice":
                    item[t + "_rev"] = recs[t][(row["id"], "reversed")]["parsed"]["probs"]
            items.append(item)
        stats: dict = {}
        for t in teachers:
            hits = [int(dp.argmax(i[t]) == i["gold"]) for i in items]
            s = {"n": len(items), "accuracy": dp.r4(statistics.fmean(hits)) if items else None,
                 "nll": dp.r4(statistics.fmean(dp.nll(i[t], i["gold"]) for i in items)) if items else None,
                 "brier": dp.r4(statistics.fmean(dp.brier(i[t], i["gold"]) for i in items)) if items else None,
                 "ece": dp.r4(dp.ece([max(i[t]) for i in items], hits)) if items else None}
            if kind == "choice" and items:
                s["flip_rate"] = dp.r4(statistics.fmean(float(dp.argmax(i[t]) != dp.argmax(i[t + "_rev"])) for i in items))
                s["accuracy_reversed"] = dp.r4(statistics.fmean(float(dp.argmax(i[t + "_rev"]) == i["gold"]) for i in items))
            stats[t] = s
        elig = [t for t in teachers if items and not (kind == "choice" and stats[t]["flip_rate"] > FLIP_MAX)]
        decision, why, delta = "jev", "tie_default", None
        if items and len(elig) >= 2:
            by_nll = sorted(elig, key=lambda t: stats[t]["nll"])
            best, second = by_nll[0], by_nll[1]
            d = [dp.nll(i[best], i["gold"]) - dp.nll(i[second], i["gold"]) for i in items]
            ci = dp.paired_bootstrap(d)
            delta = {"best": best, "runner_up": second, "nll_delta": dp.r4(statistics.fmean(d)),
                     "ci95": [dp.r4(x) for x in ci] if ci else None}
            best_acc = max(stats[t]["accuracy"] for t in elig)
            if ci and ci[1] < 0 and stats[best]["accuracy"] >= best_acc:
                decision, why = best, "winner"
        elif items and len(elig) == 1:
            decision, why = elig[0], "only_eligible"
        out["types"][kind] = {"n_matched": len(items), "stats": stats, "eligible": elig,
                              "decision": decision, "reason": why, "best_vs_runner_up": delta}
    out["assignment"] = {k: v["decision"] for k, v in out["types"].items()}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teachers", default="jev,commercial,free")
    a = ap.parse_args(argv)
    res = select(dp.read_jsonl(Path(a.rows)), load(Path(a.ledger)), a.teachers.split(","))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"assignment": res["assignment"], **{k: {"n": v["n_matched"], "reason": v["reason"]} for k, v in res["types"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
