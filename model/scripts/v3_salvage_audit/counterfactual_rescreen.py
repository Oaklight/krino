# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Counterfactual re-screens of the pinned V2 corpus using production's own screen() (read-only; V2 untouched).
Scenarios change one named rule at a time and write only to --out. Nothing here approves a licence."""

import argparse
import json
import re
import sys
import collections as C
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--scenario", required=True)
ap.add_argument("--corpus", required=True)
ap.add_argument("--refs", required=True)
ap.add_argument("--abst", required=True)
ap.add_argument("--ext", required=True)
ap.add_argument("--heldout", required=True)
ap.add_argument("--licenses", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.repo)
from data.v3 import migrate_v2 as M
from data.v3 import gates as G

SC = {  # abst/ext are V2-DERIVED references (circular for V2 rows); jevbench, dev_800, authored* are independent
    "A1_STRICT_INDEP_ONLY": dict(abst=False, ext=False, bench=True, repair=False),
    "A2_STRICT_INDEP_REPAIR": dict(abst=False, ext=False, bench=True, repair=True),
    "A3_TRAIN_ONLY_EXPLORATORY": dict(abst=False, ext=False, bench=False, repair=True),
    "A0_RUN2_REPRO": dict(abst=True, ext=False, bench=True, repair=False),
}[a.scenario]
refs = Path(a.refs)
prot = {
    n: refs / f"{f}.jsonl"
    for n, f in (
        ("jevbench_easy", "easy"),
        ("jevbench_hard", "hard"),
        ("jevbench_original", "original"),
        ("dev_800", "dev_800"),
        ("authored_holdout", "authored_holdout"),
        ("authored144", "authored144"),
    )
}
if SC["abst"]:
    prot["abstention_eval"] = Path(a.abst)
if SC["ext"]:
    prot["external_val"] = Path(a.ext)
BOOL_TEXT = {"true": True, "false": False}
repaired = {}
orig_read = M.read_rows


def read_repaired(p):
    for r in orig_read(p):
        if (
            SC["repair"]
            and r.get("source") == "typed_decisions"
            and r.get("provenance") == "gold"
            and r.get("answerable") is not False
        ):
            lab, t = r.get("label"), r["question"].get("type")
            new = None
            # Lossless type repair of a stored bool string, corpus-side (not a scorer polarity parse).
            if (
                t == "noul"
                and isinstance(lab, str)
                and lab.strip().lower() in BOOL_TEXT
            ):
                new = BOOL_TEXT[lab.strip().lower()]
            elif (
                t == "score"
                and isinstance(lab, str)
                and re.fullmatch(r"\d+", lab.strip())
            ):
                new = int(lab.strip())
            if new is not None:
                repaired[str(r["id"])] = {"task": t, "from": lab, "to": new}
                r = {
                    **r,
                    "label": new,
                    "label_kind": r.get("label_kind") or "repaired_type",
                }
        yield r


M.read_rows = read_repaired
if not SC["bench"]:
    G.families = (
        lambda: []
    )  # benchmark-family denylist off (public eval-split gate stays on)
    M.seed_source = lambda row: None  # seed-lineage exclusion off
recipe = json.loads(G.RECIPE.read_text())
seed, frac = recipe["split"]["seed"], float(recipe["split"]["eval_fraction"])
lic = json.loads(Path(a.licenses).read_text())
res = M.screen(Path(a.corpus), prot, Path(a.heldout), lic, {}, seed, frac)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
led = res["ledger"]
(out / "ledger.jsonl").write_text(
    "".join(
        json.dumps({k: v for k, v in e.items() if k != "content_key"}) + "\n"
        for e in sorted(led.values(), key=lambda e: e["old_id"])
    )
)
(out / "label_repairs.json").write_text(json.dumps(repaired, indent=0))
cnt = C.Counter((e["state"], (e["reason"] or "").split(":")[0]) for e in led.values())
summ = {
    "scenario": a.scenario,
    "settings": SC,
    "references": res["protected"],
    "n_rows": res["n_rows"],
    "eligible_permissive": len(res["rows"]),
    "pending": res["pending"],
    "label_repairs": len(repaired),
    "by_state_reason": {f"{k[0]}|{k[1]}": v for k, v in sorted(cnt.items())},
}
(out / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
