"""Stage 2 (read-only on V2): counterfactual re-screens. Writes new files only (mode 'x')."""
import os, json, sys, re, time, hashlib
from collections import Counter, defaultdict
from pathlib import Path
CAUSES, CORPUS, REPO, LIC, OUT, SEED = sys.argv[1:7]
sys.path.insert(0, REPO)
from data.v3 import gates as G, migrate_v2 as M
from data.intake.normalize import content_key
OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
cz = {}
for l in open(CAUSES):
    r = json.loads(l); cz[r["id"]] = r
rows = {}
for l in open(CORPUS, encoding="utf-8"):
    if l.strip():
        d = json.loads(l); rows[str(d["id"])] = d
order = list(rows)  # corpus order
lic0 = json.loads(Path(LIC).read_text())
PROT = ("jevbench_easy", "jevbench_hard", "jevbench_original", "dev_800", "authored_holdout", "authored144")
TRAIN_TOK = re.compile(r"(?:^|[-_])train(?:[-_]|$)", re.I)

def repair(row):
    q, lab, t = row["question"], row.get("label"), row["question"]["type"]
    if t == "noul" and isinstance(lab, str) and lab in ("true", "false"):
        return lab == "true", "str_bool"
    if t == "score" and isinstance(lab, str) and re.fullmatch(r"\d+", lab) and isinstance(q.get("criteria"), list) and 0 <= int(lab) < len(q["criteria"]):
        return int(lab), "str_int"
    return None

def public_train_provable(rid):
    return bool(TRAIN_TOK.search(rid)) and G.public_split_token(rid) is None

# scenario flags, ordered loosest-last; each step relaxes exactly one thing relative to the previous
SCEN = [
    ("S1_abs_cluster",   dict(abs="cluster", repair=False, fam=False, seed=False)),
    ("S2_label_repair",  dict(abs="cluster", repair=True,  fam=False, seed=False)),
    ("S3_family_train",  dict(abs="cluster", repair=True,  fam=True,  seed=False)),
    ("S4_seed_family",   dict(abs="cluster", repair=True,  fam=True,  seed=True)),
    ("S5_abs_unprotected", dict(abs="none",  repair=True,  fam=True,  seed=True)),
]
RUN2 = ("R0_run2_repro", dict(abs="all", repair=False, fam=False, seed=False))

def screen(rid, f):
    """Return (reasons list, repaired-label tuple|None). Empty list = passes screening."""
    r = cz[rid]; row = rows[rid]; why = []; rep = None
    if r["label"]:
        if f["repair"] and r["label"].split(":", 1)[1] in ("score_not_level", "noul_not_bool"):
            x = repair(row)
            if x is not None and M.label_ok({**row, "label": x[0]}) is None: rep = x
        if rep is None: why.append(r["label"])
    if r["sentinel"]: why.append(r["sentinel"])
    if r["constlabel"]: why.append("constant_label_sentinel")
    if r["srcsplit"]:
        if r["srcsplit"].startswith("benchmark_family"):
            if not (f["fam"] and public_train_provable(rid)): why.append(r["srcsplit"] if not f["fam"] else "benchmark_family_public_split_not_provably_train:" + r["srcsplit"].split(":")[1])
        else: why.append(r["srcsplit"])
    if r["seed"] and not f["seed"]: why.append(f"benchmark_family_seed:{r['seed']}")
    if r["heldout"]: why.append("protected_heldout_id_or_cluster")
    for n in PROT:
        if n in r["ref"]: why.append(f"protected_{'exact_content' if r['ref'][n][0]=='exact' else 'near_duplicate'}:{n}")
        if n in r["shg"]: why.append(f"protected_shingle_{'hard' if r['shg'][n][0]>=3 else 'needs_adjudication'}:{n}")
    for n in ("v2_plan_val_external", "v2_legacy_eval", "v2_heldout_rows"):
        if n in r["ref"]: why.append(f"protected_{'exact_content' if r['ref'][n][0]=='exact' else 'near_duplicate'}:{n}")
    if r["legacy_split"] in ("test", "validation") and "v2_legacy_eval" not in r["ref"]: why.append("legacy_eval_split")
    if f["abs"] == "all":
        if "abstention_eval" in r["ref"]: why.append(f"protected_{'exact_content' if r['ref']['abstention_eval'][0]=='exact' else 'near_duplicate'}:abstention_eval")
        if "abstention_eval" in r["shg"]: why.append(f"protected_shingle_{'hard' if r['shg']['abstention_eval'][0]>=3 else 'needs_adjudication'}:abstention_eval")
    elif f["abs"] == "cluster":
        if r["abs_id"] or r["abs_cluster"]: why.append("abstention_instrument_cluster")
        elif "abstention_eval" in r["ref"]: why.append("abstention_instrument_content_overlap")
    return why, rep

def lic(row, gen):
    l = dict(lic0)
    if gen: l["_generator_terms"] = gen
    return M.resolve_license(row, l)

def dedup(cands, keyfun):
    """cands: list of ids passing screening. Returns (kept, dropped{id:(kind,of)}, conflicts)"""
    by = defaultdict(list); ck = {}
    for rid in cands:
        row = rows[rid]; c = G.canon(row); c["label"] = row.get("label"); ck[rid] = (c, content_key(c)); by[ck[rid][1]].append(rid)
    conflict = set()
    for k, ids in by.items():
        if len({json.dumps(rows[i].get("_lab", rows[i].get("label"))) for i in ids}) > 1: conflict.update(ids)
    idx = G.CandidateIndex(); kept = []; dropped = {}
    for rid in sorted((i for i in cands if i not in conflict), key=keyfun):
        h = idx.check(ck[rid][0])
        if h: dropped[rid] = h; continue
        idx.add(ck[rid][0]); kept.append(rid)
    return kept, dropped, conflict

def run(name, f, rank):
    scr, repd = {}, {}
    for rid in order:
        w, rp = screen(rid, f); scr[rid] = w
        if rp: repd[rid] = rp
    # apply repairs onto a copy of the label used for conflict detection + output
    for rid, (v, how) in repd.items(): rows[rid]["_lab"] = v
    cands = [rid for rid in order if not scr[rid]]
    kf = (lambda rid: (rank.get(rid, 99), hashlib.sha256(f"{SEED}|{rid}".encode()).hexdigest())) if rank is not None else \
         (lambda rid: hashlib.sha256(f"{SEED}|{rid}".encode()).hexdigest())
    kept, dropped, conflict = dedup(cands, kf)
    for rid in repd: pass
    return scr, repd, cands, kept, dropped, conflict

results = {}
ONLY=set(filter(None,os.environ.get('ONLY','').split(',')))
# rank by first scenario that admits each row (for monotone dedup priority)
scr_by = {}; rep_by = {}
for nm, f in SCEN:
    s, rp = {}, {}
    for rid in order:
        w, r_ = screen(rid, f); s[rid] = w
        if r_: rp[rid] = r_
    scr_by[nm] = s; rep_by[nm] = rp
rank = {}
for i, (nm, f) in enumerate(SCEN):
    for rid in order:
        if rid not in rank and not scr_by[nm][rid]: rank[rid] = i
summary = {}
for i, (nm, f) in enumerate(SCEN):
    if ONLY and nm not in ONLY: continue
    s, rp = scr_by[nm], rep_by[nm]
    for rid in order: rows[rid].pop("_lab", None)
    for rid, (v, how) in rp.items(): rows[rid]["_lab"] = v
    cands = [rid for rid in order if not s[rid]]
    kf = lambda rid: (rank[rid], hashlib.sha256(f"{SEED}|{rid}".encode()).hexdigest())
    kept, dropped, conflict = dedup(cands, kf)
    lA = Counter(lic(rows[rid], None)[0] for rid in kept)
    lB = Counter(lic(rows[rid], "restrictive")[0] for rid in kept)
    lt = Counter(rows[rid]["question"]["type"] for rid in kept)
    nrep = sum(1 for rid in kept if rid in rp)
    summary[nm] = dict(screen_pass=len(cands), label_conflict=len(conflict), exact_dup=sum(1 for v in dropped.values() if v[0] == "exact_duplicate"),
                       near_dup=sum(1 for v in dropped.values() if v[0] == "near_duplicate"), deduped_kept=len(kept), repaired_in_kept=nrep,
                       task=dict(lt), license_file_as_is=dict(lA), license_generator_restrictive=dict(lB))
    print(nm, json.dumps(summary[nm]), f"{time.time()-t0:.0f}s", flush=True)
    # artifacts: full ledger (every V2 row, all independent reasons) + kept rows
    led = OUT / f"ledger.{nm}.jsonl"; kr = OUT / f"rows.{nm}.jsonl"
    keptset = set(kept)
    with open(led, "x") as lf, open(kr, "x") as rf:
        for rid in order:
            r = cz[rid]; row = rows[rid]
            if s[rid]: st, why = "quarantined" if not str(s[rid][0]).startswith("invalid_label") else "rejected", s[rid]
            elif rid in conflict: st, why = "quarantined", ["label_conflict"]
            elif rid in dropped: st, why = "rejected", [f"{dropped[rid][0]}_of:{dropped[rid][1]}"]
            else:
                st, why = "candidate", []
            e = {"old_id": rid, "source": row["source"], "task": r["task"], "legacy_split": r["legacy_split"], "state": st, "reasons": why}
            if rid in rp: e["label_repair"] = {"from": row["label"], "to": rp[rid][0], "rule": rp[rid][1]}
            lf.write(json.dumps(e, ensure_ascii=False) + "\n")
            if rid in keptset:
                tier = "strict" if rank[rid] <= 1 else ("exploratory_family_train" if rank[rid] == 2 else ("exploratory_seed_family" if rank[rid] == 3 else "exploratory_abstention_unprotected"))
                out = {"old_id": rid, "source": row["source"], "task_type": r["task"], "state": row["state"], "question": row["question"],
                       "label": rows[rid].get("_lab", row["label"]), "group": row.get("group"), "cluster_id": G.cluster_id(row),
                       "content_sha256": content_key({**G.canon(row), "label": rows[rid].get("_lab", row["label"])}), "tier": tier,
                       "legacy_split": row.get("split"), "provenance": row.get("provenance"),
                       "benchmark_provenance": ({"family": r["seed"], "seed_source": r["seed_src"], "kind": "seed"} if r["seed"] else
                                                {"family": (r["srcsplit"] or "").split(":")[1], "kind": "source"} if (r["srcsplit"] or "").startswith("benchmark_family") else None),
                       "label_repair": ({"from": row["label"], "rule": rp[rid][1]} if rid in rp else None),
                       "license": {"file_as_is": lic(row, None), "generator_restrictive": lic(row, "restrictive")}}
                rf.write(json.dumps(out, ensure_ascii=False) + "\n")
json.dump(summary, open(OUT / ("scenario_summary.%s.json" % ("_".join(sorted(ONLY)) or "all")), "x"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
