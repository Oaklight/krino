"""Join post-training gate metrics (position-bias gate files) with merged-adapter latency into one table.

Inputs: gate files (copied from the training host, not committed because they hold host paths; pass their directory as argv[2]) gates/s<seed>/<arm>/gate_k<K>.json and latency_trained/ig_trained_<arm>.jsonl.
The accuracy and flip numbers are copied, not recomputed; the quality gate is owned by the position-bias lane.
"""
import json
import sys
from pathlib import Path

ARMS = {"panel2": "panel2", "list_score_chain": "list_score_chain", "marker_causal": "marker_causal",
        "list_score_cand_tree": "list_score_tree"}


def latency(root: Path, arm: str, k: int, ctx: int = 1024):
    f = root / "latency_trained" / f"ig_trained_{arm}.jsonl"
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("meta") or r.get("control") or r.get("status") != "ok":
            continue
        if r["ctx"] == ctx and r["option_tokens"] == 64 and r["k"] == k:
            return r["wall_ms"]["p50"]
    return None


def rows(root: Path, gates: Path):
    out = []
    for seed in (42, 43):
        for arm in ARMS:
            for k in (32, 256):
                p = gates / f"s{seed}" / arm / f"gate_k{k}.json"
                if not p.exists():
                    out.append(dict(seed=seed, arm=arm, k=k, missing=True))
                    continue
                g = json.loads(p.read_text())
                for c in g["cells"]:
                    if c["status"] != "ok" or c["arm"] == "native":
                        continue
                    pt, ci = c["report"]["point"], c["report"]["ci95"]
                    out.append(dict(seed=seed, arm=arm, gate_arm=c["arm"], k=k, n=int(pt["n_items"]), acc=pt["accuracy"],
                                    acc_ci=ci["accuracy"], chance=pt["chance"], flip=pt["top1_flip"],
                                    primacy_gap=pt["primacy_gap"], verdict=g["verdicts"].get(f"{c['head']}/{c['arm']}", {}).get("verdict"),
                                    p50_ms=latency(root, arm, k)))
    return out


def hard_rows(hard: Path):
    """Exploratory hard-distractor / long-candidate gate cells, trained-arm and native cell side by side.

    The probe merges the adapter into the shared backbone before any cell runs, so the `native` cell is pointwise
    scoring with the adapter-merged weights, not the frozen model.
    """
    out = []
    for seed in (42, 43):
        for arm in ARMS:
            for name in ("gate_hard_lf1_k32", "gate_hard_lf1_k256", "gate_random_lf3_k32"):
                p = hard / f"s{seed}" / arm / f"{name}.json"
                g = json.loads(p.read_text())
                a = g["_provenance"]["args"]
                cells = {c["arm"]: c for c in g["cells"] if c["status"] == "ok"}
                rec = dict(seed=seed, arm=arm, k=int(a["ks"]), distractors=a["distractors"], long_factor=a["long_factor"],
                           n=int(a["n_items"]), rows=g["data"]["rows_sha256"][:12], smoke=g["data"]["smoke"],
                           adapter_layers_merged=g["adapter_layers_merged"])
                for who, c in (("trained", cells.get(arm)), ("native", cells.get("native"))):
                    pt, ci = c["report"]["point"], c["report"]["ci95"]["accuracy"]
                    rec[who] = dict(acc=pt["accuracy"], ci=ci, flip=pt["top1_flip"], primacy_gap=pt["primacy_gap"])
                rec["verdict"] = g["verdicts"].get(f"retained/{arm}", {}).get("verdict")
                out.append(rec)
    return out


def hard_main(root: Path, hard: Path):
    rs = hard_rows(hard)
    (root / "trained_tradeoff" / "table_hard.json").write_text(json.dumps(rs, indent=1))
    print("| seed | arm | distractors | long x | K | trained acc [CI] | flip | primacy | gate | native-cell acc [CI] | flip |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        t, n = r["trained"], r["native"]
        print(f"| {r['seed']} | {r['arm']} | {r['distractors']} | {r['long_factor']} | {r['k']} | {t['acc']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] | {t['flip']:.2f} | {t['primacy_gap']:+.2f} | {r['verdict']} | {n['acc']:.2f} [{n['ci'][0]:.2f}, {n['ci'][1]:.2f}] | {n['flip']:.2f} |")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "hard":
    hard_main(Path(sys.argv[1]), Path(sys.argv[2]))
elif __name__ == "__main__":
    root = Path(sys.argv[1])
    rs = rows(root, Path(sys.argv[2]) if len(sys.argv) > 2 else root / "trained_tradeoff" / "gates")
    (root / "trained_tradeoff" / "table.json").write_text(json.dumps(rs, indent=1))
    print("| seed | arm | K | n | acc [95% CI] | chance | top1 flip | primacy gap | gate | p50 ms (ctx1024,c64) |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        if r.get("missing"):
            print(f"| {r['seed']} | {r['arm']} | {r['k']} | missing | | | | | | |"); continue
        print(f"| {r['seed']} | {r['arm']} | {r['k']} | {r['n']} | {r['acc']:.2f} [{r['acc_ci'][0]:.2f}, {r['acc_ci'][1]:.2f}] | {r['chance']:.3f} | {r['flip']:.2f} | {r['primacy_gap']:+.2f} | {r['verdict']} | {r['p50_ms']:.0f} |")
