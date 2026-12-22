#!/usr/bin/env python3
"""Build reproducible job lists for the RQ2 high-K / repeat-seed study.

All generated jobs target the clean matched V3-generator choice rows whose
manifest declares leakage_gate=UNVERIFIED, so probes must pass --smoke and all
cells are EXPLORATORY. Paths are arguments; no operator paths are embedded.
"""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = ["panel2", "marker_causal", "list_score_chain", "list_score_cand_tree"]
TRAIN_SEEDS = [44, 45]
BASE_SEEDS = [42, 43]
DATA_SHA = "d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f"
CODE_COMMIT = "cb2267a"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_job(name, gpu, arm, seed, adapter, rows, manifest, out_dir, result_stem, ks, code_commit, budget_min=60, long_factor=1, probe_seed=0):
    out = Path(out_dir)
    return {
        "name": name, "module": "model.scripts.position_bias_probe", "gpu": gpu,
        "out_dir": str(out), "result_name": f"{result_stem}.json",
        "adapter": str(adapter), "adapter_sha256": sha256(adapter),
        "args": [
            "--run", "--heads", "retained", "--arms", arm, "--ks", str(ks),
            "--items-file", str(rows), "--manifest", str(manifest), "--smoke",
            "--adapter", str(adapter), "--null-ks", ",", "--distractors", "random",
            "--long-factor", str(long_factor), "--n-items", "100", "--n-random", "10",
            "--seed", str(probe_seed), "--n-boot", "200", "--budget-min", str(budget_min), "--code-commit", code_commit,
            "--per-item-output", str(out / f"{result_stem}.per_item.jsonl"),
            "--output", str(out / f"{result_stem}.json"),
        ],
    }


def train_job(name, gpu, arm, seed, rows, manifest, out_dir, code_commit):
    out = Path(out_dir)
    return {
        "name": name, "module": "model.scripts.position_bias_train", "gpu": gpu,
        "out_dir": str(out), "log_name": "train.log", "result_name": "result.json",
        "args": [
            "--arm", arm, "--rows", str(rows), "--manifest", str(manifest), "--smoke",
            "--model", "Qwen/Qwen3-Reranker-0.6B", "--steps", "200", "--accum", "4",
            "--ks", "8,16,32,64", "--lr", "1e-4", "--lam", "0.5", "--rank", "16",
            "--alpha", "32", "--lora-blocks", "8", "--seed", str(seed),
            "--device", "cuda:0", "--dtype", "bfloat16", "--outdir", str(out),
            "--code-commit", code_commit,
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["highk_existing", "tree_full_highk", "train_repeat", "probe_repeat", "codeshuf", "all"], required=True)
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--code-commit", default=CODE_COMMIT)
    ap.add_argument("--repeat-ks", default="8,32,64,128,256,512")
    ap.add_argument("--high-k", default="512")
    ap.add_argument("--repeat-highk", type=int, default=512)
    ap.add_argument("--repeat-highk-arms", default="panel2,marker_causal,list_score_chain")
    ap.add_argument("--probe-seeds", default="44,45")
    ap.add_argument("--probe-arms", default=",".join(ARMS))
    ap.add_argument("--probe-budget-min", type=float, default=60.0)
    ap.add_argument("--long-factor", type=int, default=1)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]
    assert sha256(args.rows) == DATA_SHA, "rows sha mismatch"
    jobs = []
    repeat_highk_arms = set(x for x in args.repeat_highk_arms.split(",") if x)
    i = 0
    if args.phase in ("highk_existing", "all"):
        for seed in BASE_SEEDS:
            for arm in ARMS:
                adapter = Path(args.adapter_root) / f"ig_run_d309efd_s{seed}" / arm / "adapter.pt"
                out = Path(args.study_dir) / "runs" / f"highk_s{seed}" / f"{arm}_k{args.high_k}"
                jobs.append(probe_job(f"highk_s{seed}_{arm}_k{args.high_k}", gpus[i % len(gpus)], arm, seed,
                                      adapter, args.rows, args.manifest, out, f"gate_k{args.high_k}",
                                      args.high_k, args.code_commit))
                i += 1
    if args.phase in ("tree_full_highk", "all"):
        for gpu, seed in enumerate([42, 43, 44, 45]):
            if seed in BASE_SEEDS:
                adapter = Path(args.adapter_root) / f"ig_run_d309efd_s{seed}" / "list_score_cand_tree" / "adapter.pt"
            else:
                adapter = Path(args.study_dir) / "train" / f"s{seed}" / "list_score_cand_tree" / "adapter.pt"
            out = Path(args.study_dir) / "runs" / f"tree_full_s{seed}" / f"list_score_cand_tree_k{args.high_k}"
            jobs.append(probe_job(f"tree_full_s{seed}_list_score_cand_tree_k{args.high_k}",
                                  gpus[gpu % len(gpus)], "list_score_cand_tree", seed, adapter,
                                  args.rows, args.manifest, out, f"gate_k{args.high_k}",
                                  args.high_k, args.code_commit,
                                  budget_min=args.probe_budget_min))
    if args.phase in ("train_repeat", "all"):
        for seed in TRAIN_SEEDS:
            for arm in ARMS:
                out = Path(args.study_dir) / "train" / f"s{seed}" / arm
                jobs.append(train_job(f"train_s{seed}_{arm}", gpus[i % len(gpus)], arm, seed,
                                      args.rows, args.manifest, out, args.code_commit))
                i += 1
    if args.phase in ("probe_repeat", "all"):
        for seed in [int(x) for x in args.probe_seeds.split(",") if x]:
            for arm in [x for x in args.probe_arms.split(",") if x]:
                adapter = Path(args.study_dir) / "train" / f"s{seed}" / arm / "adapter.pt"
                for k in [int(x) for x in args.repeat_ks.split(",")]:
                    if k == args.repeat_highk and arm not in repeat_highk_arms:
                        continue
                    if args.long_factor != 1:
                        out = Path(args.study_dir) / "runs" / f"length_k{k}_lf{args.long_factor}_s{seed}" / arm
                        name = f"length_k{k}_lf{args.long_factor}_s{seed}_{arm}"
                    elif args.probe_seed != 0:
                        out = Path(args.study_dir) / "runs" / f"order_s{args.probe_seed}_k{k}_s{seed}" / arm
                        name = f"order_s{args.probe_seed}_k{k}_s{seed}_{arm}"
                    else:
                        out = Path(args.study_dir) / "runs" / f"repeat_s{seed}" / f"{arm}_k{k}"
                        name = f"repeat_s{seed}_{arm}_k{k}"
                    jobs.append(probe_job(name, gpus[i % len(gpus)], arm, seed,
                                          adapter, args.rows, args.manifest, out, f"gate_k{k}",
                                          k, args.code_commit, budget_min=args.probe_budget_min,
                                          long_factor=args.long_factor, probe_seed=args.probe_seed))
                    i += 1
    if args.phase in ("codeshuf", "all"):
        for seed in [int(x) for x in args.probe_seeds.split(",") if x]:
            arm = "panel2_codeshuf"
            adapter = Path(args.study_dir) / "train" / f"s{seed}" / "panel2" / "adapter.pt"
            for k in [int(x) for x in args.repeat_ks.split(",")]:
                out = Path(args.study_dir) / "runs" / f"codeshuf_k{k}_s{seed}" / arm
                jobs.append(probe_job(f"codeshuf_k{k}_s{seed}_{arm}", gpus[i % len(gpus)], arm, seed,
                                      adapter, args.rows, args.manifest, out, f"gate_k{k}",
                                      k, args.code_commit, budget_min=args.probe_budget_min,
                                      long_factor=args.long_factor, probe_seed=args.probe_seed))
                i += 1
    Path(args.out).write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"wrote {len(jobs)} jobs to {args.out}")


if __name__ == "__main__":
    main()
