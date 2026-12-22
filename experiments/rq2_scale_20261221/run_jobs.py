#!/usr/bin/env python3
"""Run a list of RQ2 probe/training jobs and record PID/GPU/log/exit code.

Paths are supplied at run time; no operator paths or hostnames are embedded.
"""
import argparse
import datetime
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCK = threading.Lock()
SEMS = {}


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(path, line):
    with LOCK:
        with open(path, "a") as fh:
            fh.write(line + "\n")


def run(job, opts):
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = out / job.get("log_name", "probe.log")
    gpu = int(job["gpu"])
    module = job.get("module", "model.scripts.position_bias_probe")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    cmd = [opts.python, "-u", "-m", module, *job["args"]]
    with SEMS[gpu]:
        start = time.time()
        with open(log, "w") as fh:
            p = subprocess.Popen(cmd, cwd=opts.code_root, env=env, stdout=fh, stderr=subprocess.STDOUT)
            append(opts.ledger, "\t".join([
                utcnow(), f"rq2_scale:{job['name']}", f"gpu{gpu}", f"pid{p.pid}",
                str(Path(opts.code_root) / "model/scripts"), str(log),
                str(out / job.get("result_name", "gate_k512.json")),
            ]))
            append(opts.study_ledger, "\t".join([
                "START", utcnow(), job["name"], f"gpu{gpu}", f"pid{p.pid}",
                str(log), job.get("result_name", "gate_k512.json"), job.get("adapter_sha256", ""),
            ]))
            rc = p.wait()
        elapsed = round(time.time() - start, 1)
        append(opts.study_ledger, "\t".join(["END", utcnow(), job["name"], f"gpu{gpu}", f"pid{p.pid}", f"rc={rc}", f"wall_s={elapsed}"]))
    print(f"{time.strftime('%H:%M:%S')} {job['name']} gpu{gpu} rc={rc} wall={elapsed}s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--study-ledger", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--per-gpu", type=int, default=1)
    opts = ap.parse_args()
    jobs = json.loads(Path(opts.jobs).read_text())
    if opts.only:
        jobs = [j for j in jobs if opts.only in j["name"]]
    gpus = sorted({int(j["gpu"]) for j in jobs})
    for g in gpus:
        SEMS[g] = threading.Semaphore(opts.per_gpu)
    Path(opts.study_ledger).parent.mkdir(parents=True, exist_ok=True)
    print(f"launching {len(jobs)} jobs gpus={gpus} per_gpu={opts.per_gpu}", flush=True)
    with ThreadPoolExecutor(max_workers=opts.max_workers) as ex:
        rcs = list(ex.map(lambda j: run(j, opts), jobs))
    print(f"ALL DONE n={len(rcs)} failures={sum(r != 0 for r in rcs)}", flush=True)


if __name__ == "__main__":
    main()
