"""Persistent single-instance producer for nonoverlapping public-seed batches."""

from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import os
import subprocess
import sys
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pid_alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except (OSError, IndexError, ValueError):
        return False


class Producer:
    def __init__(self, root: Path, repo: Path, config: dict[str, Any], ledger: Path, rate_file: Path):
        self.root, self.repo = root, repo
        self.cfg = config
        self.ledger, self.rate_file = ledger, rate_file
        self.state_path = root / "producer-state.json"
        self.log_path = root / "producer.log"
        self.stop_path = root / "STOP"
        self.env = dict(os.environ)
        self.env["PYTHONPATH"] = str(repo) + os.pathsep + self.env.get("PYTHONPATH", "")
        self.targets = config.get("targets", {"choice": 9000, "noul": 6000, "score": 5000})
        self.yields = config.get("expected_yield", {"choice": 0.75, "noul": 0.75, "score": 0.75})
        self.models = config.get("models", ["ergo", "nemochonk-nano"])
        self.lock_handle = open(root / "producer.lock", "w")
        fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def log(self, message: str) -> None:
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + message
        print(line, flush=True)
        with self.log_path.open("a") as handle:
            handle.write(line + "\n")

    def load(self) -> dict[str, Any]:
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {"next_seq": 1, "batches": []}

    def save(self, state: dict[str, Any]) -> None:
        atomic_json(self.state_path, state)

    def admission_index(self) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
        index: dict[str, dict[str, int]] = {}
        total: Counter = Counter()
        root = Path(self.cfg["admission_root"])
        for name in glob.glob(str(root / "**/admission-verification.json"), recursive=True):
            try:
                data = json.loads(Path(name).read_text())
            except Exception:
                continue
            counts = {k: int(v) for k, v in (data.get("accepted_by_type") or {}).items()}
            for key, value in counts.items():
                total[key] += value
            keys = [data.get("batch_id"), data.get("manifest"), data.get("accepted_manifest_sha256")]
            for key in keys:
                if key:
                    index[str(key).lower()] = counts
        return index, dict(total)

    def refresh_admissions(self, state: dict[str, Any], index: dict[str, dict[str, int]]) -> bool:
        changed = False
        for batch in state["batches"]:
            keys = {batch["round"].lower(), batch["namespace"].lower(), str(batch["dir"]).lower(),
                    Path(batch["dir"]).name.lower()}
            manifest_path = Path(batch["dir"]) / "admission" / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text())
                    for key in (manifest.get("batch_id"), manifest.get("namespace"),
                                manifest.get("prompt_ids_sha256"), manifest.get("manifest_sha256"),
                                manifest.get("content_sha256"), manifest.get("file_sha256")):
                        if key:
                            keys.add(str(key).lower())
                except (OSError, ValueError):
                    pass
            if not batch.get("admitted") and any(key in index for key in keys):
                batch["admitted"] = True
                batch["admitted_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                changed = True
        return changed

    def inflight(self, state: dict[str, Any]) -> dict[str, float]:
        expected: Counter = Counter()
        for batch in state["batches"]:
            if batch["status"] == "generating" or (batch["status"] == "complete" and not batch.get("admitted")):
                for task, count in batch.get("by_task", {}).items():
                    expected[task] += count * self.yields.get(task, 0.75)
        return dict(expected)

    def exclusion_paths(self, state: dict[str, Any]) -> tuple[list[str], list[str]]:
        seeds = [name for pattern in self.cfg.get("initial_exclude_seeds", []) for name in glob.glob(pattern)]
        prompts = [name for pattern in self.cfg.get("initial_exclude_prompts", []) for name in glob.glob(pattern)]
        for batch in state["batches"]:
            directory = Path(batch["dir"])
            seeds.append(str(directory / "seeds.jsonl"))
            prompts.append(str(directory / "prompts.jsonl"))
        return [name for name in seeds if Path(name).exists()], [name for name in prompts if Path(name).exists()]

    def source_args(self) -> list[str]:
        args: list[str] = []
        sources = self.cfg.get("sources", {})
        flags = (("seeds", "--seeds"), ("wikidata", "--wikidata"), ("wikidata_file", "--wikidata-file"),
                 ("pypi", "--pypi"), ("pypi_file", "--pypi-file"), ("github_openapi", "--github-openapi"),
                 ("github_license", "--github-license"), ("k8s_openapi", "--k8s-openapi"),
                 ("k8s_license", "--k8s-license"), ("openapi_limit", "--openapi-limit"),
                 ("knowledge_sources", "--knowledge-sources"), ("denylist", "--denylist"),
                 ("recipe", "--recipe"), ("protected_dir", "--protected-dir"),
                 ("protected_manifest", "--protected-manifest"),
                 ("protected_row_hashes", "--protected-row-hashes"))
        for key, flag in flags:
            value = sources.get(key)
            if value not in (None, "", 0):
                args += [flag, str(value)]
        for name in sources.get("protected_files", []):
            args += ["--protected-file", str(name)]
        return args

    def launch_generate(self, batch: dict[str, Any], state: dict[str, Any]) -> None:
        command = [sys.executable, "-m", "data.v3.seeds.run", "generate", "--dir", batch["dir"],
                   "--models", ",".join(self.models), "--rate", str(self.cfg.get("rate", 8)),
                   "--max-attempts", str(self.cfg.get("max_attempts", 3)),
                   "--retries", str(self.cfg.get("retries", 2)),
                   "--max-tokens", str(self.cfg.get("max_tokens", 1024)),
                   "--shared-rate-file", str(self.rate_file),
                   "--shared-rate-per-s", str(self.cfg.get("shared_rate_per_s", 18))]
        if self.cfg.get("reasoning_effort"):
            command += ["--reasoning-effort", self.cfg["reasoning_effort"]]
        logfile = open(self.root / f"{batch['round']}-generate.log", "a")
        process = subprocess.Popen(command, cwd=self.repo, env=self.env, stdout=logfile,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        batch.update(status="generating", pid=process.pid, generate_rounds=batch.get("generate_rounds", 0) + 1,
                     last_launched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.save(state)
        self.log(f"launched {batch['round']} generation pid={process.pid} round={batch['generate_rounds']}")

    def complete(self, batch: dict[str, Any], state: dict[str, Any]) -> None:
        from data.v3.seeds.run import _latest_attempts
        directory = Path(batch["dir"])
        prompts = read_jsonl(directory / "prompts.jsonl")
        attempts = read_jsonl(directory / "generations.jsonl")
        latest = _latest_attempts(attempts)
        exact = {pid for pid, row in latest.items() if row.get("exact_gold")}
        failed = [q["prompt_id"] for q in prompts if q["prompt_id"] not in exact]
        report_path = directory / "generation_report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        marker = {"round": batch["round"], "namespace": batch["namespace"], "complete": True,
                  "prompt_total": len(prompts), "exact_gold": len(exact), "failed_prompts": len(failed),
                  "failed_prompt_ids": failed, "by_task": batch.get("by_task", {}), "models": self.models,
                  "prompt_ids_sha256": batch.get("prompt_ids_sha256"),
                  "files": {name: sha256_file(directory / name) for name in
                            ("prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json", "generation_report.json")
                            if (directory / name).exists()},
                  "generation_report": report, "split": "unassigned",
                  "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        atomic_json(directory / "COMPLETE.json", marker)
        from data.v3.seeds.admission import write_admission_manifest
        admission = write_admission_manifest(directory)
        batch["admission_manifest_sha256"] = admission.get("file_sha256")
        if self.cfg.get("seed_index_root"):
            from data.v3.seeds.index import SeedIndex
            used_seeds = read_jsonl(directory / "seeds.jsonl")
            usage = SeedIndex(self.cfg["seed_index_root"]).mark_used(batch["round"], used_seeds)
            batch["seed_usage_sha256"] = usage["usage_sha256"]
        if self.cfg.get("release_reservation_on_complete", True):
            from data.v3.shared_ledger import ReservationLedger
            owner = self.cfg.get("owner", "krino-public-seed-producer")
            try:
                ReservationLedger(self.ledger).release(round=batch["round"], owner=owner)
                batch["reservation_released"] = True
            except Exception as exc:
                # Admission still owns the batch artifacts; a release failure is visible, not silent.
                batch["reservation_release_error"] = f"{type(exc).__name__}: {exc}"
                self.log(f"reservation release failed for {batch['round']}: {exc}")
        batch.update(status="complete", completed_at=marker["created"], exact_gold=len(exact),
                     failed_prompts=len(failed), pid=None)
        self.save(state)
        self.log(f"batch {batch['round']} COMPLETE exact={len(exact)}/{len(prompts)} failed={len(failed)}")

    def build_next(self, state: dict[str, Any], admitted: dict[str, int]) -> bool:
        from data.v3.scaleout_alloc import normalized_allocation, remaining_deficits
        expected = self.inflight(state)
        deficits = remaining_deficits(self.targets, admitted, expected)
        total = sum(deficits.values())
        if total < self.cfg.get("min_batch", 50):
            self.log(f"stop: deficits below minimum: {deficits} admitted={admitted} expected={expected}")
            return False
        enabled = self.cfg.get("enabled_tasks")
        allocation_targets = self.targets
        allocation_deficits = deficits
        if enabled:
            allocation_targets = {task: self.targets[task] for task in enabled}
            allocation_deficits = {task: deficits[task] for task in enabled}
            total = sum(allocation_deficits.values())
        size = min(self.cfg.get("prompts_per_batch", 300), int(total))
        counts = normalized_allocation(allocation_deficits, allocation_targets, size,
                                       slack=self.cfg.get("slack", 0.25))
        if sum(counts.values()) < self.cfg.get("min_batch", 50):
            self.log(f"stop: enabled allocation below minimum: {counts} deficits={deficits}")
            return False
        sequence = state["next_seq"]
        round_id = f"{self.cfg.get('namespace_prefix', 'PS')}{sequence:03d}"
        directory = self.root / round_id
        seed_paths, prompt_paths = self.exclusion_paths(state)
        command = [sys.executable, "-m", "data.v3.seeds.run", "build", "--out", str(directory),
                   "--namespace", round_id, "--round", round_id, "--reserve-ledger", str(self.ledger),
                   "--owner", self.cfg.get("owner", "krino-public-seed-producer"),
                   "--models", ",".join(self.models), "--prompts", str(size),
                   "--task-counts", ",".join(f"{task}={counts.get(task, 0)}" for task in ("choice", "noul", "score")),
                   "--seed", str(self.cfg.get("seed", 20261224) + sequence),
                   "--max-template-share", str(self.cfg.get("max_template_share", 0.3))]
        command += self.source_args()
        for path in seed_paths:
            command += ["--exclude-seeds", path]
        for path in prompt_paths:
            command += ["--exclude-prompts", path]
        self.log(f"building {round_id} counts={counts} deficits={deficits} admitted={admitted} "
                 f"expected={expected} exclusions={len(seed_paths)}/{len(prompt_paths)}")
        max_build_attempts = self.cfg.get("max_build_attempts", 3)
        for build_attempt in range(max_build_attempts):
            if build_attempt:
                command[command.index("--seed") + 1] = str(self.cfg.get("seed", 20261224) + sequence + build_attempt)
            with (self.root / f"{round_id}-build.log").open("a") as output:
                process = subprocess.run(command, cwd=self.repo, env=self.env, stdout=output, stderr=subprocess.STDOUT)
            if process.returncode == 0:
                break
            failure_marker = Path(str(directory) + ".failed.json")
            if not failure_marker.exists() or build_attempt + 1 >= max_build_attempts:
                self.log(f"stop: build {round_id} failed rc={process.returncode}; see {round_id}-build.log")
                return False
            self.log(f"retry {round_id} build attempt={build_attempt + 2} after strict shortfall")
            if directory.exists():
                shutil.rmtree(directory)
            failure_marker.unlink()
        else:
            return False
        report = json.loads((directory / "build_report.json").read_text())
        batch = {"round": round_id, "namespace": round_id, "dir": str(directory), "status": "built",
                 "by_task": report["summary"]["by_task"], "prompt_ids_sha256": report["prompt_ids_sha256"],
                 "exclusions_sha256": report["exclusions_sha256"], "prompts": report["prompts"],
                 "generate_rounds": 0, "admitted": False}
        state["batches"].append(batch)
        state["next_seq"] = sequence + 1
        self.save(state)
        self.launch_generate(batch, state)
        return True

    def run(self) -> int:
        state = self.load()
        self.log(f"producer_start pid={os.getpid()} next_seq={state['next_seq']} batches={len(state['batches'])}")
        while True:
            state = self.load()
            index, admitted = self.admission_index()
            if self.refresh_admissions(state, index):
                self.save(state)
            for batch in state["batches"]:
                if batch["status"] != "generating" or pid_alive(batch.get("pid", 0)):
                    continue
                report_path = Path(batch["dir"]) / "generation_report.json"
                report = json.loads(report_path.read_text()) if report_path.exists() else {}
                pending = report.get("pending_after_run", 0)
                if pending and batch.get("generate_rounds", 0) < self.cfg.get("max_generate_rounds", 4):
                    self.log(f"resume {batch['round']} pending={pending} previous_pid={batch.get('pid')}")
                    self.launch_generate(batch, state)
                else:
                    self.complete(batch, state)
            state = self.load()
            active = [batch for batch in state["batches"] if batch["status"] == "generating"]
            if active:
                time.sleep(self.cfg.get("poll_seconds", 10))
                continue
            if self.cfg.get("require_admission_before_next", True):
                latest_complete = next((batch for batch in reversed(state["batches"])
                                        if batch["status"] == "complete"), None)
                if latest_complete and not latest_complete.get("admitted"):
                    time.sleep(self.cfg.get("poll_seconds", 10))
                    continue
            if self.stop_path.exists():
                self.log("stop: operator STOP file present")
                break
            _, admitted = self.admission_index()
            maximum = self.cfg.get("max_batches", 0)
            if maximum and state["next_seq"] - 1 >= maximum:
                self.log(f"stop: max_batches={maximum} reached")
                break
            if not self.build_next(state, admitted):
                break
            time.sleep(self.cfg.get("poll_seconds", 10))
        self.log(f"producer_exit pid={os.getpid()}")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--rate-file", required=True, type=Path)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo))
    args.root.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    return Producer(args.root, args.repo, config, args.ledger, args.rate_file).run()


if __name__ == "__main__":
    sys.exit(main())
