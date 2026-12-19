"""Flatten V3 integrated choice rows into the position-bias flat-rows contract.

Reads a production ``train.jsonl`` (and optionally ``dev.jsonl``), keeps ``choice``
rows, writes ``rows.jsonl`` plus a manifest binding the file digest and the input
digests.  The producer's own gate is recorded as ``producer_gate``; it is NOT the
independent leakage PASS, so ``leakage_gate`` is left ``UNVERIFIED`` and any run
on these rows is smoke-only until the eval owner's report exists.
"""

import argparse
import hashlib
import json
from pathlib import Path


def flatten(path: Path, split: str):
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("task_type") != "choice" and r["question"].get("type") != "choice":
            continue
        crit = r["question"]["criteria"]
        keys = list(crit)
        if r["label"] not in crit:
            continue
        out.append({"id": r["id"], "state": r["state"], "instr": r["question"]["instructions"],
                    "texts": [str(crit[k]) for k in keys], "gold": keys.index(r["label"]),
                    "cluster": r.get("cluster_id"), "source": r.get("source", "v3gen"), "origin_split": split})
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--dev")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = flatten(Path(a.train), "train")
    dev = flatten(Path(a.dev), "dev") if a.dev else []
    ids = {r["id"] for r in rows}
    if ids & {r["id"] for r in dev}:
        raise SystemExit("train and dev share ids")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = "\n".join(json.dumps(r) for r in rows + dev).encode()
    (out / "rows.jsonl").write_bytes(raw)
    (out / "manifest.json").write_text(json.dumps({
        "rows_sha256": hashlib.sha256(raw).hexdigest(), "leakage_gate": "UNVERIFIED",
        "producer_gate": "passed (producer-side implementation, not independent)",
        "source": "v3gen", "n_train_origin": len(rows), "n_dev_origin": len(dev),
        "train_sha256": hashlib.sha256(Path(a.train).read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256(Path(a.dev).read_bytes()).hexdigest() if a.dev else None}, indent=1))
    print(len(rows), len(dev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
