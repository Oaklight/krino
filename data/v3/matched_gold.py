"""Matched-gold sample for teacher comparison: pinned V2 corpus, read-only.

Reuses the teacher pilot's validity rules and seeded round-robin sampler, then drops
every source whose name hits a V3 benchmark-denylist family and every row in the
protected V2 heldout.  The corpus is only read; nothing here writes to canonical V2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "probing" / "scripts"))
import drex_pilot as dp  # noqa: E402

RECIPE = Path(__file__).with_name("recipe.v3.0.json")


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def benchmark_hit(source: str, families: list[str]) -> str | None:
    tokens = {_alnum(t) for t in re.split(r"[^A-Za-z0-9]+", source) if t}
    joined = _alnum(source)
    for fam in families:
        f = _alnum(fam)
        if f in tokens or joined == f or joined.startswith(f) and joined[len(f):].isdigit():
            return fam
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rows", type=int, default=100)
    a = ap.parse_args(argv)
    corpus = Path(a.corpus)
    digest = dp.sha256_file(corpus)
    if digest != dp.CANONICAL_V2_SHA256:
        raise SystemExit(f"corpus sha256 {digest} is not the pinned canonical V2")
    fams = json.loads(RECIPE.read_text())["benchmark_exclusion"]["denylist_families"]
    held = json.loads(Path(a.heldout).read_text())
    ids = set(held["ids"])
    clusters = {(c["source"], c["group"]) for c in held["clusters"]}
    rows = dp.read_jsonl(corpus)
    dropped: Counter[str] = Counter()
    keep = []
    for r in rows:
        fam = benchmark_hit(r["source"], fams)
        if fam or r["source"] in dp.EXCLUDED_SOURCES:
            dropped[r["source"]] += 1
        else:
            keep.append(r)
    quotas = {"choice": a.rows * 45 // 100, "noul": a.rows * 30 // 100, "score": a.rows * 25 // 100}
    sample = dp.pick_sample(keep, ids, clusters, quotas)
    dp.write_jsonl(Path(a.out), sample)
    man = {"schema": "v3-matched-gold/v1", "corpus_sha256": digest, "heldout_ids_sha256": held["ids_sha256"],
           "recipe_sha256": hashlib.sha256(RECIPE.read_bytes()).hexdigest(), "seed": dp.SEED, "quotas": quotas,
           "n": len(sample), "by_type": dict(Counter(r["question"]["type"] for r in sample)),
           "by_type_source": {f"{t}/{s}": n for (t, s), n in sorted(Counter((r["question"]["type"], r["source"]) for r in sample).items())},
           "dropped_benchmark_sources": dict(sorted(dropped.items())),
           "sample_file_sha256": dp.sha256_file(Path(a.out))}
    Path(a.manifest).write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n", "by_type", "by_type_source")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
