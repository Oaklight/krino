"""Benchmark-family denylist: a hard, fail-closed gate.

Owner policy: new V3 training data is never sourced from common public
benchmarks or their families, including their train splits and derivatives.
A public train split does not make a benchmark usable. This gate is separate
from licence and from exact dedup, and it runs first.

Matching is on normalised tokens of the source name, the declared family, any
lineage entries, and the dataset id, so ``ai2_arc`` and ``ARC-Challenge`` both
hit ``arc``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

BENCHMARK_FAMILIES: dict[str, tuple[str, ...]] = {
    "arc": ("arc", "ai2arc", "arcchallenge", "arceasy"),
    "mmlu": ("mmlu", "mmlupro"),
    "boolq": ("boolq",),
    "race": ("race", "racem", "raceh"),
    "fever": ("fever",),
    "hellaswag": ("hellaswag", "swag"),
    "piqa": ("piqa",),
    "commonsenseqa": ("commonsenseqa", "csqa"),
    "glue": ("glue", "sst2", "sst5", "stsb", "mnli", "qnli", "qqp", "rte", "cola", "mrpc", "wnli"),
    "sst": ("sst",),
    "squad": ("squad", "squadv2"),
    "beir": ("beir", "msmarco", "nfcorpus", "scifact", "fiqa", "treccovid"),
    "bfcl": ("bfcl", "berkeleyfunctioncalling"),
    "winogrande": ("winogrande", "winograd"),
    "openbookqa": ("openbookqa", "obqa"),
    "socialiqa": ("socialiqa",),
    "anli": ("anli", "snli"),
    "multirc": ("multirc",),
    "tabfact": ("tabfact",),
    "logiqa": ("logiqa",),
    "mednli": ("mednli",),
    "hotpotqa": ("hotpotqa", "2wiki", "twowiki", "longbench"),
    "agnews": ("agnews",),
    "yelp": ("yelp",),
    "banking77": ("banking77",),
    "clinc": ("clinc", "clincoos"),
    "contractnli": ("contractnli",),
    "typed_decisions": ("typeddecisions",),
    "codesearchnet": ("codesearchnet", "codesearch"),
    "musique": ("musique",),
    "drop": ("drop",),
    "quality": ("quality",),
    "twowiki": ("2wiki", "2wikimultihopqa", "twowikimultihopqa"),
    "jevbench": ("jevbench",),
    "openjev": ("openjev",),
    "canonical_v2": ("canonicalv2", "canonicalv1", "canonicalcorpus"),
}

_TOKEN_TO_FAMILY: dict[str, str] = {tok: fam for fam, toks in BENCHMARK_FAMILIES.items() for tok in toks}


def _norm_tokens(name: str) -> set[str]:
    low = name.lower()
    parts = re.split(r"[^a-z0-9]+", low)
    toks = {p for p in parts if p}
    toks.add(re.sub(r"[^a-z0-9]+", "", low))
    toks.update(parts[i] + parts[i + 1] for i in range(len(parts) - 1))
    return toks


def match_families(*names: str | None) -> set[str]:
    """Benchmark families hit by any of the names."""
    hit: set[str] = set()
    for n in names:
        if not n:
            continue
        for tok in _norm_tokens(n):
            if tok in _TOKEN_TO_FAMILY:
                hit.add(_TOKEN_TO_FAMILY[tok])
    return hit


def check_sources(
    sources: Iterable[tuple[str, dict[str, Any] | None]],
) -> dict[str, Any]:
    """Fail-closed gate over ``(source_name, inventory_entry_or_None)`` pairs.

    A source fails when it is not in the inventory, when its policy is not
    ``train_ok``, when it declares a benchmark family, or when its name or
    lineage matches the denylist.
    """
    failures = []
    for name, entry in sources:
        if entry is None:
            failures.append({"source": name, "reason": "unknown_source_not_in_inventory"})
            continue
        fams = match_families(name, entry.get("family"), entry.get("dataset_id"), *entry.get("lineage", []))
        screen = (entry.get("benchmark_screen") or {})
        if screen.get("verdict") != "not_benchmark" or not screen.get("evidence"):
            failures.append({"source": name, "reason": "benchmark_screen_" + str(screen.get("verdict", "missing")), "families": sorted(fams)})
            continue
        if entry.get("benchmark_family"):
            fams.add(entry["benchmark_family"])
        if entry.get("source_kind") in ("benchmark", "benchmark_derivative"):
            fams.add(entry.get("benchmark_family") or "unspecified")
        for anc in entry.get("derived_from", []):
            fams |= match_families(anc)
        if entry.get("split_policy") != "train_ok":
            failures.append({"source": name, "reason": f"split_policy={entry.get('split_policy')}", "families": sorted(fams)})
        elif fams:
            failures.append({"source": name, "reason": "benchmark_family", "families": sorted(fams)})
    return {"gate": "benchmark_family", "passed": not failures, "failures": failures}


# The registry recipe's denylist, verbatim (recipe v3.3). benchmark_families.json must equal it.
REGISTRY_DENYLIST = [
    "ARC", "MMLU", "BoolQ", "RACE", "FEVER", "HellaSwag", "PIQA", "CommonsenseQA", "GLUE", "STS-B", "SQuAD", "BEIR", "BFCL",
    "ANLI", "MNLI", "SST", "Winogrande", "MultiRC", "LogiQA", "SWAG", "TabFact", "AGNews", "Banking77", "Yelp", "HotpotQA",
    "LongBench", "JevBench", "CLINC", "SST2", "SST5", "MedNLI", "ContractNLI", "CodeSearchNet", "2WikiMultihopQA", "2Wiki",
    "TypedDecisions", "MuSiQue", "DROP", "QuALITY",
]


def families_list() -> list[str]:
    """Flat family-name list written to benchmark_families.json (the registry's list)."""
    return list(REGISTRY_DENYLIST)
