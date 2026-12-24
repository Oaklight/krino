"""Build the frozen bake-off prompt set and the prompt texts sent to the models.

The prompt set is 24 shared sources (3 domains x short/long x easy/hard x 2
repeats) and four tasks over them, 96 prompts in all.  Every model sees exactly the
same prompts.  The set is written to ``prompts.jsonl`` with a manifest hash.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path
from typing import Any

from . import sources

TASKS = ("noul", "choice", "score", "confounders")
SIZES = ("short", "long")
DIFFICULTIES = ("easy", "hard")
N_RECORDS = {"short": 3, "long": 10}
SEED = 20261219

_ROOT = Path(__file__).resolve().parents[2]


def _load_legacy_confounder_module():
    """Import the existing confounder script by path so prompt and parser are shared."""
    path = _ROOT / "data" / "scripts" / "generate_llm_confounders.py"
    spec = importlib.util.spec_from_file_location("generate_llm_confounders", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- sources


def _field_names(domain: str) -> list[str]:
    return {
        "pkg": ["name", "version", "repo", "description", "license", "installed_mib", "download_mib", "dependencies"],
        "zone": ["zone", "countries", "january_offset_h", "july_offset_h", "observes_dst"],
        "unicode": ["codepoint", "char", "name", "category", "numeric_value", "mirrored"],
    }[domain]


def build_sources(seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pools = {
        "pkg": sources.load_pkg_pool(rng),
        "zone": sources.load_zone_pool(rng),
        "unicode": sources.load_unicode_pool(rng),
    }
    cursor = {d: 0 for d in pools}
    out = []
    for domain in sources.DOMAINS:
        for size in SIZES:
            for diff in DIFFICULTIES:
                for rep in range(2):
                    n = N_RECORDS[size]
                    start = cursor[domain]
                    records = pools[domain][start : start + n]
                    cursor[domain] += n
                    state = sources.render_state(domain, records, size, rng)
                    out.append({
                        "source_id": f"{domain}-{size}-{diff}-{rep}",
                        "domain": domain,
                        "size": size,
                        "difficulty": diff,
                        "rep": rep,
                        "instr_len": "short" if rep == 0 else "long",
                        "state": state,
                        "records": records,
                        "fields": _field_names(domain),
                    })
    return out


# ----------------------------------------------------- programmatic noul seeds (confounders)


def _noul_seed(src: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """A noul question whose label is computed from the records, never judged."""
    d, recs, hard = src["domain"], src["records"], src["difficulty"] == "hard"
    want = rng.random() < 0.5
    if d == "pkg":
        if not hard:
            r = rng.choice(recs)
            t = round(r["installed_mib"] * (0.5 if want else 1.5), 1)
            q, label = f"Is the installed size of {r['name']} larger than {t} MiB?", r["installed_mib"] > t
            cog = "lookup"
        else:
            big = max(recs, key=lambda r: r["download_mib"])
            most = max(recs, key=lambda r: r["dependencies"])
            q = "Is the package with the largest download size also the package with the most runtime dependencies?"
            label, cog = big is most, "aggregation"
    elif d == "zone":
        if not hard:
            r = rng.choice(recs)
            q, label, cog = f"Does {r['zone']} observe daylight saving time?", r["observes_dst"], "lookup"
        else:
            thr = rng.choice([0, 3, 5.5])
            q = f"Is the July offset of every listed zone at least UTC+{thr:g}?"
            label, cog = all(r["july_offset_h"] >= thr for r in recs), "aggregation"
    else:
        if not hard:
            r = rng.choice(recs)
            cat = r["category"] if want else rng.choice([c for c in ("Lu", "Ll", "Sm", "Sc", "So", "Po", "Nd", "No") if c != r["category"]])
            q, label, cog = f"Does {r['codepoint']} belong to the general category {cat}?", r["category"] == cat, "lookup"
        else:
            q = "Do at least two of the listed characters have a general category starting with L?"
            label, cog = sum(r["category"].startswith("L") for r in recs) >= 2, "aggregation"
    return {"instructions": q, "label": bool(label), "cognitive_type": cog}


# ------------------------------------------------------------------------ prompt set


def build_prompt_set(seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1)
    prompts = []
    for src in build_sources(seed):
        for task in TASKS:
            item = {
                "prompt_id": f"{task}:{src['source_id']}",
                "task": task,
                **{k: src[k] for k in ("source_id", "domain", "size", "difficulty", "instr_len", "state", "records", "fields")},
            }
            if task == "confounders":
                item["seed_item"] = _noul_seed(src, rng)
            prompts.append(item)
    return prompts


def prompt_set_hash(prompts: list[dict[str, Any]]) -> str:
    blob = "\n".join(json.dumps(p, sort_keys=True, ensure_ascii=False) for p in prompts)
    return hashlib.sha256(blob.encode()).hexdigest()


def write_prompt_set(prompts: list[dict[str, Any]], path: Path) -> str:
    with open(path, "w") as f:
        for p in prompts:
            f.write(json.dumps(p, sort_keys=True, ensure_ascii=False) + "\n")
    return prompt_set_hash(prompts)


def read_prompt_set(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------- prompt texts

_DSL_HELP = (
    "The check is a single Python expression over the variable `records` (a list of dicts; "
    "field names are listed below). Allowed: comparisons, and/or/not, + - * / // %, "
    "comprehensions, lambda inside key=, constant subscripts like r[\"field\"], and the functions "
    "len sum min max sorted abs round any all set str int float lower. "
    "No attribute access, no imports, no other names. Example: "
    "sum(1 for r in records if r[\"size\"] > 10) / len(records)"
)

_DIFFICULTY_TEXT = {
    "easy": "Difficulty: easy. The answer should depend on one record.",
    "hard": "Difficulty: hard. The answer should require comparing or aggregating at least three records.",
}

_LONG_RULES = (
    "Requirements:\n"
    "1. Make the question self-contained: a reader with only the source text can answer it.\n"
    "2. Write the question in natural words; do not mention field names, JSON, or code.\n"
    "3. Do not state or hint at the answer inside the question.\n"
    "4. Avoid hedges such as 'about', 'roughly', 'approximately', 'recent' or 'most'.\n"
    "5. The check must compute the answer from `records`, not copy a constant.\n"
    "6. Vary the phrasing; do not start with 'Which of the following'.\n"
)


def _preamble(p: dict[str, Any]) -> str:
    return (
        f"Source text:\n{p['state']}\n\n"
        f"Records available to the check (JSON):\n{json.dumps(p['records'], ensure_ascii=False)}\n"
        f"Field names: {', '.join(p['fields'])}\n\n"
    )


def option_keys(k: int) -> list[str]:
    """Use a..z through K=26, then numeric string keys for wider controlled items."""
    if not 2 <= k <= 256:
        raise ValueError(f"option_count must be in 2..256, got {k}")
    return [chr(ord("a") + i) for i in range(k)] if k <= 26 else [str(i) for i in range(k)]


def build_generation_prompt(p: dict[str, Any]) -> str:
    task = p["task"]
    if "family" in p:
        from . import families

        return families.build_generation_prompt(p)
    if task == "confounders":
        legacy = _load_legacy_confounder_module()
        seed = p["seed_item"]
        return legacy._build_augment_prompt(p["state"], seed["instructions"], seed["label"], seed["cognitive_type"])
    long = p["instr_len"] == "long"
    diff = _DIFFICULTY_TEXT[p["difficulty"]]
    if task == "noul":
        head = "Write one true/false question about the source text."
        schema = '{"question": "<text>", "label": true or false, "check": "<expression that evaluates to true or false>"}'
    elif task == "choice":
        k = int(p.get("option_count", 4))
        keys = option_keys(k)
        head = f"Write one multiple-choice question about the source text with exactly {k} options."
        schema = (
            '{"question": "<text>", "options": {' + ", ".join(f'"{key}": "<value>"' for key in keys) + '}, '
            '"answer": "<one option key>", "check": "<expression whose value equals the correct option text>"}\n'
            f"Each option must be a bare value (a name, a code or a number, no units) so it can be compared with the "
            f"value of the check. Exactly one option may equal that value; the other {k - 1} must be plausible values "
            "of the same type."
        )
    else:
        head = "Write one question about the source text whose answer is a proportion between 0 and 1."
        schema = (
            '{"question": "<text that says what 0 and 1 mean>", "score": <number from 0 to 1>, '
            '"check": "<expression whose value is that number>"}'
        )
    body = f"{head}\n{diff}\n" + (_LONG_RULES if long else "")
    return (
        _preamble(p) + body + "\n" + _DSL_HELP + "\n\nRespond with ONLY one JSON object, no markdown:\n" + schema
    )


def build_repair_prompt(original: str, previous: str, error: str) -> str:
    return (
        f"{original}\n\nYour previous reply was rejected.\nPrevious reply:\n{previous[:1500]}\n"
        f"Reason: {error}\nReply again with ONLY the corrected JSON object."
    )


def build_solve_prompt(task: str, state: str, item: dict[str, Any]) -> str:
    """Ask an independent model to answer a generated item from the source text only."""
    head = f"Source text:\n{state}\n\nQuestion: {item['question']}\n"
    if item.get("family"):
        head += "Answer the fixed question exactly; do not rewrite it.\n"
    if task == "noul":
        return head + 'Answer with ONLY a JSON object: {"answer": true} or {"answer": false}.'
    if task == "choice":
        opts = "\n".join(f"{k}: {v}" for k, v in item["options"].items())
        return head + f"Options:\n{opts}\nAnswer with ONLY a JSON object: " + '{"answer": "<option key>"}.'
    if task == "score":
        return head + 'Answer with ONLY a JSON object: {"answer": <number from 0 to 1>}.'
    opts = "\n".join(f"{k}: {v}" for k, v in item["options"].items())
    return (
        head + f"Options:\n{opts}\nPick the single option that best answers the question. "
        'Answer with ONLY a JSON object: {"answer": "<option key>"}.'
    )
