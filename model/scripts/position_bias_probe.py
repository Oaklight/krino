"""Position-bias battery for LM-head decision arms (hard STOP/GO gate).

For every (arm, head, K) cell the same items are scored under a battery of
display orders (canonical, reversed, cyclic rotations, balanced gold slots,
seeded random permutations).  Candidates keep stable semantic ids; every score
vector is remapped to canonical ids before it is compared, so any difference
between orders is order sensitivity and not relabelling.

Modes
-----
``--dry-run``   Print cells, runs and a forward-pass estimate.  Needs no torch.
``--selftest``  Run the harness on toy scorers (no torch).  Must show the
                invariant scorer passing and the biased scorers failing.
``--run``       Score with a model.  Needs torch and a GPU.  Wall time is
                bounded by ``--budget-min``; cells that do not finish are
                recorded as ``budget`` and never gated.

Arms: ``native`` (control, one yes/no forward per candidate), ``panel2``
(codes follow display slots), ``panel2_codeshuf`` (codes decoupled from
slots; separates the label prior from the slot prior), ``marker_causal``,
``list_score_chain``, ``list_score_tree`` (slots isolated), ``list_score_cand_tree``
(slots and candidates isolated; order equivariant by construction) and
``pairwise``.

Item sources: ``natural`` (the benchmark item's own K), or K grown with
``random`` or ``hard`` (lexically similar) distractors, optionally with
``long_factor`` > 1.  Content-null items (K unrelated candidates) measure the
pure prior.

Per-item log: ``--per-item-output PATH`` writes one JSONL meta record (schema,
code/adapter/data hashes, args digest) followed by one row per (item, order)
with sample id, display order, gold index, top1 index, top1 slot and scores.
The records contain no wall-clock time, so an identical run writes identical
bytes; rows can be joined across arms on ``(sample_id, order_family,
run_index, display_to_natural)``.

Exploratory rows: ``--exploratory-rows PATH`` loads a flat rows JSONL (``id``,
``state``, ``instr``, ``texts``, ``gold``) with no manifest gate and tags the
result exploratory (for example V2-derived internal probes).  It is never a
held-out claim and never a substitute for ``--items-file`` with a PASS
manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import zlib
from pathlib import Path
from typing import Any, Callable

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb
from model.evaluation import position_bias_data as pbd

DEFAULT_KS = (2, 8, 32, 64, 128, 255, 256, 512)
ARMS = (
    "native",
    "panel2",
    "panel2_codeshuf",
    "marker_causal",
    "list_score_chain",
    "list_score_tree",
    "list_score_cand_tree",
    "pairwise",
)
#: Arms scored in one forward; the rest need K forwards or a second stage.
NATIVE_RUNS = 4  # the control is K forwards per run, so it gets a short battery


def seed_for(item_id: str) -> int:
    return zlib.crc32(item_id.encode())


# --------------------------------------------------------------------------
# Per-item log (deterministic rows for paired comparison)
# --------------------------------------------------------------------------

PER_ITEM_SCHEMA = "krino.position_bias.per_item/1"
#: Source files whose sha256 binds every per-item row to the scoring code.
_CODE_FILES = (
    "model/scripts/position_bias_probe.py",
    "model/evaluation/position_bias.py",
    "model/evaluation/lmhead_readout.py",
)
#: Args that name host-local paths; their content is hashed instead.
_PATH_ARGS = ("output", "per_item_output", "adapter", "items_file", "manifest",
              "exploratory_rows", "pool_file", "dev_path")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def code_hashes() -> dict[str, str]:
    out = {}
    for rel in _CODE_FILES:
        p = repo_root() / rel
        out[rel] = file_sha256(p) if p.exists() else "missing"
    return out


def canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def build_per_item_meta(
    args: Any,
    *,
    model_revision: str | None,
    data: dict[str, Any] | None,
    adapter_sha256: str | None,
) -> dict[str, Any]:
    """Meta record binding every per-item row to code, model, adapter and data.

    No wall-clock time is included: the same inputs and code give the same
    ``config_sha256``.
    """
    digest_args = {
        k: v for k, v in vars(args).items() if k not in _PATH_ARGS
    }
    body: dict[str, Any] = {
        "record": "meta",
        "schema": PER_ITEM_SCHEMA,
        "code_sha256": code_hashes(),
        "args_digest": canonical_sha256(digest_args),
        "model": getattr(args, "model", None),
        "model_revision": model_revision,
        "adapter_sha256": adapter_sha256,
        "data": data,
        "probe_seed": getattr(args, "seed", None),
        "battery": {
            "n_random": getattr(args, "n_random", None),
            "n_balanced": 8,
            "n_rotations": 4,
        },
    }
    body["config_sha256"] = canonical_sha256(body)
    return body


def per_item_records(
    recs: list[pb.ItemRecord],
    *,
    config_sha256: str,
    head: str,
    arm: str,
    k_cell: int | str,
    distractors: str,
    long_factor: int,
) -> list[dict[str, Any]]:
    """One deterministic row per (item, order) scored in a cell.

    ``top1`` and ``gold`` are natural (canonical) indices; ``top1_slot`` and
    ``gold_slot`` are display positions under ``display_to_natural``.
    """
    rows: list[dict[str, Any]] = []
    for rec in recs:
        for run_index, run in enumerate(rec.runs):
            top1 = lh.argmax_first(run.scores)
            rows.append(
                {
                    "record": "item",
                    "config_sha256": config_sha256,
                    "sample_id": rec.item_id,
                    "head": head,
                    "arm": arm,
                    "k": k_cell,
                    "item_k": rec.k,
                    "distractors": distractors,
                    "long_factor": long_factor,
                    "group": dict(rec.group),
                    "run_index": run_index,
                    "order_family": run.family,
                    "display_to_natural": list(run.d2n),
                    "gold": rec.gold,
                    "gold_slot": run.d2n.index(rec.gold),
                    "top1": top1,
                    "top1_slot": run.d2n.index(top1),
                    "correct": top1 == rec.gold,
                    "scores": [round(float(x), 6) for x in run.scores],
                    "code_of_slot": (
                        list(run.code_of_slot) if run.code_of_slot is not None else None
                    ),
                }
            )
    return rows


def write_per_item_lines(fh, records: list[dict[str, Any]]) -> None:
    for r in records:
        fh.write(json.dumps(r, sort_keys=True, default=float) + "\n")


def load_exploratory_rows(path: str | Path) -> dict[str, Any]:
    """Flat rows JSONL with no manifest gate, for exploratory probes only.

    Validates the row schema strictly (keys, distinct candidates, gold range,
    unique ids) and returns the digest of the same bytes that were parsed.
    """
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if not rows:
        raise ValueError("exploratory rows file is empty")
    seen: set[str] = set()
    for r in rows:
        for key in ("id", "state", "instr", "texts", "gold"):
            if key not in r:
                raise ValueError(f"row {r.get('id')!r} lacks {key!r}")
        if r["id"] in seen:
            raise ValueError(f"duplicate row id {r['id']!r}")
        seen.add(r["id"])
        texts = r["texts"]
        if not isinstance(texts, list) or not texts or len(set(texts)) != len(texts):
            raise ValueError(f"row {r['id']!r} needs distinct candidate texts")
        if not 0 <= int(r["gold"]) < len(texts):
            raise ValueError(f"row {r['id']!r} gold out of range")
    return {"rows": rows, "rows_sha256": hashlib.sha256(raw).hexdigest(), "exploratory": True}


def plan(ks: list[int], arms: list[str], n_items: int, n_random: int) -> list[dict[str, Any]]:
    """Cells with their run counts and a coarse forward-pass estimate."""
    cells = []
    for k in ks:
        runs = len(pb.build_battery(k, 0, "plan", n_random=n_random))
        for arm in arms:
            r = min(runs, NATIVE_RUNS) if arm == "native" else runs
            per_run = k if arm == "native" else 1
            cells.append(
                {"k": k, "arm": arm, "runs_per_item": r, "forwards": n_items * r * per_run}
            )
    return cells


# --------------------------------------------------------------------------
# Model scoring (torch imported lazily)
# --------------------------------------------------------------------------


class ModelScorer:
    """Scores one item under one explicit display order, in natural order."""

    def __init__(self, model_id: str, base_head: str | None, device: str, dtype: str, random_ids: bool):
        from model.scripts import lmhead_pilot as lp

        self.lp = lp
        self.reader = lp.Reader(model_id, device, base_head, dtype)
        self.random_ids = random_ids
        import torch

        self.torch = torch

    def set_head(self, head: str) -> None:
        self.reader.head = self.reader.heads[head]

    def _ids(self, k: int, item_id: str) -> list[str]:
        return pb.randomized_ids(k, item_id) if self.random_ids else lh.stable_ids(k)

    def score(self, arm: str, item_id: str, state: str, instr: str, texts: list[str], d2n: list[int]):
        """Return ``(natural_scores, code_of_slot | None)``."""
        lp, reader = self.lp, self.reader
        k = len(texts)
        if arm == "native":
            options = [(self._ids(k, item_id)[n], texts[n]) for n in d2n]  # display order
            margins, _, _ = lp.native_from_options(reader, state, instr, options)
            return lh.remap_scores(margins, d2n), None
        if arm == "panel2":
            natural, _, _ = lp.arm_panel2(reader, item_id, state, instr, texts, d2n, "plain")
            return natural, None
        if arm == "panel2_codeshuf":
            return self._panel2_codeshuf(item_id, state, instr, texts, d2n)
        if arm in ("marker_causal", "list_score_chain", "list_score_tree"):
            natural, _, _ = lp.arm_marker(reader, item_id, state, instr, texts, d2n, arm)
            if self.random_ids:
                raise ValueError("--random-ids is only wired for cand_tree and native")
            return natural, None
        if arm == "list_score_cand_tree":
            return self._cand_tree(item_id, state, instr, texts, d2n), None
        if arm == "pairwise":
            base, _, _ = lp.arm_marker(reader, item_id, state, instr, texts, d2n, "list_score_tree")
            natural, _, _ = lp.arm_pairwise(reader, item_id, state, instr, texts, d2n, base)
            return natural, None
        raise ValueError(f"unknown arm {arm!r}")

    def _panel2_codeshuf(self, item_id, state, instr, texts, d2n):
        lp, reader = self.lp, self.reader
        k = len(texts)
        cap = k
        for want in (min(512, max(2 * k, 84)), k):
            try:
                pool = lp.cached_codes(reader, want, "space")
                cap = want
                break
            except ValueError:
                continue
        pool = lp.cached_codes(reader, cap, "space")
        picks = pb.random_code_assignment(k, cap, f"{item_id}:{d2n[:3]}")
        shown = [pool[i] for i in picks]  # code shown at each display slot
        layout = lh.layout_panel2(state, instr, texts, shown, d2n, "plain")
        ids, _ = lp.tokenize_layout(reader, layout)
        h = lp.forward_causal(reader, ids, [len(ids) - 1])[0]
        code_ids = [reader.enc(f" {c}")[0] for c in shown]
        z = reader.logit(h, code_ids).tolist()
        rank = {s: r for r, s in enumerate(sorted(range(k), key=lambda s: picks[s]))}
        return lh.remap_scores(z, d2n), [rank[s] for s in range(k)]

    def _cand_tree(self, item_id, state, instr, texts, d2n):
        """One forward; candidates and slots isolated (order equivariant)."""
        reader = self.reader
        layout = lh.layout_list_score(state, instr, texts, self._ids(len(texts), item_id), d2n, "cand_tree")
        h = cand_tree_hidden(self.lp, reader, layout)
        slots = layout.slot_indices()
        margins = reader.margin(h, reader.yes_sp, reader.no_sp).tolist()
        natural = [0.0] * len(texts)
        for seg_index, value in zip(slots, margins):
            natural[layout.segments[seg_index].cand] = value
        return natural


def cand_tree_hidden(lp, reader, layout, grad: bool = False):
    """Slot hidden states under the candidate-wise tree mask.

    Eager attention ADDS the mask to the scores, so a bool mask would mask
    nothing there (SDPA accepts bool).  Always pass an additive bias.
    ``grad=True`` runs with autograd for training.
    """
    import torch

    ids, spans = lp.tokenize_layout(reader, layout)
    roles = [s.role for s in layout.segments]
    lens = [e - b for b, e in spans]
    sees, start = pb.attention_spec(roles, lens, "cand_tree")
    total = len(ids)
    dev = reader.device
    mask = torch.zeros(total, total, dtype=torch.bool, device=dev)
    pos = [0] * total
    for i, (b, e) in enumerate(spans):
        n = e - b
        pos[b:e] = range(start[i], start[i] + n)
        mask[b:e, b:e] = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))
        for j in sees[i]:
            if j != i:
                jb, je = spans[j]
                mask[b:e, jb:je] = True
    dtype = reader.model.dtype
    bias = torch.zeros(total, total, dtype=dtype, device=dev)
    bias.masked_fill_(~mask, torch.finfo(dtype).min)
    tensor = torch.tensor([ids], device=dev)
    position = torch.tensor([pos], device=dev)
    kwargs = dict(attention_mask=bias[None, None], position_ids=position)
    if grad:
        h = reader.model.model(input_ids=tensor, **kwargs).last_hidden_state[0]
    else:
        h = reader.hidden(tensor, **kwargs)[0]
    return h[[spans[i][1] - 1 for i in layout.slot_indices()]]


# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------


def make_items(args, lp) -> list[dict[str, Any]]:
    """Choice items as dicts ``{id, state, instr, texts, gold, group}``."""
    from data.pipeline import load_jevbench
    from model.evaluation.jevbench import tier_from_id
    from model.evaluation.panel2 import options_for

    out = []
    for item in load_jevbench():
        if item.question.get("type") != "choice":
            continue
        pr = options_for(item)
        if pr is None:
            continue
        texts, gold = pr
        out.append(
            {
                "id": item.id,
                "state": item.state,
                "instr": item.question["instructions"],
                "texts": list(texts),
                "gold": gold,
                "group": {"tier": tier_from_id(item.id)},
            }
        )
    return out


def grow(items: list[dict[str, Any]], k: int, mode: str, long_factor: int, pool: list[str], n: int):
    """Items grown to exactly ``k`` candidates; stops early if the pool runs out."""
    grown, status = [], "ok"
    step = max(1, len(items) // n)
    for it in items[::step][:n]:
        banned = set(it["texts"])
        local = [t for t in pool if t not in banned]
        try:
            if mode == "hard":
                texts, gold = pb.build_hard_item(it["texts"], it["gold"], local, k, long_factor)
            else:
                texts, gold, _ = lh.build_k_item(
                    it["texts"], it["gold"], local, k, seed_for(it["id"]), long_factor
                )
        except ValueError as exc:
            status = f"pool_exhausted: {exc}"
            break
        grown.append({**it, "texts": texts, "gold": gold, "group": {**it["group"], "k": str(k)}})
    return grown, status


def null_items(pool: list[str], k: int, n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"null:{seed}:{k}")
    clean = sorted(set(pool))
    if len(clean) < k * n // 4:
        raise ValueError("pool too small for content-null items")
    out = []
    for i in range(n):
        texts = rng.sample(clean, k)
        out.append(
            {"id": f"null{k}_{i}", "state": "A situation.", "instr": "Which option is correct?",
             "texts": texts, "gold": 0, "group": {"k": str(k)}}
        )
    return out


# --------------------------------------------------------------------------
# Cell evaluation
# --------------------------------------------------------------------------


def run_cell(
    score: Callable[..., Any],
    arm: str,
    items: list[dict[str, Any]],
    seed: int,
    n_random: int,
    deadline: float,
) -> tuple[list[pb.ItemRecord], str]:
    records, status = [], "ok"
    for it in items:
        if time.time() > deadline:
            status = "budget"
            break
        k = len(it["texts"])
        battery = pb.build_battery(k, it["gold"], f"{seed}:{it['id']}", n_random=n_random)
        if arm == "native":
            battery = battery[:NATIVE_RUNS]
        runs = []
        for family, d2n in battery:
            scores, codes = score(arm, it["id"], it["state"], it["instr"], it["texts"], d2n)
            runs.append(pb.Run(family, d2n, scores, codes))
        records.append(pb.ItemRecord(it["id"], k, it["gold"], runs, it["group"]))
    return records, status


def summarize(records: list[pb.ItemRecord], n_boot: int, native_acc: float | None, gate: bool):
    rep = pb.analyze(records, n_boot=n_boot)
    rep.pop("_stats")
    out: dict[str, Any] = {"report": rep}
    if gate:
        out["gate"] = pb.evaluate_cell(rep, native_acc)
    return out


# --------------------------------------------------------------------------
# Self-test (no torch)
# --------------------------------------------------------------------------


def selftest(n: int = 300, k: int = 8) -> dict[str, Any]:
    def content(item_id, texts, gold):
        r = random.Random(item_id)
        v = [r.gauss(0, 1) for _ in texts]
        v[gold] += 2.2
        return v

    def make(bias):
        def score(arm, item_id, state, instr, texts, d2n):
            nat = content(item_id, texts, 0)
            disp = [nat[i] for i in d2n]
            if bias == "first":
                disp[0] += 3.0
            return lh.remap_scores(disp, d2n), None

        return score

    items = [
        {"id": f"t{i}", "state": "", "instr": "", "texts": [f"c{j}" for j in range(k)],
         "gold": 0, "group": {}}
        for i in range(n)
    ]
    out = {}
    for name in ("invariant", "first"):
        recs, _ = run_cell(make(name), "toy", items, 0, 10, float("inf"))
        out[name] = summarize(recs, 60, None, True)["gate"]["status"]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--base-head", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--heads", default="retained")
    p.add_argument("--arms", default=",".join(a for a in ARMS if a != "pairwise"))
    p.add_argument("--ks", default="natural," + ",".join(map(str, DEFAULT_KS)))
    p.add_argument("--distractors", default="random", choices=["random", "hard"])
    p.add_argument("--long-factor", type=int, default=1)
    p.add_argument("--n-items", type=int, default=100)
    p.add_argument("--n-null", type=int, default=60)
    p.add_argument("--null-ks", default="8,64,256")
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=400)
    p.add_argument("--k-target", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget-min", type=float, default=60.0)
    p.add_argument("--random-ids", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--dev-path", default="data/benchmarks/dev/dev_800.jsonl")
    p.add_argument("--code-commit", default="unresolved")
    p.add_argument("--items-file", help="clean flat rows JSONL; gates on its protected test split")
    p.add_argument("--manifest", help="manifest sidecar for --items-file")
    p.add_argument("--smoke", action="store_true", help="allow a non-PASS manifest; tags the result smoke-only")
    p.add_argument("--exploratory-rows",
                   help="flat rows JSONL with no manifest gate; exploratory only (never held-out)")
    p.add_argument("--pool-file",
                   help="optional flat rows JSONL used only as the distractor pool "
                        "(e.g. training-only rows); hashed into the data metadata")
    p.add_argument("--adapter", help="LoRA adapter directory merged into the backbone before gating")
    p.add_argument("--per-item-output",
                   help="write deterministic per-(item, order) top1/gold/order rows with config hashes")
    p.add_argument("--output")
    args = p.parse_args()

    if args.items_file and args.exploratory_rows:
        p.error("--items-file and --exploratory-rows are mutually exclusive")

    ks_raw = [x for x in args.ks.split(",") if x]
    arms = [a for a in args.arms.split(",") if a]
    bad = set(arms) - set(ARMS)
    if bad:
        p.error(f"unknown arms {sorted(bad)}")

    if args.selftest:
        res = selftest()
        print(json.dumps(res))
        return 0 if res == {"invariant": "PASS", "first": "FAIL"} else 1
    if args.dry_run:
        ks = [int(x) for x in ks_raw if x != "natural"]
        cells = plan(ks, arms, args.n_items, args.n_random)
        for c in cells:
            print(c)
        print("total forwards:", sum(c["forwards"] for c in cells))
        return 0
    if not args.output:
        p.error("--output is required with --run")

    scorer = ModelScorer(args.model, args.base_head, args.device, args.dtype, args.random_ids)
    lp = scorer.lp
    deadline = time.time() + 60 * args.budget_min
    result: dict[str, Any] = {"cells": [], "null": []}
    adapter_sha = None
    if args.adapter:
        from model.scripts.position_bias_train import load_and_merge_adapter

        result["adapter_layers_merged"] = load_and_merge_adapter(scorer.reader.model, args.adapter)
        scorer.reader.model.eval()
        result["adapter"] = Path(args.adapter).name
        ap = Path(args.adapter)
        adapter_file = ap if ap.is_file() else ap / "adapter.pt"
        if adapter_file.is_file():
            adapter_sha = file_sha256(adapter_file)
            result["adapter_sha256"] = adapter_sha
    data_meta: dict[str, Any] | None = None
    if args.items_file:
        loaded = pbd.load_rows(args.items_file, args.manifest, smoke=args.smoke)
        parts = pbd.split_rows(loaded["rows"])
        base_items = [
            {"id": r["id"], "state": r["state"], "instr": r["instr"], "texts": list(r["texts"]),
             "gold": int(r["gold"]), "group": {"tier": "clean"}}
            for r in parts["test"]
        ]
        pool = pbd.option_pool(loaded["rows"])  # default: same-row pool
        data_meta = {"kind": "items_file", "rows_sha256": loaded["rows_sha256"],
                     "manifest_sha256": file_sha256(args.manifest) if args.manifest else None,
                     "smoke": loaded["smoke"], "n_test": len(parts["test"]), "n_pool": len(pool),
                     "exploratory": False}
        if args.pool_file:
            pool_loaded = load_exploratory_rows(args.pool_file)
            pool = pbd.option_pool(pool_loaded["rows"])
            data_meta.update({"pool_rows_sha256": pool_loaded["rows_sha256"],
                              "n_pool": len(pool), "pool_source": "external_train_rows"})
        result["data"] = data_meta
    elif args.exploratory_rows:
        loaded = load_exploratory_rows(args.exploratory_rows)
        base_items = [
            {"id": r["id"], "state": r["state"], "instr": r["instr"], "texts": list(r["texts"]),
             "gold": int(r["gold"]),
             "group": {"tier": str(r.get("q_type", "exploratory")),
                       **({k: str(v) for k, v in r["group"].items()}
                          if isinstance(r.get("group"), dict) else {})}}
            for r in loaded["rows"]
        ]
        pool = sorted({t for r in loaded["rows"] for t in r["texts"] if str(t).strip()})
        data_meta = {"kind": "exploratory_rows", "rows_sha256": loaded["rows_sha256"],
                     "manifest_sha256": None, "smoke": True, "n_items": len(base_items),
                     "n_pool": len(pool), "exploratory": True}
        if args.pool_file:
            pool_loaded = load_exploratory_rows(args.pool_file)
            pool = pbd.option_pool(pool_loaded["rows"])
            data_meta.update({"pool_rows_sha256": pool_loaded["rows_sha256"],
                              "n_pool": len(pool), "pool_source": "external_train_rows"})
        result["data"] = data_meta
        result["exploratory"] = True
    else:
        base_items = make_items(args, lp)
        pool = lp.distractor_pool(set()) + lp.dev_pool(args.dev_path)
    snap = Path(lp.snapshot_download(args.model, local_files_only=True))
    per_item_fh = None
    per_item_meta: dict[str, Any] | None = None
    if args.per_item_output:
        Path(args.per_item_output).parent.mkdir(parents=True, exist_ok=True)
        per_item_fh = open(args.per_item_output, "w", encoding="utf-8")
        per_item_meta = build_per_item_meta(
            args, model_revision=snap.name, data=data_meta, adapter_sha256=adapter_sha
        )
        write_per_item_lines(per_item_fh, [per_item_meta])
        per_item_fh.flush()
        result["per_item"] = {"schema": PER_ITEM_SCHEMA,
                              "config_sha256": per_item_meta["config_sha256"]}
    for head in args.heads.split(","):
        scorer.set_head(head)
        native_acc: dict[str, float] = {}
        for k_raw in ks_raw:
            if k_raw == "natural":
                items, kk, status = base_items[:: max(1, len(base_items) // args.n_items)][: args.n_items], 0, "ok"
            else:
                kk = int(k_raw)
                items, status = grow(base_items, kk, args.distractors, args.long_factor, pool, args.n_items)
            for arm in ["native"] + [a for a in arms if a != "native"] if "native" in arms else arms:
                cell = {"head": head, "arm": arm, "k": k_raw, "distractors": args.distractors,
                        "long_factor": args.long_factor, "item_status": status}
                if not items:
                    cell["status"] = status
                    result["cells"].append(cell)
                    continue
                cuda = scorer.torch.cuda.is_available()
                if cuda:
                    scorer.torch.cuda.reset_peak_memory_stats()
                t_cell = time.time()
                try:
                    recs, st = run_cell(scorer.score, arm, items, args.seed, args.n_random, deadline)
                except (lh.PromptTooLong, ValueError) as exc:
                    cell["status"] = f"refused: {exc}"[:200]
                    result["cells"].append(cell)
                    continue
                except scorer.torch.cuda.OutOfMemoryError as exc:
                    scorer.torch.cuda.empty_cache()
                    cell["status"] = f"oom: {str(exc)[:100]}"
                    result["cells"].append(cell)
                    continue
                cell["status"] = st
                cell["wall_s"] = round(time.time() - t_cell, 3)
                if cuda:
                    cell["peak_vram_gib"] = round(
                        scorer.torch.cuda.max_memory_allocated() / 2**30, 3
                    )
                if per_item_fh is not None and recs:
                    lines = per_item_records(
                        recs, config_sha256=per_item_meta["config_sha256"], head=head, arm=arm,
                        k_cell=k_raw, distractors=args.distractors, long_factor=args.long_factor,
                    )
                    write_per_item_lines(per_item_fh, lines)
                    per_item_fh.flush()
                    cell["per_item_rows"] = len(lines)
                if len(recs) >= 2:
                    gated = arm != "native" and st == "ok"
                    summ = summarize(recs, args.n_boot, native_acc.get(k_raw), gated)
                    cell.update(summ)
                    if arm == "native":
                        native_acc[k_raw] = summ["report"]["point"]["accuracy"]
                    cell["by_tier"] = {
                        t: s["point"] for t, s in pb.subgroups(recs, "tier", 100).items()
                    }
                result["cells"].append(cell)
                Path(args.output).with_suffix(".partial.json").write_text(
                    json.dumps(result, indent=1, default=float)
                )
                pt = cell.get("report", {}).get("point", {})
                print(head, arm, k_raw, cell["status"], {m: round(pt[m], 3) for m in ("accuracy", "top1_flip", "slot_tv") if m in pt}, flush=True)
        for k in [int(x) for x in args.null_ks.split(",") if x]:
            nitems = null_items(pool, k, args.n_null, args.seed)
            for arm in ("panel2", "panel2_codeshuf", "list_score_tree", "list_score_cand_tree"):
                if arm not in arms:
                    continue
                try:
                    recs, st = run_cell(scorer.score, arm, nitems, args.seed, args.n_random, deadline)
                except (lh.PromptTooLong, ValueError):
                    continue
                if len(recs) >= 2:
                    result["null"].append(
                        {"head": head, "arm": arm, "k": k, "status": st,
                         "prior": pb.prior_decomposition(recs)}
                    )
    # Verdict per (head, arm) from gated cells; natural K counts as K = max natural K seen.
    verdicts = {}
    for head in args.heads.split(","):
        for arm in arms:
            if arm == "native":
                continue
            cells = {}
            for c in result["cells"]:
                if c["head"] == head and c["arm"] == arm and "gate" in c:
                    kk = 6 if c["k"] == "natural" else int(c["k"])
                    cells[kk] = c["gate"]
            if cells:
                verdicts[f"{head}/{arm}"] = pb.verdict(cells, args.k_target)
    result["verdicts"] = verdicts
    if per_item_fh is not None:
        per_item_fh.close()
    result["_provenance"] = {
        "model_id": args.model, "revision": snap.name, "code_commit": args.code_commit,
        "args": vars(args), "wall_min": round((time.time() - (deadline - 60 * args.budget_min)) / 60, 2),
        "gates": [g.__dict__ for g in pb.GATES],
    }
    Path(args.output).write_text(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
