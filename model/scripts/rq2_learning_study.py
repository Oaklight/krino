"""Marker vs Panel-2 learning-strategy study (V2-derived exploratory).

Three strategies for each readout (marker_causal, panel2), same rows, seeds,
K (natural), position orders, steps and tokens per arm:

``frozen_head``  backbone frozen; a new linear head is trained
                 (marker: score = w . h_slot + b; panel2: score_s = E_s . h_final + b_s).
``joint``        that head and backbone LoRA (last 8 blocks, q/k/v/o, r16, a32)
                 are trained together.
``lora``         backbone LoRA only, with the original LM-head readout frozen
                 (marker: yes/no margin; panel2: code-token logits).

Training loss per item is symmetric CE over ``n_perm`` display orders (the
first with gold at a balanced slot, the rest seeded random) plus ``lam`` x the
generalised JS of the order distributions.  Evaluation scores canonical and
reversed order, writes per-item score vectors and reports per-task metrics:
choice accuracy, noul accuracy, score RPS and expected-level MAE (not score
accuracy), NLL, ECE, top-1 flip, primacy gap and slot TV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from model.evaluation import lmhead_readout as lh
from model.evaluation import output_semantics as osem
from model.evaluation import position_bias as pb
from model.scripts import lmhead_pilot as lp
from model.scripts import rq2_contract_eval as contract_eval
from model.scripts.train_panel2_lora import build_rows
from model.src import lora

READOUTS = ("marker_causal", "panel2")
STRATEGIES = ("frozen_head", "joint", "lora")
#: Panel-2 learned-head code capacity.  The pilot used 84 (the shipped code
#: alphabet); the full cross-K invariance battery needs K up to 256.
MAX_CODES = 256
SCOPE = "V2-derived exploratory; not an independent benchmark"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Heads(torch.nn.Module):
    """Learned linear heads for the two readouts (float32)."""

    def __init__(self, readout: str, hidden: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        if readout == "marker_causal":
            self.weight = torch.nn.Parameter(torch.randn(hidden, generator=g) * 0.02)
            self.bias = torch.nn.Parameter(torch.zeros(()))
        else:
            self.codes = torch.nn.Parameter(
                torch.randn(MAX_CODES, hidden, generator=g) * 0.02
            )
            self.bias = torch.nn.Parameter(torch.zeros(MAX_CODES))

    def marker(self, h: torch.Tensor) -> torch.Tensor:
        return (h.float() @ self.weight.float()) + self.bias.float()

    def check_capacity(self, k: int) -> None:
        cap = int(self.codes.shape[0])
        if k > cap:
            raise ValueError(f"panel2 head capacity {cap} is smaller than k={k}")

    def panel2(self, h: torch.Tensor, k: int) -> torch.Tensor:
        self.check_capacity(k)
        return (self.codes[:k].float() @ h.float()) + self.bias[:k].float()


def load_head_state(head: Heads, head_state: dict[str, torch.Tensor]) -> None:
    """Load a head state, widening legacy 84-code Panel-2 heads to ``MAX_CODES``.

    Rows present in the checkpoint (0..83 for a pilot checkpoint) are copied
    exactly, so legacy predictions for K <= 84 are unchanged.  Rows above the
    checkpoint's capacity keep the seeded initialization and are untrained.
    A checkpoint wider than the current head is refused.
    """
    current = head.state_dict()
    unknown = set(head_state) - set(current)
    missing = set(current) - set(head_state)
    if unknown or missing:
        raise ValueError(
            f"head state keys mismatch: unknown={sorted(unknown)} missing={sorted(missing)}"
        )
    out: dict[str, torch.Tensor] = {}
    for name, value in head_state.items():
        target = current[name]
        value = value.to(device=target.device, dtype=target.dtype)
        if value.shape == target.shape:
            out[name] = value
        elif (
            value.ndim == target.ndim
            and value.shape[0] <= target.shape[0]
            and value.shape[1:] == target.shape[1:]
        ):
            widened = target.clone()
            widened[: value.shape[0]] = value
            out[name] = widened
        else:
            raise ValueError(
                f"head state {name} shape {tuple(value.shape)} is not compatible "
                f"with capacity {tuple(target.shape)}"
            )
    head.load_state_dict(out, strict=True)


class StudyModel:
    def __init__(self, readout: str, strategy: str, seed: int, device: str, dtype: str):
        self.readout, self.strategy = readout, strategy
        self.reader = lp.Reader("Qwen/Qwen3-Reranker-0.6B", device, None, dtype)
        self.model = self.reader.model
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lora_cfg = None
        if strategy in ("joint", "lora"):
            n_adapted = lora.inject_lora(
                self.model,
                targets=("q_proj", "k_proj", "v_proj", "o_proj"),
                rank=16,
                alpha=32,
                last_n_layers=8,
            )
            self.lora_cfg = {
                "rank": 16,
                "alpha": 32,
                "last_n_layers": 8,
                "n_adapted": n_adapted,
            }
        hidden = int(self.model.config.hidden_size)
        self.head = (
            Heads(readout, hidden, seed).to(device) if strategy != "lora" else None
        )
        self.lora_params = (
            lora.lora_parameters(self.model) if strategy in ("joint", "lora") else []
        )
        self.head_params = list(self.head.parameters()) if self.head is not None else []
        self.trainable = self.lora_params + self.head_params

    def set_mode(self, train: bool) -> None:
        self.model.train(train)
        if self.head is not None:
            self.head.train(train)

    def _forward(self, layout) -> tuple[torch.Tensor, list[tuple[int, int]], int]:
        reader = self.reader
        ids, spans = lp.tokenize_layout(reader, layout)
        n = len(ids)
        width = ((n + 255) // 256) * 256
        dev = reader.device
        tensor = torch.zeros((1, width), dtype=torch.long, device=dev)
        tensor[0, :n] = torch.tensor(ids, device=dev)
        am = torch.zeros((1, width), dtype=torch.long, device=dev)
        am[0, :n] = 1
        out = reader.model.model(input_ids=tensor, attention_mask=am)
        return out.last_hidden_state[0], spans, n

    def scores(self, item: dict, order: list[int], grad: bool) -> torch.Tensor:
        """Natural-order score vector for one display order."""
        reader = self.reader
        st, ins, tx = item["state"], item["instr"], item["texts"]
        k = len(tx)
        if self.readout == "panel2" and self.head is not None:
            self.head.check_capacity(k)
        ids_ = lh.stable_ids(k)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if self.readout == "marker_causal":
                layout = lh.layout_marker_causal(st, ins, tx, ids_, order)
                hs, spans, _ = self._forward(layout)
                slots = layout.slot_indices()
                last = [spans[i][1] - 1 for i in slots]
                if self.strategy == "lora":
                    z = reader.margin(hs[last], reader.yes_sp, reader.no_sp)
                else:
                    z = self.head.marker(hs[last])
            else:
                codes = lp.cached_codes(reader, k, "space")
                layout = lh.layout_panel2(st, ins, tx, codes, order, "plain")
                hs, _, n = self._forward(layout)
                h = hs[n - 1]
                if self.strategy == "lora":
                    code_ids = [reader.enc(f" {c}")[0] for c in codes]
                    z = reader.logit(h, code_ids)
                else:
                    z = self.head.panel2(h, k)
                out = [None] * k
                for s, cand in enumerate(order):
                    out[cand] = z[s]
                return torch.stack(out).float()
            out = [None] * k
            for s, seg_index in enumerate(slots):
                out[layout.segments[seg_index].cand] = z[s]
            return torch.stack(out).float()

    def state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        full = self.reader.model.state_dict()
        for key in full:
            if "lora_" in key:
                out[key] = full[key].detach().cpu()
        if self.head is not None:
            for name, value in self.head.state_dict().items():
                out[f"head.{name}"] = value.detach().cpu()
        return out

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        full = self.reader.model.state_dict()
        lora_state = {k: v for k, v in state.items() if k in full}
        if lora_state:
            self.reader.model.load_state_dict(lora_state, strict=False)
        if self.head is not None:
            head_state = {
                k[len("head.") :]: v.to(self.reader.device)
                for k, v in state.items()
                if k.startswith("head.")
            }
            load_head_state(self.head, head_state)


def parse_plan_report(
    path: Path, sha_prefix: str, noul_gold: str = "role"
) -> tuple[list[dict], dict]:
    """Parse a plan and return (items, counts report).

    The report records the masked ``answerable:false`` row count that
    ``build_rows`` excludes, the split field, per-split/per-type counts and
    duplicate-option-text ids, so evaluation payloads can report them explicitly.
    """
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not actual.startswith(sha_prefix):
        raise SystemExit(f"plan sha {actual} does not start with {sha_prefix}")
    rows, split_field, masked = build_rows(raw, noul_gold=noul_gold)
    masked_by_split: dict[str, int] = {}
    first_records: dict[str, tuple[int, dict]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec.get("row_id")
        if rid is None:
            continue
        rid = str(rid)
        idx = int(rec.get("option_index", 0))
        prev = first_records.get(rid)
        if prev is None or idx < prev[0]:
            first_records[rid] = (idx, rec)
    for _rid, (_idx, rec) in first_records.items():
        if rec.get("answerable") is False:
            split_name = str(rec.get("internal_split", rec.get("split", "train")))
            masked_by_split[split_name] = masked_by_split.get(split_name, 0) + 1
    items = [
        {
            "id": r.row_id,
            "state": r.state,
            "instr": r.instructions,
            "texts": list(r.texts),
            "gold": int(r.gold),
            "q_type": r.q_type,
            "source": r.source,
            "split": r.split,
        }
        for r in rows
    ]
    per_split: dict[str, dict[str, int]] = {}
    for it in items:
        bucket = per_split.setdefault(it["split"], {})
        bucket[it["q_type"]] = bucket.get(it["q_type"], 0) + 1
    duplicate_ids = sorted(
        it["id"]
        for it in items
        if contract_eval.has_duplicate_option_texts(it["texts"])
    )
    report = {
        "plan_sha256": actual,
        "split_field": split_field,
        "n_rows": len(items),
        "masked_answerable_false": int(masked),
        "masked_answerable_false_by_split": dict(sorted(masked_by_split.items())),
        "masked_scope": "plan",
        "per_split_q_type": per_split,
        "duplicate_option_text_ids": duplicate_ids,
    }
    return items, report


def parse_plan(path: Path, sha_prefix: str, noul_gold: str = "role") -> list[dict]:
    """Plan rows only (kept for callers that do not need the counts report)."""
    return parse_plan_report(path, sha_prefix, noul_gold=noul_gold)[0]


def item_loss(
    zs: list[torch.Tensor], gold: int, lam: float
) -> tuple[torch.Tensor, float, float]:
    logp = [torch.log_softmax(z, -1) for z in zs]
    ce = -torch.stack([lp_[gold] for lp_ in logp]).mean()
    if len(zs) > 1 and lam > 0:
        probs = torch.stack([lp_.exp() for lp_ in logp])
        mean = probs.mean(0)
        js = (
            (probs * (probs.clamp_min(1e-12).log() - mean.clamp_min(1e-12).log()))
            .sum(-1)
            .mean()
        )
    else:
        js = zs[0].new_zeros(())
    return ce + lam * js, float(ce), float(js)


def train(args, items: list[dict], train_rows: list[dict]) -> dict:
    torch.manual_seed(args.seed)
    studym = StudyModel(args.readout, args.strategy, args.seed, args.device, args.dtype)
    groups = []
    if studym.lora_params:
        groups.append({"params": studym.lora_params, "lr": args.lr_lora})
    if studym.head_params:
        groups.append({"params": studym.head_params, "lr": args.lr_head})
    if not groups:
        raise SystemExit("no trainable parameters for this strategy")
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "study": "rq2_learning_strategies",
        "readout": args.readout,
        "strategy": args.strategy,
        "seed": args.seed,
        "steps": args.steps,
        "batch_rows": args.batch_rows,
        "n_perm": args.n_perm,
        "lam": args.lam,
        "lr_head": args.lr_head,
        "lr_lora": args.lr_lora,
        "wd": args.wd,
        "train_plan_sha256": args.plan_sha256_full,
        "n_train_items": len(train_rows),
        "n_trainable": sum(p.numel() for p in studym.trainable),
        "lora_cfg": studym.lora_cfg,
        "scope": SCOPE,
        "code_commit": args.code_commit,
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
    }
    print(json.dumps({k: v for k, v in meta.items() if k != "args"}), flush=True)
    studym.set_mode(True)
    torch.cuda.reset_peak_memory_stats()
    log = (out / "train_log.jsonl").open("w")
    t0 = time.time()
    rec = None
    n = len(train_rows)
    for step in range(args.steps):
        chunk = [
            train_rows[(step * args.batch_rows + j) % n] for j in range(args.batch_rows)
        ]
        loss_sum = ce_sum = js_sum = acc = 0.0
        for j, it in enumerate(chunk):
            k = len(it["texts"])
            idx = step * args.batch_rows + j
            slot = idx % k
            orders = pb.training_orders(
                k, it["gold"], slot, args.n_perm, f"{args.seed}:{idx}:{it['id']}"
            )
            zs = [studym.scores(it, order, grad=True) for order in orders]
            loss, ce, js = item_loss(zs, it["gold"], args.lam)
            (loss / len(chunk)).backward()
            loss_sum += float(loss)
            ce_sum += ce
            js_sum += js
            acc += float(zs[0].argmax().item() == it["gold"])
        gn = float(torch.nn.utils.clip_grad_norm_(studym.trainable, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {
            "step": step,
            "loss": loss_sum / len(chunk),
            "ce": ce_sum / len(chunk),
            "js": js_sum / len(chunk),
            "acc_order0": acc / len(chunk),
            "grad_norm": gn,
            "elapsed_s": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == args.steps - 1:
            print(json.dumps(rec), flush=True)
    log.close()
    state = studym.state_dict()
    torch.save(
        {
            "cfg": {
                k: meta[k]
                for k in ("readout", "strategy", "seed", "lora_cfg", "code_commit")
            },
            "state": state,
        },
        out / "checkpoint.pt",
    )
    meta_ckpt = {
        "checkpoint_sha256": sha256_file(out / "checkpoint.pt"),
        "state_keys": sorted(state),
    }
    if args.strategy == "lora":
        lora_state = {k: v for k, v in state.items() if "lora_" in k}
        torch.save(
            {"cfg": {"rank": 16, "alpha": 32, "last_n_layers": 8}, "state": lora_state},
            out / "adapter.pt",
        )
        meta_ckpt["adapter_sha256"] = sha256_file(out / "adapter.pt")
    meta.update(meta_ckpt)
    meta.update(
        {
            "wall_s": round(time.time() - t0, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "final": rec,
        }
    )
    (out / "train_result.json").write_text(json.dumps(meta, indent=1, default=float))
    return {"model": studym, "meta": meta}


def evaluate_items(
    studym: StudyModel,
    items: list[dict],
    out_dir: Path,
    *,
    plan_counts: dict | None = None,
    extra_excluded_ids: list[str] | tuple[str, ...] = (),
    cross_k_subsets: list[int] | tuple[int, ...] = (),
    cross_k_seed: int = 0,
) -> dict:
    if plan_counts is not None and "masked_answerable_false_by_split" in plan_counts:
        splits = {str(it.get("split")) for it in items if it.get("split") is not None}
        by_split = plan_counts.get("masked_answerable_false_by_split") or {}
        if len(splits) == 1:
            split_name = next(iter(splits))
            plan_counts = dict(plan_counts)
            plan_counts["masked_answerable_false_plan_total"] = int(
                plan_counts.get("masked_answerable_false", 0)
            )
            plan_counts["masked_answerable_false"] = int(by_split.get(split_name, 0))
            plan_counts["masked_scope"] = f"eval_split:{split_name}"
        elif len(splits) > 1:
            plan_counts = dict(plan_counts)
            plan_counts["masked_answerable_false_plan_total"] = int(
                plan_counts.get("masked_answerable_false", 0)
            )
            plan_counts["masked_answerable_false"] = int(
                sum(int(by_split.get(str(s), 0)) for s in splits)
            )
            plan_counts["masked_scope"] = "eval_items_splits:" + ",".join(sorted(map(str, splits)))
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    fh = pred_path.open("w")
    studym.set_mode(False)
    torch.cuda.reset_peak_memory_stats()
    recs = []
    t0 = time.time()
    for it in items:
        k = len(it["texts"])
        canon = list(range(k))
        rev = list(reversed(range(k)))
        with torch.no_grad():
            torch.cuda.synchronize()
            ta = time.time()
            sc = studym.scores(it, canon, grad=False)
            torch.cuda.synchronize()
            dt = time.time() - ta
            sr = studym.scores(it, rev, grad=False)
        sc = sc.detach().float().cpu().tolist()
        sr = sr.detach().float().cpu().tolist()
        rec = {
            "id": it["id"],
            "q_type": it["q_type"],
            "source": it["source"],
            "gold": it["gold"],
            "k": k,
            "scores": sc,
            "scores_rev": sr,
            "levels": osem.parse_score_levels(it["texts"])
            if it["q_type"] == "score"
            else None,
            "ms": round(dt * 1000, 2),
        }
        fh.write(json.dumps(rec) + "\n")
        recs.append(rec)
    fh.close()
    peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    cross_k = None
    cross_k_sha = None
    if cross_k_subsets:
        plan_items_all = {it["id"]: it for it in items}
        reasons = contract_eval.excluded_ids_for(
            recs, plan_items_all, extra_excluded_ids
        )
        excluded = set(reasons["duplicate_option_text"]) | set(reasons["explicit_ids"])
        choice_items = [
            it
            for it in items
            if it["q_type"] == "choice" and it["id"] not in excluded
        ]
        cross_k = contract_eval.evaluate_choice_cross_k(
            studym, choice_items, list(cross_k_subsets), seed=cross_k_seed
        )
        ck_path = out_dir / "cross_k_invariance.json"
        ck_path.write_text(json.dumps(cross_k, indent=1))
        cross_k_sha = sha256_file(ck_path)
    summary = summarize(
        recs,
        {it["id"]: it for it in items},
        plan_counts=plan_counts,
        extra_excluded_ids=extra_excluded_ids,
        cross_k_invariance=cross_k,
    )
    summary.update(
        {
            "peak_gb": peak_gb,
            "wall_s": round(time.time() - t0, 1),
            "predictions_sha256": sha256_file(pred_path),
        }
    )
    if cross_k_sha is not None:
        summary["cross_k_invariance_sha256"] = cross_k_sha
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def summarize(
    recs: list[dict],
    plan_items: dict,
    *,
    plan_counts: dict | None = None,
    extra_excluded_ids: list[str] | tuple[str, ...] = (),
    cross_k_invariance: dict | None = None,
) -> dict:
    """Contract v1.0 per-task metrics plus contract_checks (no pooled ``all``).

    Delegates to ``rq2_contract_eval.summarize_evaluation``: primary metrics
    exclude duplicate-option-text rows and explicit excluded ids, and the
    summary carries risk-coverage/AURC, per-rubric ordinal reliability, the
    optional choice cross-K invariance block and explicit counts.
    """
    return contract_eval.summarize_evaluation(
        recs,
        plan_items,
        scope=SCOPE,
        contract_version=osem.CONTRACT_VERSION,
        plan_counts=plan_counts,
        extra_excluded_ids=extra_excluded_ids,
        cross_k_invariance=cross_k_invariance,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout", choices=READOUTS, required=True)
    p.add_argument("--strategy", choices=STRATEGIES, required=True)
    p.add_argument(
        "--plan",
        type=Path,
        default=Path.home() / "gold-arm-data/plan_gold_only_teacher_rows/plan.jsonl",
    )
    p.add_argument("--plan-sha256", default="cbc3dbda6fa3865a")
    p.add_argument(
        "--eval-plan",
        type=Path,
        default=Path.home() / "gold-arm-data/plan_indep/plan.jsonl",
    )
    p.add_argument("--eval-plan-sha256", default="86dae18afef17241")
    p.add_argument("--eval-stride", type=int, default=1)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch-rows", type=int, default=8)
    p.add_argument("--n-perm", type=int, default=2)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-lora", type=float, default=3e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--load-checkpoint", type=Path, default=None)
    p.add_argument("--code-commit", default="uncommitted")
    p.add_argument(
        "--exclude-ids",
        default="",
        help="comma-separated eval item ids excluded from primary metrics",
    )
    p.add_argument(
        "--cross-k-subsets",
        default="",
        help="comma-separated choice candidate-subset sizes for cross-K invariance; empty disables",
    )
    p.add_argument("--cross-k-seed", type=int, default=0)
    args = p.parse_args()
    raw = args.plan.read_bytes()
    args.plan_sha256_full = hashlib.sha256(raw).hexdigest()
    if not args.plan_sha256_full.startswith(args.plan_sha256):
        raise SystemExit("plan sha mismatch")
    rows, train_plan_report = parse_plan_report(args.plan, args.plan_sha256)
    train_rows = [r for r in rows if r["split"] == "train"]
    extra_excluded_ids = [
        x.strip() for x in str(args.exclude_ids).split(",") if x.strip()
    ]
    cross_k_subsets = [
        int(x) for x in str(args.cross_k_subsets).split(",") if x.strip()
    ]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        if args.load_checkpoint is None:
            raise SystemExit("--eval-only needs --load-checkpoint")
        ckpt = torch.load(args.load_checkpoint, map_location="cpu", weights_only=False)
        studym = StudyModel(
            args.readout, args.strategy, args.seed, args.device, args.dtype
        )
        studym.load_state(ckpt["state"])
        train_meta = None
    else:
        trained = train(args, None, train_rows)
        studym, train_meta = trained["model"], trained["meta"]
    if args.eval_plan is not None:
        eval_rows, eval_plan_report = parse_plan_report(
            args.eval_plan, args.eval_plan_sha256
        )
        eval_items = [r for r in eval_rows if r["split"] == "val"][:: args.eval_stride]
        if args.eval_limit:
            eval_items = eval_items[: args.eval_limit]
        summary = evaluate_items(
            studym,
            eval_items,
            out / "eval",
            plan_counts=eval_plan_report,
            extra_excluded_ids=extra_excluded_ids,
            cross_k_subsets=cross_k_subsets,
            cross_k_seed=args.cross_k_seed,
        )
        summary.update(
            {
                "readout": args.readout,
                "strategy": args.strategy,
                "seed": args.seed,
                "eval_stride": args.eval_stride,
                "eval_plan_sha256": hashlib.sha256(
                    args.eval_plan.read_bytes()
                ).hexdigest(),
                "train_plan_sha256": args.plan_sha256_full,
                "steps": train_meta["steps"] if train_meta else None,
                "code_commit": args.code_commit,
                "plan_counts": {
                    "train": train_plan_report,
                    "eval": eval_plan_report,
                },
            }
        )
        (out / "eval/summary.json").write_text(json.dumps(summary, indent=1))
        print(
            json.dumps(
                {
                    "readout": args.readout,
                    "strategy": args.strategy,
                    "eval": {
                        "contract_version": osem.CONTRACT_VERSION,
                        "per_task": summary["per_task"],
                    },
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
