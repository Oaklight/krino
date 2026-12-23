#!/usr/bin/env python3
"""Generate real held-out raw predictions for one R5 plan split.

This is an inference-only, zero-training readout.  It reads the exact plan
bytes bound to an R5 gate report, renders the per-option judgement prompt that
is already stored in each plan record, and scores it with a named Hugging Face
causal LM:

* noul: one polarity prompt per item (``State/Question/Answer:``), reading the
  ``" no"`` and ``" yes"`` logits at the final token;
* choice/score: one judgement prompt per option (``Option: ... Does this
  option correctly answer the question? Answer:``), reading the ``" yes"``
  logit at each option's final token, so the option axis is the presented
  order and softmax normalises within the item;
* ``scores_rev`` is the same pointwise readout under reversed display order.
  Because each option is judged independently, it is exactly equal to
  ``scores``; this is a property of the readout, not a skipped computation.

The script never trains, fits a calibrator, reads calibration labels for
model selection, or modifies the plan.  It writes one prediction JSONL plus a
provenance JSON with model id/revision, code commit, plan hash, device, dtype,
prompt count and elapsed time.  No calibrated metric is produced here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.scripts import rq2_calibration_gate as gate


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def item_prompts(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """One prompt per item/option from the plan's stored bytes.

    Noul rows are one polarity prompt with the ``["no", "yes"]`` answer axis.
    Choice/score rows carry one judgement prompt per presented option.
    """
    out: list[dict[str, Any]] = []
    for item in bundle["items"]:
        if item["q_type"] == "noul":
            out.append(
                {
                    "id": item["id"],
                    "q_type": "noul",
                    "gold": int(item["gold"]),
                    "prompts": [str(item["state"])],
                    "noul_polarity_prompt": True,
                    "instr": item.get("instr", ""),
                }
            )
        else:
            out.append(
                {
                    "id": item["id"],
                    "q_type": item["q_type"],
                    "gold": int(item["gold"]),
                    "prompts": [str(item["state"])] * len(item["texts"]),
                    "noul_polarity_prompt": False,
                    "instr": item.get("instr", ""),
                    "texts": list(item["texts"]),
                }
            )
    return out


def build_prompts_from_plan(raw: bytes, split: str) -> list[dict[str, Any]]:
    """Build prompts directly from the plan records' stored prompt bytes.

    The plan already stores the exact rendered prompt: noul rows carry the
    polarity prompt in ``suffix``; choice/score rows carry
    ``prefix + suffix`` per option, with ``prefix`` shared across the row.
    Reading those bytes avoids any re-render drift and keeps scoring identical
    to the plan the gate audited.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        rid = str(record["row_id"])
        if rid not in grouped:
            grouped[rid] = []
            order.append(rid)
        grouped[rid].append(record)
    out: list[dict[str, Any]] = []
    for rid in order:
        records = sorted(grouped[rid], key=lambda r: int(r["option_index"]))
        first = records[0]
        if first.get("answerable") is False:
            continue
        if str(first.get("split", "train")) != split:
            continue
        q_type = str(first["q_type"])
        if q_type == "noul":
            out.append(
                {
                    "id": rid,
                    "q_type": "noul",
                    "gold": 1 if int(first["label"]) == 1 else 0,
                    "prompts": [str(first["suffix"])],
                    "noul_polarity_prompt": True,
                }
            )
        else:
            out.append(
                {
                    "id": rid,
                    "q_type": q_type,
                    "gold": next(
                        i
                        for i, record in enumerate(records)
                        if int(record["label"]) == 1
                    ),
                    "prompts": [
                        str(record["prefix"]) + str(record["suffix"])
                        for record in records
                    ],
                    "noul_polarity_prompt": False,
                }
            )
    return out


def _load_model(model_id: str, device: str, dtype: str, revision: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"local_files_only": True}
    if revision:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, **kwargs)
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, tokenizer


_STARTED_AT = time.time()


def _score_prompts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    device: str,
    batch_size: int,
    yes_id: int,
    no_id: int,
) -> list[list[float]]:
    """Return ``[logit(no), logit(yes)]`` at each prompt's final token."""
    import torch

    results: list[list[float]] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch = list(prompts[start : start + batch_size])
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            lengths = attention_mask.sum(dim=1) - 1
            last = logits[torch.arange(len(batch), device=device), lengths].float()
            pair = last[:, [no_id, yes_id]]
            results.extend(pair.cpu().tolist())
            if (start // batch_size) % 20 == 0:
                print(
                    json.dumps(
                        {
                            "progress": start + len(batch),
                            "total": len(prompts),
                            "elapsed_s": round(time.time() - _STARTED_AT, 1),
                        }
                    ),
                    flush=True,
                )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 means all items")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provenance-out", type=Path, required=True)
    parser.add_argument("--code-commit", default="unresolved")
    args = parser.parse_args(argv)

    raw = args.plan.read_bytes()
    actual = sha256_bytes(raw)
    if actual != args.plan_sha256:
        raise SystemExit(
            f"plan sha mismatch: expected {args.plan_sha256}, got {actual}"
        )
    # Validate the plan parses under the gate parser; the prompt bytes used
    # below come from the same hashed buffer.
    gate.load_plan_bundle(args.plan, split=args.split, expected_sha256=args.plan_sha256)
    items = build_prompts_from_plan(raw, args.split)
    if args.limit:
        items = items[: args.limit]
    flat: list[str] = []
    owner: list[tuple[int, int]] = []
    for index, item in enumerate(items):
        for option_index, prompt in enumerate(item["prompts"]):
            flat.append(prompt)
            owner.append((index, option_index))
    model, tokenizer = _load_model(args.model, args.device, args.dtype, args.revision)
    yes_ids = tokenizer.encode(" yes", add_special_tokens=False)
    no_ids = tokenizer.encode(" no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise SystemExit(f"yes/no are not single tokens: {yes_ids} {no_ids}")
    global _STARTED_AT
    _STARTED_AT = time.time()
    pairs = _score_prompts(
        model,
        tokenizer,
        flat,
        device=args.device,
        batch_size=args.batch_size,
        yes_id=yes_ids[0],
        no_id=no_ids[0],
    )
    elapsed = time.time() - _STARTED_AT
    scores_by_item: list[list[list[float]]] = [
        [[] for _ in item["prompts"]] for item in items
    ]
    for (item_index, option_index), pair in zip(owner, pairs):
        scores_by_item[item_index][option_index] = pair
    predictions: list[dict[str, Any]] = []
    for item, option_scores in zip(items, scores_by_item):
        if item["noul_polarity_prompt"]:
            # Polarity prompt has one answer position; its [no, yes] logits are
            # the two option scores in natural ["no", "yes"] order.
            scores = option_scores[0]
        else:
            # One judgement prompt per option; the positive-answer logit is the
            # option score used by the judgement readout.
            scores = [pair[1] for pair in option_scores]
        predictions.append(
            {
                "id": item["id"],
                "q_type": item["q_type"],
                "gold": item["gold"],
                "k": len(scores),
                "scores": scores,
                # Pointwise readout: reversing display order cannot change an
                # independently judged option score.
                "scores_rev": list(scores),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in predictions:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    provenance = {
        "schema": "krino.rq1_r5_eval_predictions/1",
        "model": args.model,
        "revision": args.revision,
        "code_commit": args.code_commit,
        "plan": args.plan.name,
        "plan_sha256": actual,
        "split": args.split,
        "n_items": len(predictions),
        "n_prompts": len(flat),
        "device": args.device,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "elapsed_s": round(elapsed, 3),
        "prompts_per_s": round(len(flat) / elapsed, 4) if elapsed else None,
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "transformers": __import__("transformers").__version__,
        "predictions_sha256": sha256_file(args.out),
        "scores_rev": "identical to scores for pointwise judgement readout",
        "calibration_stage": "raw predictions only; no fit/apply",
        "readout": "per-option judgement log P(yes); noul [log P(no), log P(yes)]",
    }
    args.provenance_out.parent.mkdir(parents=True, exist_ok=True)
    args.provenance_out.write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "PREDICTIONS_WRITTEN",
                "n_items": len(predictions),
                "n_prompts": len(flat),
                "elapsed_s": round(elapsed, 3),
                "predictions_sha256": provenance["predictions_sha256"],
                "out": str(args.out),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
