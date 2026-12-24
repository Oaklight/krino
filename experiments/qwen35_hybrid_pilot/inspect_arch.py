#!/usr/bin/env python3
"""Inspect the Qwen3.5-0.8B text-only hybrid architecture on real weights.

Read-only exploratory P1 inspection.  It records:

1. the real layer layout and the state each cache layer holds (full-attention
   KV, GDN conv state, GDN recurrent state);
2. whether a suffix that continues a shared prefix with its local positions
   reproduces the dense full-sequence forward;
3. whether candidates stay isolated when one prefix cache is forked;
4. whether a forked prefix is differentiable and whether backbone training
   through it works;
5. per-row branch state bytes at several prefix lengths.

Only text inputs are used.  No vision tower is loaded or called and no image
data is read.  The JSON output is sanitized: no hostnames, operator paths, process
ids, or device identifiers.

Usage:
    python experiments/qwen35_hybrid_pilot/inspect_arch.py \
        --model Qwen/Qwen3.5-0.8B-Base --device cuda:0 --out arch.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.src.backbone import is_hybrid_model, load_qwen35_base_with_head
from model.src.hybrid_cache import fork_prefix_cache

TEXT = (
    "The committee reviewed the proposal on Tuesday and asked for a shorter "
    "summary before the next meeting. The chair noted that the budget line "
    "for travel was still unresolved and that two members had sent comments "
    "in writing. A revised draft is due on Friday. "
)


def _snapshot_revision(model_id: str) -> str:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, local_files_only=True)).name


def _load(model_id: str, device: str, dtype: torch.dtype):
    model, tokenizer, head = load_qwen35_base_with_head(
        model_id, device=device, dtype=dtype, freeze=True, flash_attention=False
    )
    model.eval()
    if head is not None:
        head.eval()
    return model, tokenizer, head


def _encoder_ids(tokenizer: Any, text: str, length: int, device: str) -> torch.Tensor:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    while len(ids) < length:
        ids = ids + ids
    return torch.tensor([ids[:length]], dtype=torch.long, device=device)


def _hidden(model: Any, **kwargs: Any) -> torch.Tensor:
    output = model(**kwargs)
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        hidden = output.hidden_states[-1]
    return hidden


def _tensor_info(value: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype).replace("torch.", ""),
        "requires_grad": bool(value.requires_grad),
        "has_grad_fn": value.grad_fn is not None,
    }


def _config_summary(config: Any) -> dict[str, Any]:
    text = getattr(config, "text_config", config)
    keys = (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "layer_types",
        "full_attention_interval",
        "linear_conv_kernel_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "mamba_ssm_dtype",
        "max_position_embeddings",
        "vocab_size",
        "tie_word_embeddings",
        "rope_parameters",
    )
    summary = {key: getattr(text, key, None) for key in keys}
    layer_types = list(summary.get("layer_types") or [])
    summary["layer_type_counts"] = {
        name: layer_types.count(name) for name in sorted(set(layer_types))
    }
    summary["hybrid"] = is_hybrid_model(config)
    summary["outer_model_type"] = getattr(config, "model_type", None)
    summary["has_vision_config"] = getattr(config, "vision_config", None) is not None
    return summary


def _module_map(model: Any) -> dict[str, Any]:
    layers = getattr(model, "layers", None)
    if layers is None:
        raise RuntimeError("text tower has no `layers`")
    rows = [
        {
            "layer_index": index,
            "children": {
                name: type(child).__name__ for name, child in layer.named_children()
            },
        }
        for index, layer in enumerate(layers)
    ]
    return {
        "text_tower_class": type(model).__name__,
        "num_layers": len(rows),
        "layers": rows,
    }


def _cache_summary(cache: Any) -> dict[str, Any]:
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise RuntimeError(f"cache {type(cache).__name__} has no `layers`")
    rows = []
    per_row_bytes = 0
    for index, layer in enumerate(layers):
        row: dict[str, Any] = {
            "layer_index": index,
            "cache_layer_class": type(layer).__name__,
        }
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            if torch.is_tensor(value):
                row[name] = _tensor_info(value)
                per_row_bytes += value.numel() * value.element_size()
        for name in ("conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if isinstance(value, dict):
                row[name] = {
                    str(key): _tensor_info(tensor) for key, tensor in value.items()
                }
                per_row_bytes += sum(
                    t.numel() * t.element_size() for t in value.values()
                )
        rows.append(row)
    return {
        "cache_class": type(cache).__name__,
        "num_cache_layers": len(rows),
        "state_bytes_one_row": per_row_bytes,
        "layers": rows,
    }


def _compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    left = reference.reshape(-1).float()
    right = candidate.reshape(-1).float()
    diff = (left - right).abs()
    return {
        "shape": list(reference.shape),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "bit_equal": bool(torch.equal(reference, candidate)),
    }


def _cache_hash(cache: Any) -> str:
    """Hash every cache tensor; metadata is out of scope for this check."""
    digest = hashlib.sha256()
    for index, layer in enumerate(getattr(cache, "layers", [])):
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            if torch.is_tensor(value):
                digest.update(f"{index}:{name}".encode())
                digest.update(
                    value.detach()
                    .cpu()
                    .contiguous()
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
        for name in ("conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if isinstance(value, dict):
                for key, tensor in sorted(value.items()):
                    digest.update(f"{index}:{name}:{key}".encode())
                    digest.update(
                        tensor.detach()
                        .cpu()
                        .contiguous()
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
    return digest.hexdigest()


def _branch_from_cache(
    model: Any,
    cache: Any,
    suffix_ids: torch.Tensor,
    rows: int,
    prefix_len: int,
    suffix_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Last suffix hidden states for ``rows`` candidates over an existing cache."""
    if suffix_positions is None:
        suffix_positions = torch.arange(
            prefix_len, prefix_len + suffix_ids.shape[1], device=suffix_ids.device
        ).unsqueeze(0)
    suffix = suffix_ids.repeat(rows, 1)
    positions = suffix_positions.repeat(rows, 1)
    mask = torch.ones(
        (rows, prefix_len + suffix_ids.shape[1]),
        dtype=torch.long,
        device=suffix_ids.device,
    )
    out = _hidden(
        model,
        input_ids=suffix,
        attention_mask=mask,
        position_ids=positions,
        past_key_values=fork_prefix_cache(cache, rows),
    )
    return out[:, -1]


def _branch_last_hidden(
    model: Any,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    *,
    rows: int = 1,
    suffix_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    prefix_length = prefix_ids.shape[1]
    prefix_positions = torch.arange(prefix_length, device=prefix_ids.device).unsqueeze(
        0
    )
    prefix_out = model(
        input_ids=prefix_ids, position_ids=prefix_positions, use_cache=True
    )
    return _branch_from_cache(
        model,
        prefix_out.past_key_values,
        suffix_ids,
        rows,
        prefix_length,
        suffix_positions,
    )


def _position_and_isolation(
    model: Any, tokenizer: Any, device: str, prefix_len: int = 96, suffix_len: int = 8
) -> dict[str, Any]:
    prefix_ids = _encoder_ids(tokenizer, TEXT, prefix_len, device)
    suffix_a = _encoder_ids(
        tokenizer, "Option A: the first answer.", suffix_len, device
    )
    suffix_b = _encoder_ids(
        tokenizer, "Option B: a different answer.", suffix_len, device
    )
    suffix_c = _encoder_ids(
        tokenizer, "Option C: a somewhat longer option here.", suffix_len, device
    )
    positions = torch.arange(prefix_len + suffix_len, device=device).unsqueeze(0)

    with torch.inference_mode():
        dense_a = _hidden(
            model,
            input_ids=torch.cat([prefix_ids, suffix_a], dim=1),
            position_ids=positions,
        )[:, -1]
        dense_b = _hidden(
            model,
            input_ids=torch.cat([prefix_ids, suffix_b], dim=1),
            position_ids=positions,
        )[:, -1]
        branch_a = _branch_last_hidden(model, prefix_ids, suffix_a)
        branch_b = _branch_last_hidden(model, prefix_ids, suffix_b)
        branch_c = _branch_last_hidden(model, prefix_ids, suffix_c)
        reset_positions = torch.arange(suffix_len, device=device).unsqueeze(0)
        reset_a = _branch_last_hidden(
            model, prefix_ids, suffix_a, suffix_positions=reset_positions
        )

        prefix_one = model(
            input_ids=prefix_ids,
            position_ids=torch.arange(prefix_len, device=device).unsqueeze(0),
            use_cache=True,
        )
        isolated_cache = prefix_one.past_key_values
        before_hash = _cache_hash(isolated_cache)
        first_fork = fork_prefix_cache(isolated_cache, 3)
        fork_rows = {
            "conv_rows": int(
                next(
                    iter(
                        next(
                            layer
                            for layer in first_fork.layers
                            if getattr(layer, "conv_states", None)
                            and layer.conv_states.get(0) is not None
                        ).conv_states.values()
                    )
                ).shape[0]
            ),
            "key_rows": int(
                next(
                    layer.keys
                    for layer in first_fork.layers
                    if torch.is_tensor(getattr(layer, "keys", None))
                ).shape[0]
            ),
        }
        del first_fork
        mask = torch.ones((3, prefix_len + suffix_len), dtype=torch.long, device=device)
        rows_positions = (
            torch.arange(prefix_len, prefix_len + suffix_len, device=device)
            .unsqueeze(0)
            .repeat(3, 1)
        )
        batched = _hidden(
            model,
            input_ids=torch.cat([suffix_a, suffix_b, suffix_c], dim=0),
            attention_mask=mask,
            position_ids=rows_positions,
            past_key_values=fork_prefix_cache(isolated_cache, 3),
        )[:, -1]
        swapped = _hidden(
            model,
            input_ids=torch.cat([suffix_c, suffix_a, suffix_b], dim=0),
            attention_mask=mask,
            position_ids=rows_positions,
            past_key_values=fork_prefix_cache(isolated_cache, 3),
        )[:, -1]
        after_hash = _cache_hash(isolated_cache)
        reused = _branch_from_cache(model, isolated_cache, suffix_a, 1, prefix_len)

    compare_a = _compare(dense_a, branch_a)
    compare_b = _compare(dense_b, branch_b)
    return {
        "prefix_len": prefix_len,
        "suffix_len": suffix_len,
        "dense_vs_branch_a": compare_a,
        "dense_vs_branch_b": compare_b,
        "dense_vs_branch_max_abs_hidden": max(
            compare_a["max_abs_diff"], compare_b["max_abs_diff"]
        ),
        "branch_reset_positions_vs_dense": _compare(dense_a, reset_a),
        "candidate_isolation": {
            "batched_vs_isolated_a": _compare(branch_a, batched[0:1]),
            "batched_vs_isolated_b": _compare(branch_b, batched[1:2]),
            "batched_vs_isolated_c": _compare(branch_c, batched[2:3]),
            "swapped_row0_vs_c": _compare(batched[2:3], swapped[0:1]),
            "swapped_row1_vs_a": _compare(batched[0:1], swapped[1:2]),
            "fork_rows": fork_rows,
        },
        "cache_reuse_after_fork": _compare(branch_a, reused),
        "cache_hash_unchanged_by_fork": before_hash == after_hash,
    }


def _bytes(info: dict[str, Any]) -> int:
    size = 1
    for value in info["shape"]:
        size *= int(value)
    width = {"float32": 4, "bfloat16": 2, "float16": 2}.get(info["dtype"], 0)
    return size * width


def _state_bytes(cache_summary: dict[str, Any]) -> dict[str, Any]:
    constant = 0
    kv_per_token = 0.0
    for layer in cache_summary["layers"]:
        for name in ("conv_states", "recurrent_states"):
            constant += sum(_bytes(info) for info in layer.get(name, {}).values())
        for name in ("keys", "values"):
            if name in layer:
                info = layer[name]
                tokens = info["shape"][2]
                if tokens:
                    kv_per_token += _bytes(info) / tokens
    return {
        "constant_state_bytes": int(constant),
        "kv_bytes_per_prefix_token": round(kv_per_token),
        "per_row_bytes": {
            str(length): round(constant + kv_per_token * length)
            for length in (96, 512, 1024, 2048, 4096)
        },
    }


def _cache_state_grad_flags(cache: Any) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    for index, layer in enumerate(getattr(cache, "layers", [])):
        entry: dict[str, Any] = {}
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            if torch.is_tensor(value):
                entry[name] = {
                    "requires_grad": bool(value.requires_grad),
                    "has_grad_fn": value.grad_fn is not None,
                }
        for name in ("conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if isinstance(value, dict):
                entry[name] = {
                    str(key): {
                        "requires_grad": bool(tensor.requires_grad),
                        "has_grad_fn": tensor.grad_fn is not None,
                    }
                    for key, tensor in value.items()
                }
        if entry:
            flags[str(index)] = entry
    return flags


def _grad_test(model: Any, tokenizer: Any, device: str) -> dict[str, Any]:
    model.eval()
    embed = model.get_input_embeddings()
    prefix_len, suffix_len = 64, 6
    prefix_ids = _encoder_ids(tokenizer, TEXT, prefix_len, device)
    suffix_ids = _encoder_ids(tokenizer, "Option A.", suffix_len, device)
    torch.manual_seed(0)
    probe = torch.nn.Linear(model.config.hidden_size, 1).to(device).eval()
    for param in probe.parameters():
        param.requires_grad_(False)

    def loss_of(hidden: torch.Tensor) -> torch.Tensor:
        return probe(hidden.float()).sum()

    result: dict[str, Any] = {"scope": "fp32, frozen params, inputs_embeds grad"}
    with torch.enable_grad():
        emb = (
            embed(torch.cat([prefix_ids, suffix_ids], dim=1))
            .detach()
            .requires_grad_(True)
        )
        dense_hidden = _hidden(
            model,
            inputs_embeds=emb,
            position_ids=torch.arange(prefix_len + suffix_len, device=device).unsqueeze(
                0
            ),
        )
        dense_loss = loss_of(dense_hidden[:, -1])
        dense_loss.backward()
        dense_grad = emb.grad.detach().clone()
    result["dense"] = {
        "status": "ok",
        "loss": float(dense_loss),
        "grad_prefix_max": float(dense_grad[:, :prefix_len].abs().max()),
        "grad_suffix_max": float(dense_grad[:, prefix_len:].abs().max()),
    }

    try:
        with torch.enable_grad():
            prefix_emb = embed(prefix_ids).detach().requires_grad_(True)
            prefix_out = model(
                inputs_embeds=prefix_emb,
                position_ids=torch.arange(prefix_len, device=device).unsqueeze(0),
                use_cache=True,
            )
            cache = prefix_out.past_key_values
            flags = _cache_state_grad_flags(cache)
            suffix_emb = embed(suffix_ids).detach().requires_grad_(True)
            mask = torch.ones(
                (1, prefix_len + suffix_len), dtype=torch.long, device=device
            )
            positions = torch.arange(
                prefix_len, prefix_len + suffix_len, device=device
            ).unsqueeze(0)
            branch_hidden = _hidden(
                model,
                inputs_embeds=suffix_emb,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=fork_prefix_cache(cache, 1),
            )
            branch_loss = loss_of(branch_hidden[:, -1])
            branch_loss.backward()
            branch_grad_prefix = prefix_emb.grad.detach().clone()
            branch_grad_suffix = suffix_emb.grad.detach().clone()
        result["branch"] = {
            "status": "ok",
            "cache_states_at_prefix_forward": flags,
            "loss": float(branch_loss),
            "grad_prefix_max": float(branch_grad_prefix.abs().max()),
            "grad_suffix_max": float(branch_grad_suffix.abs().max()),
            "loss_abs_diff_vs_dense": abs(float(branch_loss) - float(dense_loss)),
            "grad_prefix_compare": _compare(
                dense_grad[:, :prefix_len], branch_grad_prefix
            ),
            "grad_suffix_compare": _compare(
                dense_grad[:, prefix_len:], branch_grad_suffix
            ),
        }
    except Exception as error:  # noqa: BLE001 - record, do not hide
        result["branch"] = {"status": "failed", "error": repr(error)}

    result["backbone_param_grad"] = _backbone_param_grad(
        model, prefix_ids, suffix_ids, device
    )
    return result


def _backbone_param_grad(
    model: Any, prefix_ids: torch.Tensor, suffix_ids: torch.Tensor, device: str
) -> dict[str, Any]:
    gdn = model.layers[0].linear_attn.out_proj.weight
    attention_index = next(
        index
        for index, kind in enumerate(model.config.layer_types)
        if kind == "full_attention"
    )
    attention = model.layers[attention_index].self_attn.o_proj.weight
    params = {"gdn_out_proj": gdn, "attention_o_proj": attention}
    for param in params.values():
        param.requires_grad_(True)

    def collect() -> dict[str, Any]:
        return {
            name: {
                "loss": loss_value,
                "grad_max": float(param.grad.abs().max())
                if param.grad is not None
                else 0.0,
                "grad_finite": bool(torch.isfinite(param.grad).all())
                if param.grad is not None
                else False,
            }
            for name, param in params.items()
        }

    out: dict[str, Any] = {}
    try:
        model.zero_grad(set_to_none=True)
        full = torch.cat([prefix_ids, suffix_ids], dim=1)
        hidden = _hidden(
            model,
            input_ids=full,
            position_ids=torch.arange(full.shape[1], device=device).unsqueeze(0),
        )
        loss_value = float(hidden.float().sum())
        hidden.float().sum().backward()
        out["dense"] = {"status": "ok", **collect()}
    except Exception as error:  # noqa: BLE001
        out["dense"] = {"status": "failed", "error": repr(error)}

    try:
        model.zero_grad(set_to_none=True)
        prefix_out = model(
            input_ids=prefix_ids,
            position_ids=torch.arange(prefix_ids.shape[1], device=device).unsqueeze(0),
            use_cache=True,
        )
        cache = prefix_out.past_key_values
        mask = torch.ones(
            (1, prefix_ids.shape[1] + suffix_ids.shape[1]),
            dtype=torch.long,
            device=device,
        )
        positions = torch.arange(
            prefix_ids.shape[1],
            prefix_ids.shape[1] + suffix_ids.shape[1],
            device=device,
        ).unsqueeze(0)
        hidden = _hidden(
            model,
            input_ids=suffix_ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=fork_prefix_cache(cache, 1),
        )
        loss_value = float(hidden.float().sum())
        hidden.float().sum().backward()
        out["branch"] = {"status": "ok", **collect()}
    except Exception as error:  # noqa: BLE001
        out["branch"] = {"status": "failed", "error": repr(error)}

    for param in params.values():
        param.requires_grad_(False)
    return out


def _env() -> dict[str, Any]:
    import transformers

    def present(name: str) -> bool:
        try:
            __import__(name)
        except Exception:  # noqa: BLE001
            return False
        return True

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "fla": present("fla"),
        "causal_conv1d": present("causal_conv1d"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    report: dict[str, Any] = {
        "schema": "krino.qwen35_hybrid.inspect/v1",
        "model_id": args.model,
        "revision": _snapshot_revision(args.model),
        "env": _env(),
        "scope": "text-only architecture inspection; no training, no claims",
    }

    for dtype_name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
        model, tokenizer, head = _load(args.model, args.device, dtype)
        measured: dict[str, int] = {}
        cache_summary: dict[str, Any] = {}
        for length in (96, 512, 2048):
            ids = _encoder_ids(tokenizer, TEXT, length, args.device)
            with torch.inference_mode():
                output = model(input_ids=ids, use_cache=True)
                cache = output.past_key_values
            current = _cache_summary(cache)
            measured[str(length)] = current["state_bytes_one_row"]
            if length == 96:
                cache_summary = current
        section: dict[str, Any] = {
            "config": _config_summary(model.config),
            "modules": _module_map(model),
            "cache": cache_summary,
            "state_bytes_measured": measured,
            "lm_head_present": head is not None,
        }
        section["state_bytes"] = _state_bytes(section["cache"])
        section["position_and_isolation"] = _position_and_isolation(
            model, tokenizer, args.device
        )
        if dtype is torch.float32:
            section["differentiability"] = _grad_test(model, tokenizer, args.device)
        report[dtype_name] = section
        del model, tokenizer, head, cache, output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report["elapsed_s"] = round(time.time() - started, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
