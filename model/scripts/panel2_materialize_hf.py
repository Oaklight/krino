"""Materialise a panel-2 LoRA or full-FT checkpoint as a plain HF model.

The panel-2 trainer writes adapters to ``lora.pt`` and full fine-tune weights
to ``weights.pt``.  Neither file can be read by the native Qwen3-Reranker
scorer, which expects a normal HuggingFace model directory.  This script folds
the adapter into the backbone (or loads the full state dict), saves the model
and tokenizer, reloads the saved directory with no adapter, and checks the
reloaded logits against the in-memory adapted model.

The check is the point of the script: a merge that silently loses the adapter,
applies it twice, or saves the unadapted base would otherwise produce a
plausible native-readout number for the wrong weights.  The verification fails
loudly instead.

The module has no top-level torch import so its request validation and manifest
construction are testable on a torch-free interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = 1
CHECKPOINT_FILES = {"lora": "lora.pt", "full_ft": "weights.pt"}

PROBE_TEXTS = (
    "The customer wants a refund for a duplicate charge on the last invoice.",
    "Which answer is correct?",
    "A. billing_question\nB. cancel_order",
)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """Return the sha256 of a file without holding it in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_targets(text: str) -> tuple[str, ...]:
    """Parse a comma-separated LoRA target list, dropping duplicates."""
    targets = tuple(
        target
        for target in dict.fromkeys(
            part.strip() for part in str(text).split(",") if part.strip()
        )
    )
    return targets


def validate_request(
    *,
    base_model: str,
    trainer_output: Path,
    kind: str,
    output: Path,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_layers: int = 8,
    lora_targets: str = "q_proj,k_proj,v_proj,o_proj",
) -> list[str]:
    """Return every request error, empty when the request can be materialised."""
    errors: list[str] = []
    if not str(base_model).strip():
        errors.append("base_model must name a HuggingFace id or local snapshot")
    if kind not in CHECKPOINT_FILES:
        errors.append(f"kind must be one of {sorted(CHECKPOINT_FILES)}, got {kind!r}")
    else:
        source = Path(trainer_output)
        if not source.is_dir():
            errors.append(f"trainer output is not a directory: {source}")
        else:
            checkpoint = source / CHECKPOINT_FILES[kind]
            if not checkpoint.is_file():
                errors.append(f"missing checkpoint file: {checkpoint}")
            elif checkpoint.stat().st_size <= 0:
                errors.append(f"checkpoint file is empty: {checkpoint}")
    if Path(output).exists():
        errors.append(f"output path already exists (refusing to overwrite): {output}")
    if kind == "lora":
        if lora_rank <= 0:
            errors.append("lora_rank must be positive")
        if lora_alpha <= 0:
            errors.append("lora_alpha must be positive")
        if lora_layers <= 0:
            errors.append("lora_layers must be positive for a panel-2 adapter")
        if not parse_targets(lora_targets):
            errors.append("lora_targets must name at least one linear layer")
    return errors


def build_manifest(
    *,
    base_model: str,
    kind: str,
    checkpoint_name: str,
    checkpoint_sha256: str,
    checkpoint_bytes: int,
    output_name: str,
    merged_layers: int | None,
    probe_max_abs_diff: float,
    tolerance: float,
    lora: dict | None,
    code_commit: str,
    created_utc: str | None = None,
) -> dict:
    """Build the provenance record written beside a materialised model."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "base_model": base_model,
        "checkpoint_file": checkpoint_name,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_bytes": int(checkpoint_bytes),
        "output_name": output_name,
        "merged_layers": merged_layers,
        "lora": lora,
        "probe_max_abs_diff": float(probe_max_abs_diff),
        "tolerance": float(tolerance),
        "verified": bool(probe_max_abs_diff <= tolerance),
        "code_commit": code_commit,
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument(
        "--base-snapshot", type=Path, default=None,
        help="local snapshot path; defaults to the --base-model id",
    )
    parser.add_argument("--trainer-output", type=Path, required=True)
    parser.add_argument("--kind", choices=sorted(CHECKPOINT_FILES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-layers", type=int, default=8)
    parser.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--device", default=None)
    parser.add_argument("--code-commit", default=None)
    return parser.parse_args(argv)


def _logits(model, tokenizer, texts: list[str], device: str):
    import torch

    encoded = tokenizer(texts, return_tensors="pt", padding=True,
                        add_special_tokens=False)
    inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        return model(**inputs).logits.float()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    errors = validate_request(
        base_model=args.base_model,
        trainer_output=args.trainer_output,
        kind=args.kind,
        output=args.output,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_layers=args.lora_layers,
        lora_targets=args.lora_targets,
    )
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 2

    import torch

    from model.src.backbone import load_causal_lm
    from model.src.lora import inject_lora, merge_lora
    from model.evaluation.run_provenance import resolve_code_commit

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    snapshot = args.base_snapshot or args.base_model
    checkpoint_name = CHECKPOINT_FILES[args.kind]
    checkpoint = args.trainer_output / checkpoint_name
    checkpoint_sha = sha256_file(checkpoint)
    checkpoint_bytes = checkpoint.stat().st_size

    model, tokenizer = load_causal_lm(
        str(snapshot), device=device, dtype=torch.bfloat16,
        freeze=True, flash_attention=False,
    )
    lora_record = None
    merged_layers = None
    if args.kind == "lora":
        targets = parse_targets(args.lora_targets)
        lora_record = {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "layers": args.lora_layers,
            "targets": list(targets),
            "dropout": 0.0,
            "source_sha256": checkpoint_sha,
        }
        adapted = inject_lora(
            model, targets=targets, rank=args.lora_rank,
            alpha=args.lora_alpha, last_n_layers=args.lora_layers,
        )
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        state = payload.get("lora") if isinstance(payload, dict) else None
        if not isinstance(state, dict):
            print(f"error: {checkpoint} has no 'lora' state dict", file=sys.stderr)
            return 2
        expected = {name for name, _ in model.named_parameters() if "lora_" in name}
        unexpected = sorted(set(state) - expected)
        missing = sorted(expected - set(state))
        if unexpected or missing:
            print(
                f"error: adapter state mismatch for {checkpoint}: "
                f"{len(unexpected)} unexpected, {len(missing)} missing; "
                f"first unexpected {unexpected[:2]}, first missing {missing[:2]}",
                file=sys.stderr,
            )
            return 2
        incompatible = model.load_state_dict(state, strict=False)
        missing_lora = sorted(
            name for name in expected if name in incompatible.missing_keys
        )
        if incompatible.unexpected_keys or missing_lora:
            print(
                "error: strict LoRA load mismatch: "
                f"{len(incompatible.unexpected_keys)} unexpected, "
                f"{len(missing_lora)} adapter parameters not loaded",
                file=sys.stderr,
            )
            return 2
        merged_layers = merge_lora(model)
        if merged_layers != adapted:
            print(
                f"error: merged {merged_layers} layers but injected {adapted}",
                file=sys.stderr,
            )
            return 2
    else:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if not isinstance(state, dict):
            print(f"error: {checkpoint} is not a state dict", file=sys.stderr)
            return 2
        model.load_state_dict(state, strict=True)

    model.eval()
    with torch.no_grad():
        before = _logits(model, tokenizer, list(PROBE_TEXTS), device)

    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    reloaded, reload_tokenizer = load_causal_lm(
        str(args.output), device=device, dtype=torch.bfloat16,
        freeze=True, flash_attention=False,
    )
    reloaded.eval()
    with torch.no_grad():
        after = _logits(reloaded, reload_tokenizer, list(PROBE_TEXTS), device)
    max_diff = float((before - after).abs().max().item())
    print(f"probe max |logit difference| = {max_diff:.6f} "
          f"(tolerance {args.tolerance})", flush=True)
    if not max_diff <= args.tolerance:
        print(
            "error: reloaded HF model does not reproduce the adapted model",
            file=sys.stderr,
        )
        return 1

    manifest = build_manifest(
        base_model=args.base_model,
        kind=args.kind,
        checkpoint_name=checkpoint_name,
        checkpoint_sha256=checkpoint_sha,
        checkpoint_bytes=checkpoint_bytes,
        output_name=args.output.name,
        merged_layers=merged_layers,
        probe_max_abs_diff=max_diff,
        tolerance=args.tolerance,
        lora=lora_record,
        code_commit=resolve_code_commit(ROOT, args.code_commit),
    )
    (args.output / "materialize_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    print(f"wrote {args.output / 'materialize_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
