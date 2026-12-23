#!/usr/bin/env python3
"""Bounded adapted-forward parity pilot using existing checkpoints.

Loads the exact merged trainer without modifying it. Compares dense marker-local
and independent candidate-end forwards for the same adapted backbone and head.
Only registered Noul/Score eval-role rows are used; Choice is not run.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT = Path("<PRIVATE_WORKSPACE>")
CODE = ROOT / 'code'
sys.path.insert(0, str(CODE))
from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml
from model.scripts import lmhead_pilot as lp
from model.scripts import train_candidate_local_matched as matched


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--role', choices=['train', 'model_selection', 'eval'], default='eval')
    parser.add_argument('--per-type', type=int, default=2)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--tolerance', type=float, default=1e-3)
    parser.add_argument('--convert-to-float32', action='store_true')
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.per_type < 1 or not (0 < args.tolerance <= 1e-3):
        raise ValueError('nonempty pilot and tolerance in (0, 0.001] required')
    if args.outdir.exists():
        raise FileExistsError(args.outdir)
    args.outdir.mkdir(parents=True)

    # Checkpoint loader enforces implementation/model/embedding bindings. It also
    # enforces checkpoint dtype, so construct the pilot in the checkpoint dtype.
    import torch as _torch
    payload = _torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    dtype = payload['config']['dtype']
    model, checkpoint = matched.load_checkpoint(
        args.checkpoint, device=args.device, dtype=dtype, candidate_batch=4
    )
    if args.convert_to_float32:
        # Diagnostic only: checkpoint loader refuses precision overrides. Cast
        # the already verified adapted model explicitly and record the change.
        model.causal.to(dtype=torch.float32)
        model.dtype = torch.float32
        model.dtype_name = 'float32'
        dtype = 'float32'
    reader = matched._DenseReader(model)
    items, report = matched.load_plan(
        args.plan, args.plan_sha256, args.role,
        per_type=args.per_type, subset_seed=args.seed,
        q_types=['noul', 'score'],
    )
    # Enforce full three-role exclusion independently of the checkpoint's train
    # report; eval never supplies training or selection rows to this pilot.
    full = {}
    for role, name, pin in [
        ('train', 'v3_train_plan.jsonl', 'af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139'),
        ('model_selection', 'v3_model_selection_plan.jsonl', '149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b'),
        ('eval', 'v3_eval_plan.jsonl', '25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2'),
    ]:
        full[role], _ = matched.load_plan(ROOT / 'data' / name, pin, role)
    disjoint = matched.audit_role_disjoint(full)

    rows = []
    for item in items:
        k = len(item['texts'])
        canonical = list(range(k))
        layout = ml.layout_marker_local(
            item['state'], item['instr'], item['texts'], lh.stable_ids(k), canonical
        )
        dense = ml.candidate_states(lp, reader, layout).float()
        independent, resource = model.candidate_states(item, canonical, grad=False)
        independent = independent.float()
        valid = torch.ones((1, k), dtype=torch.bool, device=model.device)
        with torch.no_grad():
            dense_logits = model.head(dense.unsqueeze(0).float(), valid)[0]
            independent_logits = model.head(independent.unsqueeze(0).float(), valid)[0]
        state_diff = float((dense - independent).abs().max())
        logit_diff = float((dense_logits - independent_logits).abs().max())
        dense_prediction = int(dense_logits.argmax())
        independent_prediction = int(independent_logits.argmax())
        passed = state_diff <= args.tolerance and logit_diff <= args.tolerance and dense_prediction == independent_prediction
        rows.append({
            'id': item['id'], 'q_type': item['q_type'], 'k': k,
            'status': 'PASS' if passed else 'FAIL',
            'max_abs_diff': state_diff, 'logit_max_abs_diff': logit_diff,
            'dense_prediction': dense_prediction,
            'independent_prediction': independent_prediction,
            'prediction_identity': dense_prediction == independent_prediction,
            'resources': resource,
        })
        print(json.dumps(rows[-1]), flush=True)
    if not rows or {r['q_type'] for r in rows} != {'noul', 'score'}:
        raise ValueError('pilot requires nonempty Noul and Score rows')
    result = {
        'schema': 'krino.adapted_forward_parity_pilot/v1',
        'status': 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'FAIL',
        'implementation_sha256': matched.IMPLEMENTATION_SHA256,
        'dense_reference_sha256': sha256(CODE / 'model/evaluation/marker_local.py'),
        'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': sha256(args.checkpoint),
        'checkpoint_config': checkpoint['config'],
        'dtype': dtype,
        'precision_conversion': 'explicit post-load cast from checkpoint bf16 to float32' if args.convert_to_float32 else 'none; checkpoint dtype retained',
        'tolerance': args.tolerance,
        'plan': report,
        'role_disjointness': disjoint,
        'n_rows': len(rows),
        'rows': rows,
        'scope': 'Adapted-forward pilot only; no training, no Choice, no production admission or acceptance claim.',
    }
    out = args.outdir / 'parity.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'n_rows': len(rows), 'artifact_sha256': sha256(out)}), flush=True)
    return 0 if result['status'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
