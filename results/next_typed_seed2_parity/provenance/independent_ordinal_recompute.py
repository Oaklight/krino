#!/usr/bin/env python3
"""Independently recompute ordinal Score metrics from raw logits and plan text."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path("<PRIVATE_WORKSPACE>")
sys.path.insert(0, str(ROOT / 'code'))
from model.evaluation import output_semantics as osem
from model.scripts.train_candidate_local_matched import load_plan


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-result', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    recorded = json.loads(args.eval_result.read_text())
    predictions_path = args.eval_result.parent / 'predictions.jsonl'
    records = [json.loads(line) for line in predictions_path.read_text().splitlines() if line.strip()]
    items, report = load_plan(args.plan, args.plan_sha256, 'eval', per_type=32, subset_seed=args.seed, q_types=['score'])
    plan = {item['id']: item for item in items}
    recomputed = []
    for record in records:
        source_id = record['source_id']
        item = plan[source_id]
        # Reconstruct the exact native option order from source_indices. Native
        # Score cells retain source order; assert rather than assume it.
        indices = record['source_indices']
        if indices != list(range(len(item['texts']))):
            raise ValueError(f'non-native Score source order for {source_id}: {indices}')
        levels = osem.parse_score_levels(item['texts'])
        if record['levels'] != levels:
            raise ValueError(f'level metadata mismatch for {source_id}')
        gold_level = levels[int(record['gold'])]
        dist = osem.level_distribution(record['scores'], levels)
        dist_rev = osem.level_distribution(record['scores_rev'], levels)
        recomputed.append({
            'id': source_id,
            'rps': osem.rps_level(dist, gold_level),
            'level_mae': osem.level_mae(dist, gold_level),
            'expected_level': osem.expected_level(dist),
            'gold_level': gold_level,
            'nll_level': 0.5 * (-math.log(max(dist[gold_level], 1e-12)) - math.log(max(dist_rev[gold_level], 1e-12))),
            'brier_levels': osem.brier_categorical(dist, gold_level),
            'order_tv': 0.5 * sum(abs(a-b) for a,b in zip(dist, dist_rev)),
            'order_expected_level_shift': abs(osem.expected_level(dist) - osem.expected_level(dist_rev)),
            'top1_level': int(max(range(len(dist)), key=lambda i: dist[i]) == gold_level),
            'top1_option': int(record['scores'].index(max(record['scores'])) == int(record['gold'])),
            'top1_option_reverse': int(record['scores_rev'].index(max(record['scores_rev'])) == int(record['gold'])),
        })
    n = len(recomputed)
    if n != 32:
        raise ValueError(f'expected 32 rows, got {n}')
    def mean(field):
        return sum(row[field] for row in recomputed) / n
    metrics = {
        'n': n,
        'rps': mean('rps'),
        'level_mae': mean('level_mae'),
        'expected_level_mean': mean('expected_level'),
        'gold_level_mean': mean('gold_level'),
        'nll_level': mean('nll_level'),
        'brier_levels': mean('brier_levels'),
        'order_tv_mean': mean('order_tv'),
        'order_expected_level_shift_mean': mean('order_expected_level_shift'),
        'top1_level_acc_secondary': mean('top1_option'),
        'top1_level_acc_reverse_secondary': mean('top1_option_reverse'),
    }
    actual = recorded['metrics_by_cell']['score_native']['per_task']['score']
    comparisons = {}
    for field, value in metrics.items():
        if field == 'n':
            match = value == actual[field]
        else:
            match = math.isclose(value, actual[field], rel_tol=1e-12, abs_tol=1e-12)
        comparisons[field] = {'recomputed': value, 'recorded': actual[field], 'match': match}
        if not match:
            raise ValueError(f'metric mismatch {field}: {value} != {actual[field]}')
    result = {
        'schema': 'krino.independent_ordinal_recompute/v1',
        'status': 'PASS',
        'eval_result': str(args.eval_result),
        'eval_result_sha256': sha256(args.eval_result),
        'predictions': str(predictions_path),
        'predictions_sha256': sha256(predictions_path),
        'plan': report,
        'metrics': metrics,
        'comparisons': comparisons,
        'rows': recomputed,
        'scope': 'Independent ordinal arithmetic from raw logits and registered option text; no recorded metric used as an input.',
    }
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'n': n, 'metrics': metrics, 'artifact_sha256': sha256(args.out)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
