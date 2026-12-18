"""Position-prior control: the accuracy of a rule that ignores the content.

For each (corpus type, candidate count capped at 6) the rule predicts the candidate
position that is most often gold in the *training* pool. Any arm whose accuracy is not
clearly above this is mostly reading position, not the item. Torch-free.

    python -m model.scripts.position_prior_baseline TRAIN.jsonl TRAIN_SHA EVAL.jsonl EVAL_SHA [PREDICTIONS.jsonl]

With a predictions file (one arm's ``eval_predictions.jsonl``) only the rows that arm
scored are used, so the control is computed on the same population.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

from data.decision_v1_split import gold_index, load_items_pinned


def _key(item) -> tuple[str, int]:
    return str(item.metadata.get("corpus_type", "all")), min(len(item.candidates), 6)


def position_prior_accuracy(train, evals) -> dict:
    counts: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for it in train:
        counts[_key(it)][gold_index(it)] += 1
    best = {k: c.most_common(1)[0][0] for k, c in counts.items()}
    out: dict[str, dict] = {}
    for name, sub in (
        ("all", evals),
        *((t, [i for i in evals if _key(i)[0] == t]) for t in sorted({_key(i)[0] for i in evals})),
    ):
        if sub:
            ok = sum(best.get(_key(i), 0) == gold_index(i) for i in sub)
            out[name] = {"n": len(sub), "accuracy": ok / len(sub)}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 2
    train, _ = load_items_pinned(argv[0], argv[1])
    evals, _ = load_items_pinned(argv[2], argv[3])
    if len(argv) == 5:
        with open(argv[4]) as f:
            scored = {json.loads(line)["id"] for line in f}
        evals = [i for i in evals if i.id in scored]
    print(json.dumps(position_prior_accuracy(train, evals), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
