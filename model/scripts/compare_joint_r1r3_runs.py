"""Paired per-arm comparison of two run roots scored on the same eval rows.

    python -m model.scripts.compare_joint_r1r3_runs ROOT_A ROOT_B [WHITELIST SHA256 SET]

Prints, for every arm present in both roots, accuracy(A) - accuracy(B) with a bootstrap
CI over eval items (training-seed variance is not covered), and the argmax flip rates
under reversed candidates. With a second whitelist the same is repeated on its subset.
"""

from __future__ import annotations

import sys

from model.scripts.summarize_joint_r1r3 import load_predictions, load_results, paired_accuracy_diff


def compare(root_a: str, root_b: str, subset_ids: frozenset | None = None) -> list[dict]:
    ra, rb = load_results(root_a), load_results(root_b)
    rows = []
    for arm in sorted(set(ra) & set(rb)):
        pa, pb = load_predictions(root_a, arm), load_predictions(root_b, arm)
        if subset_ids is not None:
            pa = [r for r in pa if r["id"] in subset_ids]
            pb = [r for r in pb if r["id"] in subset_ids]
        p = paired_accuracy_diff(pa, pb)
        p.update(
            arm=arm,
            flip_a=ra[arm]["metrics"]["order"]["reversed"]["argmax_flip_rate"],
            flip_b=rb[arm]["metrics"]["order"]["reversed"]["argmax_flip_rate"],
            order_avg_a=ra[arm]["metrics"]["order_averaged_accuracy"],
            order_avg_b=rb[arm]["metrics"]["order_averaged_accuracy"],
        )
        rows.append(p)
    return rows


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 5):
        print(__doc__, file=sys.stderr)
        return 2
    subset = None
    if len(argv) == 5:
        from data.decision_v1_split import load_clean_whitelist

        subset = load_clean_whitelist(argv[2], set_name=argv[4], expect_sha256=argv[3]).ids
    for p in compare(argv[0], argv[1], subset):
        print(
            f"{p['arm']:<6} A-B {p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] n={p['n']}  "
            f"flip(rev) {p['flip_a']:.3f} vs {p['flip_b']:.3f}  order-avg acc {p['order_avg_a']:.4f} vs {p['order_avg_b']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
