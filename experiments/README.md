# Experiments index (modular, conservative)

This directory is the machine-readable and human index over Krino's experiment record. It is
deliberately an index layer: the 2026-12-21 repository audit found that moving `model/`,
`data/`, `probing/`, `results/`, `research/` or `model/experiments/` would break imports, CI
paths, committed hashes and report links. No code or artifact path was moved.

## Layout rules

| layer | where | what stays there |
|---|---|---|
| code | `model/`, `data/`, `probing/`, `scripts/`, `_vendor/`, `krino/` | importable packages, trainers, evaluators, data pipeline |
| experiment artifacts | `results/`, `model/experiments/` | JSON/JSONL result files and per-item logs; provenance blocks redacted by `scripts/redact_provenance.py` |
| reports | `research/`, `paper/` | numbered research notes and the paper evidence index (`paper/evidence-index.md`) |
| tests and CI | `tests/`, `.github/workflows/` | offline tests, py_compile lane, torch lane, build-web; no path migration needed |
| independent archival data | branch `archive/experiments-2026-12-20` | unmerged historical branch tips, reachable by merge commits; manifest `research/80-experiment-archive-manifest-2026-12-20.md` on that branch |

`experiments/manifest.json` lists every experiment family with its status, report paths, artifact
paths and archive refs. `tests/test_experiment_index.py` fails if a listed path disappears or an
archive ref has no `branch@sha` form. New experiments add one family entry here and one report
under `research/`; code and artifact roots stay stable.
