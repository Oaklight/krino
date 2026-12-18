"""V3 incremental fixed-budget batch evaluation framework.

Torch-free and standard-library only.  The package turns one experiment spec
into a reproducible manifest of training arms (baseline B0, single-purpose
batches B1-B4, combined B5, replacement and expansion variants, matched-compute
controls), ingests per-item results, and issues a Promote, Investigate or
Reject decision per candidate arm with configurable thresholds.  Official
heldout and test data never enter this package: every ingest path fails closed
on anything that is not a development split.

See ``model/docs/v3-batch-evaluation.md``.
"""
