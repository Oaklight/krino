"""Reproducible experiment manifest.

The manifest is a pure function of the spec, the registry manifest and the code
commit: no timestamps, no host names, no absolute paths.  Two planning runs on
the same inputs give byte-identical output.  Its own hash covers everything
else, so ``decide`` can refuse a manifest that was edited by hand.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from model.evaluation.v3_batch.common import (
    SCHEMA_MANIFEST,
    V3BatchError,
    sha256_json,
)
from model.evaluation.v3_batch.design import Design, build_design
from model.evaluation.v3_batch.registry_contract import RegistryView
from model.evaluation.v3_batch.spec import ExperimentSpec, parse_spec


def derive_seed(experiment_id: str, seed: int, salt: str) -> int:
    """Deterministic 31-bit seed derived from the experiment, the replicate seed and a salt."""
    return int(sha256_json([experiment_id, seed, salt])[:8], 16) & 0x7FFFFFFF


def build_manifest(
    spec: ExperimentSpec,
    design: Design,
    registry: RegistryView | None,
    code_commit: str,
) -> dict[str, Any]:
    """Return the manifest dict, including its own ``manifest_sha256``."""
    if not code_commit:
        raise V3BatchError(
            "code_commit is required: a manifest must name the code that planned it"
        )
    runs = [
        {
            "run_id": f"{arm_id}/s{seed}",
            "arm_id": arm_id,
            "seed": seed,
            "init_seed": seed,
            "data_order_seed": derive_seed(spec.experiment_id, seed, "data_order"),
        }
        for arm_id in design.arms
        for seed in spec.seeds
    ]
    registry_block: dict[str, Any] | None = None
    if registry is not None:
        wanted = {
            spec.base_registry_batch_id,
            *(b.registry_batch_id for b in spec.batches),
        }
        registry_block = {
            "sha256": registry.sha256,
            "tokenizer": registry.tokenizer,
            "batches": {
                bid: {
                    "content_sha256": rec.content_sha256,
                    "eligible_rows": rec.eligible_rows,
                    "v2_migrated_rows": rec.v2_migrated_rows,
                    "tokens": rec.tokens,
                }
                for bid, rec in sorted(registry.batches.items())
                if bid in wanted
            },
        }
    assumptions = []
    if registry is None:
        assumptions.append(
            "unbound: no registry manifest; the tool_api batch composition assumes the "
            "recipe task mix and repeat factors are not computed"
        )
    body: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST,
        "experiment_id": spec.experiment_id,
        "code_commit": code_commit,
        "spec": spec.to_dict(),
        "spec_sha256": spec.sha256(),
        "thresholds_sha256": sha256_json(spec.to_dict()["thresholds"]),
        "registry_bound": registry is not None,
        "registry": registry_block,
        "pool": design.pool_status,
        "assumptions": assumptions,
        "candidates": list(design.candidates),
        "arms": [arm.to_dict(spec.task_mix) for arm in design.arms.values()],
        "runs": runs,
    }
    body["manifest_sha256"] = sha256_json(body)
    return body


def load_manifest(doc: Mapping[str, Any]) -> tuple[ExperimentSpec, dict[str, Any]]:
    """Verify a manifest's hashes and re-derive its arms from its spec.

    Raises:
        V3BatchError: if the manifest hash, the spec hash or the arm list
            does not reproduce, which means it was edited or planned by
            different code.
    """
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    if sha256_json(body) != doc.get("manifest_sha256"):
        raise V3BatchError("manifest_sha256 does not match the manifest content")
    spec = parse_spec(doc["spec"])
    if spec.sha256() != doc.get("spec_sha256"):
        raise V3BatchError("spec_sha256 does not match the embedded spec")
    again = build_design(spec, None)
    expected = {a.arm_id for a in again.arms.values()}
    if {a["arm_id"] for a in doc["arms"]} != expected:
        raise V3BatchError("manifest arms do not match the arms the spec produces")
    return spec, dict(doc)
