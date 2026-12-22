"""Guard wave2 provenance evidence: counts must match the artifact manifests."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROV = ROOT / "data" / "v3" / "evidence" / "wave2_source_provenance.json"
MODELS = ROOT / "results" / "v3_production" / "wave2" / "gateway_models.json"
FINAL = ROOT / "results" / "v3_production" / "wave2" / "final_manifest.json"
BATCH = ROOT / "results" / "v3_production" / "wave2" / "v3wave2_r1_batch_manifest.json"
GEN = ROOT / "results" / "v3_production" / "wave2" / "generation_summary.json"


def test_counts_and_no_promotion_match_manifests():
    prov = json.loads(PROV.read_text())
    final = json.loads(FINAL.read_text())
    batch = json.loads(BATCH.read_text())
    gen = json.loads(GEN.read_text())
    assert prov["accepted"] is False and batch["accepted"] is False
    assert prov["row_counts"]["wave2_final_rows"] == final["selected"] == 645
    assert prov["row_counts"]["integrated_train"] == batch["train"]["rows"] == 1675
    assert prov["row_counts"]["integrated_dev"] == batch["dev"]["rows"] == 68
    assert gen["prompts"] == 2400 and gen["errors_total"] == 27 and gen["error_rate"] == 0.0052
    assert gen["overall_requests_per_s"] == round(gen["requests_total"] / gen["elapsed_s_max"], 3)
    assert batch["evidence"]["protected_hits"] == 0 and batch["evidence"]["gate_result"] == "PASS"


def test_gateway_listing_covers_generators_without_terms_claim():
    prov = json.loads(PROV.read_text())
    models = json.loads(MODELS.read_text())
    ids = {m["id"] for m in models["models"]}
    assert set(prov["generators"]) <= ids
    for entry in prov["generators"].values():
        assert "no provider output terms" in entry["licence_evidence"]
    assert prov["sources"]["pkg"]["verdict"] == "unresolved"
    assert prov["sources"]["zone"]["verdict"] == "permissive_public_domain"
    assert prov["sources"]["unicode"]["verdict"] == "permissive_with_notice"
