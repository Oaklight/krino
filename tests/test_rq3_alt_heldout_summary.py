"""Tests for the RQ3 secondary held-out summary: tag parsing and paired contrasts."""

import json

from model.scripts import rq3_alt_heldout_summary as ah
from tests.test_rq3_learning_full_summary import _arm


def test_parse_tag_handles_plain_and_ext1800():
    assert ah.parse_tag("marker_causal_frozen_head_s42") == {"tag": "marker_causal_frozen_head_s42", "readout": "marker_causal", "strategy": "frozen_head", "seed": 42, "steps": 900}
    assert ah.parse_tag("ext1800_panel2_lora_s42") == {"tag": "ext1800_panel2_lora_s42", "readout": "panel2", "strategy": "lora", "seed": 42, "steps": 1800}


def test_summarize_paired_contrast_on_same_items(tmp_path):
    _arm(tmp_path, "marker_causal_frozen_head", 42, 0.0, 0.0, 0.0)
    _arm(tmp_path, "marker_causal_lora", 42, 1.0, 0.0, 1.0)
    out = ah.summarize(tmp_path)
    assert set(out["arms"]) == {"marker_causal_frozen_head_s42", "marker_causal_lora_s42"}
    pr = out["paired"][0]
    assert pr["n"] == 3 and abs(pr["delta_acc_pp"] + 200.0 / 3) < 1e-9  # a=frozen_head, b=lora: lora is correct on choice and score, frozen_head on none
    assert out["arms"]["marker_causal_lora_s42"]["ids_identical"] is True
