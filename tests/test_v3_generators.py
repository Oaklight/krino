import pytest
from data.v3 import generators as g


def test_active_is_five_without_inkling():
    assert g.ACTIVE == ("inkling-2-small", "ergo", "muse-spark-open", "nemochonk-flash", "nemochonk-nano", "beam-1.0")


def test_inkling_disabled_as_unavailable_not_quality():
    with pytest.raises(g.GeneratorNotAllowed, match="521"):
        g.require_active_generator("inkling")
    rec = g.availability_record("inkling")
    assert rec["availability"] == "unavailable" and rec["quality_verdict"].startswith("not_assessed")


@pytest.mark.parametrize("m", ["gpt-5.6-luna", "openai/gpt-4o", "Qwen3.8-27B", "Qwen/Qwen3.8-27B", "unknown"])
def test_forbidden_and_unknown(m):
    with pytest.raises(g.GeneratorNotAllowed):
        g.require_active_generator(m)


def test_directive_spelling_not_silently_mapped():
    with pytest.raises(g.GeneratorNotAllowed, match="nemochonk-flash"):
        g.require_active_generator("nemohonk-flash")


@pytest.mark.parametrize("m", g.ACTIVE)
def test_active_pass(m):
    assert g.require_active_generator(m) == m
