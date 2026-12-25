"""Offline tests for deterministic seed indexing and provider circuit breaking."""

import json
import pytest

from data.v3.seeds.index import SeedIndex, identity
from data.v3.seeds.router import ProviderRouter
from tests.test_v3_seeds import _seeds


def test_seed_index_fresh_and_idempotent_usage(tmp_path):
    seeds = _seeds()
    index = SeedIndex(tmp_path)
    catalog = index.load_catalog([_write_seeds(tmp_path, seeds)])
    index.save_catalog(catalog)
    assert len(index.fresh(catalog)) == len(seeds)
    first = seeds[:3]
    state = index.mark_used("D001", first)
    assert state["added"] == 3
    assert len(index.fresh(catalog)) == len(seeds) - 3
    # Replaying the same batch does not duplicate usage entries or fail spuriously.
    replay = index.mark_used("D001", first)
    assert replay["added"] == 0
    with pytest.raises(ValueError, match="already used"):
        index.mark_used("D002", first)
    assert len(index.fresh(catalog)) == len(seeds) - 3


def test_seed_index_rejects_conflicting_identity(tmp_path):
    seeds = _seeds()
    path = _write_seeds(tmp_path, seeds)
    changed = dict(seeds[0], attrs=dict(seeds[0]["attrs"], capital="Conflicting"))
    changed["record_sha256"] = "0" * 64
    path.write_text(path.read_text() + json.dumps(changed) + "\n")
    index = SeedIndex(tmp_path)
    with pytest.raises(Exception):
        index.load_catalog([path])


def _write_seeds(tmp_path, seeds):
    path = tmp_path / "seeds.jsonl"
    path.write_text("".join(json.dumps(seed) + "\n" for seed in seeds))
    return path


class Clock:
    def __init__(self): self.now = 1000.0
    def __call__(self): return self.now


def test_router_excludes_deepseek_and_rotates_authorized_models(tmp_path):
    with pytest.raises(ValueError, match="DeepSeek"):
        ProviderRouter(tmp_path/"state.json", ["deepseek-v4.1-flash", "ergo"])
    clock = Clock()
    router = ProviderRouter(tmp_path/"state.json", ["ergo", "nemo"+"chonk-nano"], clock=clock)
    assert router.choose(0) == "ergo"
    assert router.choose(1) == "nemo"+"chonk-nano"
    assert router.choose(2) == "ergo"


def test_router_circuit_opens_and_recovers_after_cooldown(tmp_path):
    clock = Clock()
    router = ProviderRouter(tmp_path/"state.json", ["ergo", "nemo"+"chonk-nano"],
                            failure_threshold=2, cooldown_s=60, clock=clock)
    router.record("ergo", "http_503")
    router.record("ergo", "http_503")
    assert router.choose(0) == "nemo"+"chonk-nano"
    assert router.choose(1) == "nemo"+"chonk-nano"
    router.record("nemo"+"chonk-nano", "http_503")
    router.record("nemo"+"chonk-nano", "http_503")
    with pytest.raises(RuntimeError, match="circuit-open"):
        router.choose(0)
    clock.now += 61
    assert router.choose(0) == "ergo"
    router.record("ergo", "ok")
    state = json.loads((tmp_path/"state.json").read_text())
    assert state["models"]["ergo"]["consecutive_failures"] == 0


def test_router_state_survives_restart(tmp_path):
    path = tmp_path/"state.json"
    first = ProviderRouter(path, ["ergo"], failure_threshold=1, cooldown_s=60, clock=Clock())
    first.record("ergo", "network")
    second = ProviderRouter(path, ["ergo", "nemo"+"chonk-nano"], failure_threshold=1, cooldown_s=60, clock=Clock())
    assert second.choose(0) == "nemo"+"chonk-nano"
