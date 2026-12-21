import asyncio
import json

from data.v3 import gen_stage as g


def _drive(gate, outcomes):
    async def go():
        for ok, lat, err in outcomes:
            await gate.acquire()
            await gate.release(ok, lat, err)
    asyncio.run(go())


def test_gate_doubles_when_healthy_up_to_cap():
    gate = g.AdaptiveGate(8, 32, window=10)
    _drive(gate, [(True, 1.0, None)] * 10)
    assert gate.limit == 16
    _drive(gate, [(True, 1.0, None)] * 20)
    assert gate.limit == 32
    _drive(gate, [(True, 1.0, None)] * 30)
    assert gate.limit == 32


def test_gate_halves_on_backpressure_and_not_below_start():
    gate = g.AdaptiveGate(8, 64, window=10)
    gate.limit = 32
    _drive(gate, [(True, 1.0, None)] * 8 + [(False, 1.0, "http_429")] * 2)
    assert gate.limit == 16
    _drive(gate, [(False, 1.0, "http_503")] * 10)
    assert gate.limit == 8
    _drive(gate, [(False, 1.0, "http_503")] * 10)
    assert gate.limit == 8


def test_gate_holds_when_latency_degrades():
    gate = g.AdaptiveGate(8, 64, window=10)
    _drive(gate, [(True, 1.0, None)] * 10)  # baseline p95 = 1.0 -> limit 16
    _drive(gate, [(True, 5.0, None)] * 10)  # 5x slower: no increase
    assert gate.limit == 16


def test_shards_partition_prompts_exactly():
    ids = [f"choice:pkg-{i:03d}" for i in range(500)]
    for n in (2, 4, 7):
        parts = [[i for i in ids if g.shard_of(i, n) == k] for k in range(n)]
        assert sorted(sum(parts, [])) == sorted(ids) and all(parts)


def test_load_calls_skips_truncated_line_and_prefers_ok(tmp_path):
    a, b = tmp_path / "calls.jsonl", tmp_path / "calls.shard1of2.jsonl"
    a.write_text(json.dumps({"key": "k1", "ok": False}) + "\n" + json.dumps({"key": "k2", "ok": True}) + '\n{"key": "k3", "ok"')
    b.write_text(json.dumps({"key": "k1", "ok": True}) + "\n")
    recs, st = g.load_calls([a, b])
    assert recs["k1"]["ok"] and recs["k2"]["ok"] and "k3" not in recs and st["skipped_unparsable"] == 1
