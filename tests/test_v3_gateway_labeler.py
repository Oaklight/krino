import json
import pytest
from data.v3 import gateway, teacher_label as tl
from probing.scripts.jev_client import RawResponse


def test_transport_rejects_non_loopback_and_wrong_host():
    with pytest.raises(gateway.TunnelConfigError):
        gateway.TunnelTransport(tunnel=("146.139.125.24", 443))
    t = gateway.TunnelTransport()
    with pytest.raises(gateway.TunnelConfigError):
        t.post("https://api.typesafe.ai/v1/systemone", {}, b"", 1)


def test_transport_verifies_tls():
    t = gateway.TunnelTransport()
    assert t.context.check_hostname and t.context.verify_mode.name == "CERT_REQUIRED"


class FakeClient:
    def __init__(self, status=200, model="drex-v2.0", body=None):
        self.status, self.model, self.body, self.calls = status, model, body, 0

    def ask_raw(self, state, questions, model):
        self.calls += 1
        if self.status != 200:
            return RawResponse(self.status, {}, b'{"error":"insufficient credit"}', 0, 0)
        ans = {"type": "noul", "noul": True, "confidence": 0.9, "probabilities": {"true": 0.9, "false": 0.1}}
        return RawResponse(200, {}, json.dumps({"model": self.model, "usage": {"input_tokens": 5, "output_tokens": 3},
                                                "answers": {"q": ans}}).encode(), 0, 0)


ROW = lambda i: {"id": f"r{i}", "state": "s", "question": {"type": "noul", "instructions": "x"}}


def test_402_is_terminal_and_not_retried(tmp_path):
    c = FakeClient(status=402)
    rep = tl.run([ROW(i) for i in range(20)], ["jev"], tmp_path / "l.jsonl", c, workers=1)
    assert rep["dead_providers"]["jev"].startswith("terminal HTTP 402")
    assert c.calls == 1 and rep["skipped_after_breaker"]["jev"] == 19


def test_resume_is_idempotent_and_identity_checked(tmp_path):
    led = tmp_path / "l.jsonl"
    rows = [ROW(i) for i in range(3)]
    tl.run(rows, ["free"], led, FakeClient(), workers=1)
    c2 = FakeClient()
    tl.run(rows, ["free"], led, c2, workers=1)
    assert c2.calls == 0
    bad = tmp_path / "b.jsonl"
    tl.run(rows[:1], ["commercial"], bad, FakeClient(model="drex-v2.0"), workers=1)
    assert "identity drift" in json.loads(bad.read_text().splitlines()[0])["error"]
    assert tl.load_done(bad) == set()
