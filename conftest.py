"""Make the repository root importable when pytest is invoked as ``pytest tests/``.

With the default import mode pytest prepends the test file's directory
(``tests/``), not the rootdir, so ``scripts/`` and ``_vendor/`` resolve only
when something else happens to add the root. CI runs ``pytest tests/``, which
is why a test importing ``scripts.make_eval_variants`` failed there while
passing locally under ``python -m pytest`` (that form adds the cwd).
"""

import os
import sys
from pathlib import Path

# Test-only deterministic HMAC key for sealed calibration artifacts.  Operators
# must set their own secret in KRINO_CALIBRATION_PROVENANCE_KEY; never reuse
# this placeholder outside the test suite.
os.environ.setdefault(
    "KRINO_CALIBRATION_PROVENANCE_KEY",
    "krino-test-only-calibration-provenance-key-0123456789abcdef",
)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest

@pytest.fixture(autouse=True)
def _isolate_production_limiter_env(monkeypatch):
    """Prevent one offline fake test from changing later real-client behavior."""
    monkeypatch.delenv("KRINO_OFFLINE_FAKE_TRANSPORT", raising=False)
    monkeypatch.delenv("KRINO_SHARED_RATE_FILE", raising=False)
    monkeypatch.delenv("KRINO_RESERVATION_LEDGER", raising=False)
