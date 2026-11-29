"""Client tests: the EngineClient wrapper against the ASGI app, in process.

No live server, no port: TestClient (an httpx.Client subclass that bridges
sync calls into the app's event loop) is swapped in as the transport, so the
wrapper's own code runs unchanged. Fast, deterministic, CI-friendly.
"""

import pytest
from fastapi.testclient import TestClient

from multilatent_rag_engine.client import EngineClient, EngineClientError
from multilatent_rag_engine.server import app


def make_client() -> EngineClient:
    c = EngineClient(base_url="http://testserver")
    # Swap the transport: same wrapper code, no socket.
    c._http = TestClient(app)
    return c


def test_health():
    c = make_client()
    assert c.health() == {"status": "ok", "model": "mla-demo"}


def test_generate_round_trip():
    c = make_client()
    body = c.generate([1, 2, 3], 2, 0)
    assert body["completion_ids"] == [200, 237]
    assert body["cache_bytes"] == 25600


def test_generate_rejection_field_constraint():
    c = make_client()
    with pytest.raises(EngineClientError) as ei:
        c.generate([], 2, 0)
    # List-shaped detail must surface as words naming the field.
    assert "prompt_ids" in str(ei.value)


def test_generate_rejection_engine_guard():
    c = make_client()
    with pytest.raises(EngineClientError) as ei:
        c.generate([999], 1, 0)
    assert "token IDs" in str(ei.value)


def test_cache_stats():
    c = make_client()
    c.generate([1, 2, 3], 2, 0)
    stats = c.cache_stats()
    assert stats["tokens_cached"] == 5
    assert abs(stats["compression_ratio"] - 6.4) < 1e-9
