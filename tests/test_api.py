from fastapi.testclient import TestClient

from multilatent_rag_engine.server import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "mla-demo"}


def test_generate():
    r = client.post("/generate", json={"prompt_ids": [1, 2, 3], "max_new_tokens": 2, "seed": 0})
    assert r.status_code == 200
    body = r.json()
    # Same seed and weight-init sequence as the engine smoke test: the
    # endpoint must reproduce the engine's exact ids.
    assert body["completion_ids"] == [200, 237]
    # 5 tokens x 4 layers x (256 + 64) elements x 4 bytes = 25600.
    assert body["cache_bytes"] == 25600
    assert body["tokens_per_s"] > 0


def test_generate_validation():
    # Field constraints reject before the handler runs.
    r = client.post("/generate", json={"prompt_ids": [], "max_new_tokens": 2})
    assert r.status_code == 422

    r = client.post("/generate", json={"prompt_ids": [1], "max_new_tokens": 0})
    assert r.status_code == 422

    # The engine's own guard surfaces as 422: token id 999 >= vocab_size 512.
    r = client.post("/generate", json={"prompt_ids": [999], "max_new_tokens": 1})
    assert r.status_code == 422


def test_cache_stats():
    client.post("/generate", json={"prompt_ids": [1, 2, 3], "max_new_tokens": 2, "seed": 0})
    r = client.get("/cache/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["tokens_cached"] == 5
    assert body["bytes_per_token"] == 1280
    assert body["mha_bytes_per_token"] == 8192
    assert abs(body["compression_ratio"] - 6.4) < 1e-9
