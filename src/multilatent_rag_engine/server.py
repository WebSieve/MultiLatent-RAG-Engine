"""
FastAPI server around MlaEngine: /health, /generate, /cache/stats.

v1 simplifications (deliberate): one global engine
rebuilt per generate request (no concurrency story -- one request at a
time); fixed seed for determinism (testability, not a feature).
"""

import time

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from multilatent_rag_engine.config import MlaConfig
from multilatent_rag_engine.engine import MlaEngine

torch.manual_seed(0)
engine = MlaEngine(MlaConfig())


class GenerateRequest(BaseModel):
    """POST /generate body. Field() constraints reject bad input with 422
    automatically -- FastAPI validates BEFORE your handler runs."""

    prompt_ids: list[int] = Field(min_length=1)
    max_new_tokens: int = Field(ge=1, le=64)
    seed: int = 0


class GenerateResponse(BaseModel):
    completion_ids: list[int]
    cache_bytes: int
    tokens_per_s: float


class CacheStats(BaseModel):
    tokens_cached: int
    bytes_per_token: int
    mha_bytes_per_token: int
    compression_ratio: float


app = FastAPI(title="MultiLatent-RAG-Engine")


@app.get("/health")
def health() -> dict:
    """Proves the app boots. No engine touch."""
    return {"status": "ok", "model": "mla-demo"}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    """Run prefill + N decode steps on a freshly rebuilt engine."""
    global engine
    torch.manual_seed(req.seed)
    engine = MlaEngine(MlaConfig())  # fresh cache per request (see module docstring)
    try:
        engine.prefill(torch.tensor(req.prompt_ids, dtype=torch.long))
    except ValueError as e:
        raise HTTPException(422, str(e))

    t0 = time.perf_counter()
    ids = [engine.step() for _ in range(req.max_new_tokens)]
    dt = time.perf_counter() - t0

    return GenerateResponse(
        completion_ids=ids, cache_bytes=engine.cache.total_bytes(), tokens_per_s=len(ids) / dt
    )


@app.get("/cache/stats", response_model=CacheStats)
def cache_stats() -> CacheStats:
    """Live byte math from the current engine."""
    mla = engine.cache.bytes_per_token()
    mha = MlaConfig().mha_elements_per_token() * 4
    return CacheStats(
        tokens_cached=engine.cache.seq_len,
        bytes_per_token=mla,
        mha_bytes_per_token=mha,
        compression_ratio=mha / mla,
    )
