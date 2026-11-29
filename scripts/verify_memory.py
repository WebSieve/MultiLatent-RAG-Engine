"""One-command memory proof. Run via `make bench` or directly."""

import torch

from multilatent_rag_engine.bench.memory_bench import report
from multilatent_rag_engine.config import MlaConfig

report(
    torch.tensor([1, 2, 3], dtype=torch.long),
    MlaConfig(),
    MlaConfig(n_heads=128, d_h=128, dh_R=64, d_c=512),
)
