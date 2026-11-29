from typing import Optional
import torch

from multilatent_rag_engine.config import MlaConfig
from multilatent_rag_engine.engine import MlaEngine


def paper_mha_bytes(config: MlaConfig) -> int:
    return config.mha_elements_per_token() * 4  # elements x 4 = fp32 bytes


def paper_mla_bytes(config: MlaConfig) -> int:
    return config.kv_elements_per_token() * 4


def paper_ratio(config: MlaConfig) -> float:
    return paper_mha_bytes(config) / paper_mla_bytes(config)


def measure_engine(
    token_ids: torch.Tensor, config: MlaConfig, seed: int
) -> Optional[tuple[int, int, torch.Tensor]]:
    if token_ids.dtype != torch.long:
        print(f"Required : torch.long | got {token_ids.dtype}")
        return

    torch.manual_seed(seed)
    engine = MlaEngine(config)
    engine.prefill(token_ids=token_ids)
    bytes_per_token = engine.cache.bytes_per_token()
    total_bytes = engine.cache.total_bytes()
    return (bytes_per_token, total_bytes, token_ids)


def report(token_ids: torch.Tensor, config1: MlaConfig, config2: MlaConfig) -> None:
    result = measure_engine(token_ids, config1, 0)
    if result is None:
        print("Failed to report: pass the correct values")
        return

    (measured_bpt, measured_tb, t_ids) = result
    computed_mla_bytes_total = paper_mla_bytes(config=config1) * len(token_ids) * config1.n_layers
    print("=" * 100)
    print(
        f"Measured MLA total bytes : {measured_tb} | Computed MLA total bytes : {computed_mla_bytes_total} | match -> {measured_tb == computed_mla_bytes_total}"
    )
    print("=" * 100)
    print(f"Ratio : {paper_ratio(config1)}")
    print("=" * 100)

    print(
        f"V2 Computed : MLA {config2.kv_elements_per_token()} vs MHA {config2.mha_elements_per_token()} elements/token/layer -> {config2.mha_elements_per_token() / config2.kv_elements_per_token():.1f}x"
    )


if __name__ == "__main__":
    token_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    report(token_ids, MlaConfig(), MlaConfig(n_heads=128, d_h=128, dh_R=64, d_c=512))
