# 03 — MLA Compression Mechanism

## 3.1 Per-token projection flow (shapes = demo dims)

![MLA projection flow](rendered/mla-projection.svg)

Orange = key/value path (what the inference cache stores).
Blue = query path (saves training activation memory).

Queries are compressed too (saves **training** activation memory);
keys/values compression is what saves the **inference** KV cache.

## 3.2 What gets cached: MHA vs MLA (per token, per layer)

![MHA vs MLA cache](rendered/mla-cache-compare.svg)

Gray = standard attention. Green = MLA (6.4x smaller at demo dims).

Numerically (your verified hand computation):

| | demo (8 heads) | full V2 (128 heads) |
|---|---|---|
| MHA bytes | 8192 | 131072 |
| MLA bytes | 1280 | 2304 |
| ratio | **6.4x** | **~57x** |

Structural reason V2 wins bigger: MHA cache contains `n_h`
(`2·n_h·dh`), MLA cache doesn't (`dc + dh_R`).

## 3.3 Weight absorption (decode optimization)

Naive decode up-projects the **whole history** every step —
expensive as context grows. Absorption reorders the matmuls:

![weight absorption](rendered/mla-absorption.svg)

Gray = naive (cache-size dependent). Green = absorbed (history stays latent).

- `rc` (recompute): rebuild `W_UQ·W_UK^T` each step — more FLOPs, less bandwidth.
- `ru` (reuse): precompute once, reload each step — fewer FLOPs, more bandwidth.
- Same math, different bottleneck trade. Implement naive first; absorb later.
