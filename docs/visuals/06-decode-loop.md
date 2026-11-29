# 06 — Decode Loop (prefill + autoregressive steps)

## 6.1 Prefill: ingest the whole prompt at once

```mermaid
sequenceDiagram
    box rgb(232,240,254) Python
    participant Driver as engine.prefill(prompt_ids)
    participant Cache as LatentKVCache
    end
    box rgb(255,243,230) Rust
    participant Rust as _core (Rust)
    end

    loop for each prompt token t at position p
        Driver->>Rust: down_project(h_t) → c_KV [256]
        Driver->>Rust: W_KR path + apply_rope(p) → k_R [64]
        Driver->>Cache: append(c_KV, k_R)
    end
    Cache-->>Driver: cache holds T rows<br/>[T x 256] + [T x 64]
```

Prefill is parallel-friendly (all prompt tokens known upfront);
decode below is strictly sequential.

## 6.2 One decode step (repeated until stop)

```mermaid
sequenceDiagram
    box rgb(232,240,254) Python
    participant Step as engine.step()
    participant Cache as LatentKVCache
    participant Sample as sampler (Python)
    end
    box rgb(255,243,230) Rust
    participant Rust as _core (Rust)
    end

    Step->>Rust: down_project(h_new) → c_KV [256]
    Step->>Rust: decoupled q_R + apply_rope(pos=T) → q_R
    Step->>Rust: up-project q_C from c_Q
    Step->>Cache: read history (c_KV [T x 256], k_R [T x 64])
    Cache-->>Step: history views (no copy ideally)
    Step->>Rust: sdpa_decode_step(q, K_hist, V_hist) → logits
    Rust-->>Step: logits [vocab]
    Step->>Sample: temperature + top-p → next token id
    Sample-->>Step: token id
    Step->>Cache: append new (c_KV, k_R)
    Step-->>Step: T += 1, repeat or stop
```

Boundary discipline in action: per step, Python makes ~4 big Rust calls
and 1 cache append. Sampling stays Python (trivial cost, easy to tweak).

## 6.3 Cache growth vs MHA (per layer, fp32)

![cache growth](rendered/decode-growth.svg)

Gray = context size. Green = resulting footprints (MLA vs MHA).

Formula per layer: `T · (dc + dh_R) · 4` vs `T · 2·n_h·dh · 4`.
Multiply by `n_layers = 4` for the engine total — this is exactly what
`scripts/verify_memory.py` asserts.

## 6.4 Trace: generating token #4 with 3 tokens cached (demo dims)

Read top to bottom — one full decode step, shapes on every arrow:

![token trace](rendered/token-trace.svg)

Green = the cached tables (the only state that persists). Gray dashed =
`c_Q` discarded — queries die with the step that made them. Thick orange =
the hot path (compress → rebuild → attend). The shared `k_R` key feeds
every head: one positional key, eight positional queries.
