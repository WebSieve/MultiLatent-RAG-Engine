# 07 — API Flow (FastAPI server + client)

## 7.1 Route map

![API routes](rendered/api-routes.svg)

Blue = routes. Thick orange = engine and cache doing the work.

## 7.2 Generate request sequence

```mermaid
sequenceDiagram
    box rgb(241,243,244) HTTP
    participant Client as EngineClient (httpx)
    participant API as FastAPI server
    end
    box rgb(232,240,254) Compute
    participant Engine as MlaEngine
    participant Cache as LatentKVCache
    end

    Client->>API: POST /generate {prompt_ids, max_new_tokens, s, temp}
    API->>Engine: prefill(prompt_ids)
    Engine->>Cache: fill T prompt rows
    loop until max tokens or stop id
        API->>Engine: step()
        Engine->>Cache: append 1 row
    end
    Engine-->>API: completion_ids + stats
    API-->>Client: {completion_ids, cache_bytes, tokens_per_s}
```

## 7.3 Cache stats sequence (your memory proof, live)

```mermaid
sequenceDiagram
    box rgb(241,243,244) HTTP
    participant Client as EngineClient
    participant API as FastAPI server
    end
    box rgb(232,240,254) Compute
    participant Cache as LatentKVCache
    end

    Client->>API: GET /cache/stats
    API->>Cache: tokens_cached, bytes_per_token
    API->>API: ratio = (2·n_h·dh) / (dc + dh_R)
    API-->>Client: {tokens_cached, bytes_per_token,<br/>mha_bytes_per_token, compression_ratio}
```

`GET /cache/stats` exposes the file-03 math at runtime:
expect `bytes_per_token/layer = 1280` demo and `ratio ≈ 6.4`.
