# Visual Guide — MultiLatent-RAG-Engine

Diagrams of the project's **structure, functions, and working mechanisms**.
Read in numeric order. Every diagram uses demo dims
(`d_model=1024, n_heads=8, dh=128, dc=256, dc_prime=512, dh_R=64`)
unless marked "V2".

## Format

Two rendering engines, each where it's strongest (sources in `diagrams/`,
viewable images in `rendered/` — open any `.svg` directly, no tooling):

- **Graphviz DOT** (`.dot`, 17 diagrams): all flowcharts and the state
  machine. Orthogonal routing keeps every line traceable; requires the
  `dot` binary (`sudo pacman -S graphviz`).
- **Mermaid** (`.mmd`, 5 sequence diagrams): lifelines can't be expressed
  in Graphviz, so sequences stay Mermaid with colored actor boxes. They
  render natively on GitHub and in the guides.
- **Re-render everything:** `.venv/bin/python docs/visuals/render_diagrams.py`
  (single diagram: append its name). Output SVGs use native text only —
  they display in every image viewer.

## Color language (applies across all diagrams)

| Color | Meaning | Example |
|---|---|---|
| Blue `#1A73E8` | Python structure / imports / queries | `config.py`, query path |
| Orange `#E87500`, thick | Hot compute / runtime data path | `_core` calls, KV path |
| Purple `#9334E6` | Build artifacts / assembly | wheel, concat, temperature |
| Green `#188038`, dashed | Verification / parity / good path | tests, absorbed decode |
| Red `#D93025`, thick | Broken / error path | naive RoPE, rustc error |
| Gray `#5F6368` | Neutral / secondary | repo root, HTTP |

## Map

| File | What it shows | Read when… |
|---|---|---|
| `01-system-architecture.md` | Repo tree, language boundary, module dependencies | …you want the big picture |
| `02-build-pipeline.md` | `lib.rs` → wheel → `_core.so` → `import` flow | …`make develop` confuses you |
| `03-mla-compression.md` | Down/up-projection shapes, cache math, weight absorption | …before writing `cache.py` / `lib.rs` projections |
| `04-decoupled-rope.md` | Head split, why naive RoPE breaks, side-channel flow | …before writing `rope.py` / RoPE in Rust |
| `05-yarn-scaling.md` | Ramp zones, frequency treatment, temperature | …before writing `yarn_inv_freq` |
| `06-decode-loop.md` | Prefill + autoregressive step sequences, cache growth | …before writing `engine.py` |
| `07-api-flow.md` | FastAPI routes + client sequences | …before writing `server.py` / `client.py` |
| `08-project-map.md` | Whole project on one page (SVG) | …you want the single overall map |

## Symbol legend (used in every file)

- `n_h` — attention heads (8 demo / 128 V2)
- `dh` — dims per head (128)
- `dc` — KV latent width (256 demo / 512 V2)
- `dc_prime` — query latent width (512 demo)
- `dh_R` — decoupled RoPE dims per head (64)
- `c_KV` — cached compressed latent, shape `[T, dc]`
- `k_R` — cached RoPE side-channel key, shape `[T, dh_R]`

> Note: these docs explain mechanisms only — shapes, flows, and contracts.
> No implementation code lives here.
