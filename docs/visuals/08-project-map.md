# 08 — Overall Project Map

The whole project on one page: every file, every dependency, and every
build artifact. Rendered from Graphviz (`diagrams/project-map.dot`) —
chosen over Mermaid here because this 22-node / 20-edge graph needs
orthogonal edge routing: every line is axis-aligned, individually
traceable, and never passes through a box it doesn't connect to.

![project map](rendered/project-map.svg)

## How to read it

Bands flow top to bottom, following the life of a token.
Every arrow means **"depends on / feeds into"**:

1. **Toolchain configs** (guide-owned) — declare the build.
2. **Build chain** — `lib.rs` compiles into the wheel, which unpacks
   `_core.so` into the Python package.
3. **Python package** (one wide band) — orchestration. Note `_core.so` sits here too: it lives in
   `src/multilatent_rag_engine/`, and `engine.py` calls into it
   (thick orange line).
4. **Verification** — tests + benchmark script (green dashed
   lines). These read as "verified by": e.g. `rope.py` is verified by
   `test_mla_math.py`. The single long line, `lib.rs → test_mla_math.py`,
   is the parity test coupling the Rust and Python sides.
5. **Learning aids** — this docs tree.

Key paths to trace with your finger:

- Build: `lib.rs` → `*.whl` → `_core.so` → `core_loader.py` → `engine.py`
- Runtime: `engine.py` → `_core.so` (big matmuls) → `cache.py` (append)
- Proof: `verify_memory.py` → `engine.py` + `cache.py` → prints `6.4x`

## Sources and re-rendering

- Source: `diagrams/project-map.dot` (plain text, edit it as the
  project grows). Layout tricks used: one `rank=same` per band,
  invisible edges pinning band order and left-right node order, and
  `splines=ortho` for the routing. Requires the graphviz `dot` binary
  (`sudo pacman -S graphviz`).
- Render: `dot -Tsvg diagrams/project-map.dot -o rendered/project-map.svg`,
  or `.venv/bin/python docs/visuals/render_diagrams.py project-map`.
