# 02 — Build Pipeline (how Rust becomes importable Python)

## 2.1 The full chain behind `make develop`

![build chain](rendered/build-chain.svg)

All purple: every step is the build pipeline. Green = the goal state.

Why the extract step instead of `maturin develop`?
`maturin develop`'s auto-install hangs in this environment
(verified: stalls after "Using build options…").
Build + unzip achieves the identical end state deterministically.

## 2.2 What each tool contributes

```mermaid
sequenceDiagram
    participant You
    box rgb(243,232,253) Build tools
    participant Maturin as maturin
    participant Wheel as target/wheels/*.whl
    end
    box rgb(255,243,230) Rust toolchain
    participant Cargo as cargo / rustc
    end
    box rgb(232,240,254) Python side
    participant Src as src/multilatent_rag_engine/
    participant Venv as .venv interpreter (3.12)
    end

    You->>Maturin: make develop
    Maturin->>Maturin: read pyproject [tool.maturin]<br/>(python-source=src, module=..._core)
    Maturin->>Cargo: compile crates/multilatent_core
    Cargo-->>Maturin: _core.so (cdylib, PyO3 bindings)
    Maturin->>Wheel: zip _core.so + src/*.py
    Maturin->>Src: unzip _core.so only (Makefile step)
    Maturin->>Venv: import multilatent_rag_engine._core
    Venv-->>You: "core ok"
```

## 2.3 Artifact states (mental model for debugging)

![artifact states](rendered/build-states.svg)

Green = goal states. Red = the failure state. Amber dashed = going stale.

Two classic failure signatures and their meaning:

| Symptom | State | Fix |
|---|---|---|
| `maturin: command not found` | venv not on `PATH` | use `make develop` (absolute `.venv/bin/` paths) |
| `ImportError: _core` / stale behavior | `Stale` — src `.so` older than `lib.rs` | rerun `make develop` |
| `Python 3.14 newer than PyO3 max` | wrong interpreter picked | ensure `PYO3_PYTHON=$(pwd)/.venv/bin/python` (Makefile already does this) |
