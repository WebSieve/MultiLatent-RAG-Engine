# 01 — System Architecture

## 1.1 Language boundary: who does what

![language boundary](rendered/arch-language-boundary.svg)

Blue = Python-internal links. Thick orange = the language boundary
(the only place data crosses Rust/Python). Green dashed = test parity.

Rule of the boundary: **few big calls, not many tiny ones.**
Each crossing converts/validates arrays, so call with whole matrices
("project this `[T, d]` block"), never per-float.

## 1.2 Repository map (what lives where)

![repository map](rendered/arch-repo-map.svg)

Gray = containment (what lives in the repo). Purple = build outputs.

## 1.3 Module dependency graph (import direction)

![module dependencies](rendered/arch-module-deps.svg)

Blue = imports. Thick orange = compiled-module import. Gray dashed = HTTP.

Acyclic by design: `config.py` and `rope.py` import nothing from the
package, so they are unit-testable first. `engine.py` sits at the center
and is written last among the core modules.
