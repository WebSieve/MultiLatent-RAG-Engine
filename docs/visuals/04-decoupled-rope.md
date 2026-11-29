# 04 — Decoupled RoPE (the side-channel)

## 4.1 Why naive RoPE breaks under MLA

![why naive RoPE breaks](rendered/rope-why-breaks.svg)

Green = rotations survive. Red = rotations scrambled.

A learned matrix does not preserve inner products or orthogonality,
so rotating *after* up-projection no longer encodes true relative distance.

## 4.2 The fix: split each head, route position around the bottleneck

Each head's 128 dims split into content (64, from the latent) and
position (64, bypassing compression entirely):

![decoupled RoPE side-channel](rendered/rope-sidechannel.svg)

Blue = query path. Orange = key path. Purple = concat + attention.

Cached per token per layer: `c_KV [256]` + `k_R [64]` = 320 floats.
The RoPE subspace is never compressed, so relative encoding stays exact.

## 4.3 Pairwise rotation (what `apply_rope` does to 64 dims)

64 dims = 32 pairs. Pair `i` rotates by `angle[i] = pos · inv_freq[i]`:

![pairwise rotation](rendered/rope-pairwise.svg)

Single-color pipeline: input vector + angles in, rotated vector out.

Invariants your tests must assert: `pos=0` is identity,
`|x'| == |x|` (rotation preserves norm), odd `dim` raises.
