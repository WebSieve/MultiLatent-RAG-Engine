# 05 — YaRN NTK-by-Parts Scaling

Extends trained context `L = 2048` to `L' = s·L` (demo `s = 8` → 16384)
**without** retraining, by treating each RoPE frequency according to
how many full rotations it makes inside the original context.

## 5.1 Per-dimension quantities (for `dh_R = 64` → 32 pairs)

![YaRN per-dimension pipeline](rendered/yarn-pipeline.svg)

Single-color pipeline: each stage feeds the next, left to right.

## 5.2 The three zones (defaults `alpha=1, beta=32`)

![YaRN frequency zones](rendered/yarn-zones.svg)

Blue = interpolate fully. Purple = blend. Green = leave alone.

Why: high frequencies carry local order (destroying them breaks fluency);
low frequencies never saw a full rotation in training, so stretching them
by `s` keeps every distance in-distribution. The ramp blends between the
two regimes instead of NTK-aware's one-size base change.

## 5.3 Contract checklist for `yarn_inv_freq`

| Input | Expected behavior |
|---|---|
| `scale = 1` | output ≡ unscaled `theta_d` (exact no-op) |
| `scale = 8`, first entries (high freq) | ≈ unscaled |
| `scale = 8`, last entries (low freq) | ≈ `theta_d / 8` |
| any `scale` | all positive, monotonically decreasing in `d` |

## 5.4 Temperature (attention rescaling)

YaRN also sharpens attention to counteract the entropy growth of longer
contexts. One-line helper, used later by `engine.py` (not by the rotation):

![YaRN temperature](rendered/yarn-temperature.svg)

Single value flowing left to right; `engine.py` applies it, not `rope.py`.

Demo `s = 8`: `0.1·ln(8) + 1 ≈ 1.208`.
