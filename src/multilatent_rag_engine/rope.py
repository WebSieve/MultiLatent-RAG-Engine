import numpy as np


class Rope:
    def __init__(self, dim: int, pos: int, base: float = 10000):
        if dim < 2 or dim % 2 != 0:
            raise ValueError(f"dim ({dim}) must be even and >= 2: RoPE works on pairs")
        self.dim = dim
        self.pos = pos
        self.base = base

        self.result = np.zeros(dim)

    @staticmethod
    def rope_freqs(dim: int, pos: int, base: float = 10000) -> tuple[np.ndarray, np.ndarray]:
        freqs = 1.0 / (base) ** (2 * (np.arange(0, dim // 2, dtype=np.float32)) / dim)
        angles = pos * freqs
        cos = np.cos(angles)
        sin = np.sin(angles)
        return (cos, sin)

    @staticmethod
    def apply_rope(x, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if len(x) != 2 * len(cos):
            raise ValueError(f"Length of x: {len(x)} and dim: {2 * len(cos)} must be same")
        even = x[0::2]
        odd = x[1::2]

        out = np.empty_like(x)
        out[0::2] = even * cos - odd * sin
        out[1::2] = even * sin + odd * cos

        return out

    @staticmethod
    def yarn_inv_freq(
        dim: int, scale: float, alpha: float, beta: float, orig_ctx: int, base: float = 10000.0
    ):
        freqs = 1.0 / (base) ** (2 * (np.arange(0, dim // 2, dtype=np.float32)) / dim)
        wavelengths = (2 * np.pi) / freqs
        rotations = orig_ctx / wavelengths
        ramp = np.clip((rotations - alpha) / (beta - alpha), 0.0, 1.0)
        inv_freq_scaled = ((1 - ramp) * (freqs / scale)) + (ramp * freqs)
        return inv_freq_scaled


if __name__ == "__main__":
    x = [1.0, 0.0, 1.0, 0.0]
    pos = 2
    rope = Rope(dim=len(x), pos=pos)
    print("x")
    print(x)
    print()

    (cos, sin) = rope.rope_freqs(dim=len(x), pos=pos)
    print("cos")
    print(cos)
    print()
    print("sin")
    print(sin)
    print()

    out = rope.apply_rope(x, cos, sin)
    print("out")
    print(out)
