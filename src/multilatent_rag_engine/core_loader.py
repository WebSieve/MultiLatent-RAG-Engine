import numpy as np

try:
    import multilatent_rag_engine._core as core
except ImportError as e:
    raise ImportError(
        f"multilatent_rag_engine._core failed to import: {e}. "
        "Run `make develop` to build the extension."
    ) from e


def rope_freqs(dim: int, pos: int, base: float = 10000.0):
    return core.rope_freqs(dim, base, pos)


def apply_rope(x, cos, sin):
    """Rotate pairs of x by (cos, sin). Accepts a torch tensor, numpy array,
    or list; the Rust side requires a float32 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().numpy()
    x = np.asarray(x, dtype=np.float32)
    return core.apply_rope(x, cos, sin)


def yarn_inv_freq(
    dim: int, scale: float, alpha: float, beta: float, orig_ctx: int, base: float = 10000.0
):
    return core.yarn_inv_freq(
        dim,
        base,
        scale,
        alpha,
        beta,
        orig_ctx,
    )
