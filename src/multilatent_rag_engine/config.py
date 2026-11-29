from dataclasses import dataclass


@dataclass
class MlaConfig:
    d_model: int = 1024
    n_heads: int = 8
    d_h: int = 128
    dh_R: int = 64
    d_c: int = 256
    dc_prime: int = 512
    n_layers: int = 4
    vocab_size: int = 512
    # c_KV: int = 512

    def __post_init__(self):
        if self.dh_R > self.d_h:
            raise ValueError(
                f"dh_R ({self.dh_R}) must be <= d_h ({self.d_h}): RoPE slice must fit inside head dim"
            )

        if self.d_c >= self.n_heads * self.d_h:
            raise ValueError(
                f"d_c ({self.d_c}) must be < n_heads * d_h ({self.n_heads * self.d_h}): "
                "compression must actually compress"
            )

    def kv_elements_per_token(self):
        return self.d_c + self.dh_R

    def mha_elements_per_token(self):
        return 2 * self.n_heads * self.d_h


@dataclass
class YarnConfig:
    scale: float = 8.0
    alpha: float = 1.0
    beta: float = 32.0
    base: float = 10000.0
    orig_ctx: int = 2048

    @property
    def new_ctx(self):
        # Extended context length: original length times the scale factor.
        return self.orig_ctx * self.scale
