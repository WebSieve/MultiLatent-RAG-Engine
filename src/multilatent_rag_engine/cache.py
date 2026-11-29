# Latent KV cache: per-layer growing tables of compressed latents.
#
# One decode step appends exactly one row per table per layer; attention
# reads the stacked tables back. Only c_KV [d_c] and k_R [dh_R] persist --
# everything else (queries, rebuilt keys/values) is transient.


import torch

from multilatent_rag_engine.config import MlaConfig

DTYPE = torch.float32
DEVICE = torch.device("cpu")


class LatentKVCache:
    def __init__(self, config: MlaConfig):
        self.d_c = config.d_c
        self.dh_R = config.dh_R
        self.n_layers = config.n_layers
        self._c = [
            torch.empty((0, self.d_c), dtype=DTYPE, device=DEVICE) for _ in range(self.n_layers)
        ]
        self._k_r = [
            torch.empty((0, self.dh_R), dtype=DTYPE, device=DEVICE) for _ in range(self.n_layers)
        ]

    def append(self, layer: int, c_kv: torch.Tensor, k_r: torch.Tensor) -> None:
        c_kv = c_kv.to(dtype=DTYPE, device=DEVICE)
        k_r = k_r.to(dtype=DTYPE, device=DEVICE)
        if c_kv.dim() != 1 or c_kv.shape[0] != self.d_c:
            raise ValueError(f"c_kv must be 1-D [d_c={self.d_c}], got shape {tuple(c_kv.shape)}")
        if k_r.dim() != 1 or k_r.shape[0] != self.dh_R:
            raise ValueError(f"k_r must be 1-D [dh_R={self.dh_R}], got shape {tuple(k_r.shape)}")
        self._c[layer] = torch.cat([self._c[layer], c_kv.unsqueeze(0)], dim=0)
        self._k_r[layer] = torch.cat([self._k_r[layer], k_r.unsqueeze(0)], dim=0)

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (self._c[layer], self._k_r[layer])

    @property
    def seq_len(self) -> int:
        t = self._c[0].shape[0]
        assert all(tab.shape[0] == t for tab in self._c), "c tables out of lockstep"
        assert all(tab.shape[0] == t for tab in self._k_r), "k_r tables out of lockstep"
        return t

    def bytes_per_token(self) -> int:
        return (self.d_c + self.dh_R) * 4

    def total_bytes(self) -> int:
        return self.seq_len * self.n_layers * self.bytes_per_token()

    def evict(self, keep_last_n: int) -> None:
        for layer in range(self.n_layers):
            self._c[layer] = self._c[layer][-keep_last_n:]
            self._k_r[layer] = self._k_r[layer][-keep_last_n:]
