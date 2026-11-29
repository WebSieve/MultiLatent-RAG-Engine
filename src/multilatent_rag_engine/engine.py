"""MlaEngine: prefill + decode-step loop over LatentKVCache.

Per-layer weights: every projection family is an nn.ModuleList indexed
by layer; each layer's cache table is written and read through its own
weights, and one step commits the SAME token to every layer.

Step structure (design decision): the layer loop only computes, cascading
the hidden state upward -- layer l+1 queries from layer l's attention
output. Sampling happens once, after the top layer, through a single
shared lm_head. Declined: per-layer lm_heads with per-layer sampling,
because they cache divergent private token streams per layer.

Remaining simplifications (deliberate): no FFN/residual yet; greedy
argmax sampling.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from multilatent_rag_engine.cache import LatentKVCache
from multilatent_rag_engine.config import MlaConfig
from multilatent_rag_engine import core_loader


def yarn_scale_factor(scale: float) -> float:
    """YaRN attention sharpening: sqrt(1/t) = 0.1*ln(s) + 1.

    s=1 -> 1.0 (no-op, unextended context). Demo s=8 -> ~1.208.
    Applied SQUARED to scores (= 1/t) because cached keys can't be
    rescaled -- scaling only q by s_f would give temperature sqrt(t).
    """
    return 0.1 * math.log(scale) + 1.0


class MlaEngine(nn.Module):
    def __init__(self, config: MlaConfig, yarn_scale: float = 8.0) -> None:
        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_c = config.d_c
        self.dh_R = config.dh_R
        self.dc_prime = config.dc_prime
        self.n_layers = config.n_layers
        self.vocab_size = config.vocab_size
        self.yarn_scale = yarn_scale

        # Query latent projection
        self.W_DQ = nn.ModuleList(
            [nn.Linear(self.d_model, self.dc_prime, bias=False) for _ in range(self.n_layers)]
        )
        # Down Projection
        self.W_DKV = nn.ModuleList(
            [nn.Linear(self.d_model, self.d_c, bias=False) for _ in range(self.n_layers)]
        )
        # Key rope projection
        self.W_KR = nn.ModuleList(
            [nn.Linear(self.d_model, self.dh_R, bias=False) for _ in range(self.n_layers)]
        )

        self.W_UQ = nn.ModuleList(
            [nn.Linear(self.dc_prime, self.dc_prime, bias=False) for _ in range(self.n_layers)]
        )
        self.W_UK = nn.ModuleList(
            [nn.Linear(self.d_c, self.dc_prime, bias=False) for _ in range(self.n_layers)]
        )
        self.W_UV = nn.ModuleList(
            [nn.Linear(self.d_c, self.dc_prime, bias=False) for _ in range(self.n_layers)]
        )
        self.W_QR = nn.ModuleList(
            [nn.Linear(self.dc_prime, self.dc_prime, bias=False) for _ in range(self.n_layers)]
        )
        self.W_O = nn.ModuleList(
            [nn.Linear(self.dc_prime, self.d_model, bias=False) for _ in range(self.n_layers)]
        )
        # One head after the top layer. Per-layer heads were declined:
        # they imply per-layer token predictions and divergent cache streams.
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        if self.dc_prime % self.n_heads != 0:
            raise ValueError(
                f"dc_prime ({self.dc_prime}) must split evenly over "
                f"n_heads ({self.n_heads}): content dim per head must be integral"
            )
        self.cache = LatentKVCache(config)
        self._h_last = None

    @torch.no_grad()
    def prefill(self, token_ids: torch.Tensor) -> None:
        if token_ids.dim() != 1 or token_ids.dtype != torch.long:
            raise ValueError(
                f"token_ids must be 1-D LongTensor, got {token_ids.dtype} {tuple(token_ids.shape)}"
            )
        if bool(((token_ids < 0) | (token_ids >= self.vocab_size)).any()):
            raise ValueError(f"token IDs must be in [0, {self.vocab_size})")

        h = self.embed(token_ids)
        # Absolute position: the index this row will occupy in the table,
        # not a local counter. A second prefill must keep counting up.
        # Snapshot before the loop: appends below mutate seq_len.
        start = self.cache.seq_len
        for layer_idx in range(self.n_layers):
            for i in range(h.shape[0]):
                pos = start + i
                c_kv = self.W_DKV[layer_idx](h[i]).detach()  # [256], cached
                k_raw = self.W_KR[layer_idx](h[i]).detach()  # [64], rotated below
                cos, sin = core_loader.rope_freqs(self.dh_R, pos, 10000.0)
                k_r = torch.as_tensor(
                    core_loader.apply_rope(k_raw, cos, sin),
                    dtype=torch.float32,
                )  # [64], cached; rotated at its absolute table index
                self.cache.append(layer_idx, c_kv, k_r)

        self._h_last = h[-1].detach()

    @torch.no_grad()
    def step(self):
        pos = self.cache.seq_len

        # Compute: cascade the hidden state through every layer. Each layer
        # attends its OWN cache table through its OWN weights; layer l+1
        # queries from layer l's attention output (FFN + residual will
        # replace this hand-off). No sampling, no caching in this loop:
        # a layer computes; a step commits.
        for layer_idx in range(self.n_layers):
            c_q = self.W_DQ[layer_idx](self._h_last)
            cos, sin = core_loader.rope_freqs(self.dh_R, pos, 10000.0)
            # apply_rope's contract is one 1-D [dh_R] slice; every head shares
            # the same (cos, sin) table because position is shared. A [8, 64]
            # tensor would rotate rows instead of pairs -- hence the loop.
            q_raw = self.W_QR[layer_idx](c_q).view(self.n_heads, self.dh_R)
            q_R = torch.stack(
                [
                    torch.as_tensor(
                        core_loader.apply_rope(q_raw[h], cos, sin),
                        dtype=torch.float32,
                    )
                    for h in range(self.n_heads)
                ]
            )
            q_C = self.W_UQ[layer_idx](c_q).view(self.n_heads, self.dc_prime // self.n_heads)
            c_hist, k_hist = self.cache.get(layer=layer_idx)
            T = c_hist.shape[0]

            # Rebuild per-head content keys/values from latents (never cached).
            K_C = self.W_UK[layer_idx](c_hist).view(T, self.n_heads, -1)  # [T, 8, 64]
            V = self.W_UV[layer_idx](c_hist).view(T, self.n_heads, -1)  # [T, 8, 64]
            # k_hist [T, 64] is the shared positional key: same for every head.

            s_f = yarn_scale_factor(self.yarn_scale)
            head_outs = []
            for h in range(self.n_heads):
                scores = (q_C[h] @ K_C[:, h].T + q_R[h] @ k_hist.T) / math.sqrt(K_C.shape[-1])
                scores = scores * s_f**2  # YaRN sharpening: exact 1/t form (cached K unscaled)
                weights = F.softmax(scores, dim=0)  # [T], over history
                head_outs.append(weights @ V[:, h])  # [64]
            out = self.W_O[layer_idx](torch.cat(head_outs))  # [512] -> [1024]
            self._h_last = out.detach()

        # Sample once, from the final hidden state.
        logits = self.lm_head(self._h_last)  # [vocab]
        next_id = int(torch.argmax(logits))

        # Commit once: the SAME token, one row per layer, through each
        # layer's own projections. All four tables describe one stream.
        h_next = self.embed(torch.tensor(next_id))
        for layer_idx in range(self.n_layers):
            c_kv = self.W_DKV[layer_idx](h_next).detach()
            k_raw = self.W_KR[layer_idx](h_next).detach()
            cos_n, sin_n = core_loader.rope_freqs(self.dh_R, pos, 10000.0)
            k_r = torch.as_tensor(
                core_loader.apply_rope(k_raw, cos_n, sin_n),
                dtype=torch.float32,
            )
            self.cache.append(layer_idx, c_kv, k_r)

        return next_id


if __name__ == "__main__":
    torch.manual_seed(0)
    cnfg = MlaConfig(
        d_model=1024,
        n_heads=8,
        d_h=128,
        dh_R=64,
        d_c=256,
        dc_prime=512,
        n_layers=4,
        vocab_size=512,
    )

    engineA = MlaEngine(config=cnfg)
    engineB = MlaEngine(config=cnfg)

    # ------ engineA ----------
    engineA.prefill(torch.tensor([1, 2], dtype=torch.long))
    engineA.prefill(torch.tensor([3], dtype=torch.long))
    # ------ engineA ----------

    # ------ engineB ----------
    engineB.prefill(torch.tensor([1, 2, 3], dtype=torch.long))
    # ------ engineB ----------

    for layer in range(MlaConfig.n_layers):
        (c1, k_r1) = engineA.cache.get(layer)
        (c2, k_r2) = engineB.cache.get(layer)

        print(f"engineA | _k_r[{layer}] : shape: {k_r1.shape}")
        print(f"engineB | _k_r[{layer}] : shape: {k_r1.shape}")
        print("=" * 100)

        print(f"torch.allclose(k_r1, k_r2, atol=1e-5) : {torch.allclose(k_r1, k_r2, atol=1e-5)}")

        print("=" * 100)
