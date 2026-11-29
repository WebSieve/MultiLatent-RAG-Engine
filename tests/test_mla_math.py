import numpy as np
import pytest
import torch
from multilatent_rag_engine.rope import Rope
import multilatent_rag_engine.engine as engine
import multilatent_rag_engine.config as config
import multilatent_rag_engine.cache as cache
import multilatent_rag_engine._core as _core


def test_rope_freqs():
    x = np.array([1, 0, 1, 0])
    cos, sin = Rope.rope_freqs(dim=4, pos=1, base=10000)
    actual = Rope.apply_rope(x=x, cos=cos, sin=sin)

    expected = np.array([0.540302, 0.841471, 0.999950, 0.00999983])
    assert np.allclose(actual, expected, atol=1e-6)


def test_rope_freqs_pos_2():
    x = np.array([1, 0, 1, 0])
    cos, sin = Rope.rope_freqs(dim=4, pos=2, base=10000)
    actual = Rope.apply_rope(x=x, cos=cos, sin=sin)

    expected = np.array([-0.416147, 0.909297, 0.999800, 0.0199987])
    assert np.allclose(actual, expected, atol=1e-6)


def test_shape():
    x = np.array([1, 0, 1, 0])
    cos, sin = Rope.rope_freqs(dim=4, pos=2, base=10000)
    actual = Rope.apply_rope(x=x, cos=cos, sin=sin)
    assert len(actual) == 2 * len(cos)


def test_yarn_endpoints():
    out = Rope.yarn_inv_freq(dim=64, base=10000, scale=8, alpha=1, beta=32, orig_ctx=2048)
    theta = 1.0 / 10000 ** (2 * np.arange(32) / 64)
    assert np.isclose(out[0] / theta[0], 1.0, atol=1e-5)
    assert np.isclose(out[-1] / theta[-1], 0.125, atol=1e-5)


def test_norm_preservation():
    rng = np.random.default_rng(0)
    x = rng.random(4)
    cos, sin = Rope.rope_freqs(dim=4, pos=1, base=10000)
    actual = Rope.apply_rope(x=x, cos=cos, sin=sin)

    actual_norm = np.linalg.norm(actual)
    expected_norm = np.linalg.norm(x)

    assert np.isclose(expected_norm, actual_norm, rtol=1e-9)


def test_non_commutation():
    x = [1, 0]
    W = np.array([[1.0, 0.0], [0.0, 0.0]])

    cos, sin = Rope.rope_freqs(dim=2, pos=1, base=10000)
    pos_before = Rope.apply_rope(x=x, cos=cos, sin=sin)
    pos_before = W @ pos_before

    pos_after = W @ x
    pos_after = Rope.apply_rope(pos_after, cos=cos, sin=sin)

    assert not np.allclose(pos_before, pos_after, atol=1e-6)


def test_rust_python_parity():
    x = np.array([1, 0], dtype=np.float32)
    rust_cos, rust_sin = _core.rope_freqs(dim=2, pos=1, base=10000.0)
    rust_out = _core.apply_rope(x=x, cos=rust_cos, sin=rust_sin)

    cos, sin = Rope.rope_freqs(dim=2, pos=1, base=10000.0)
    python = Rope.apply_rope(x=x, cos=cos, sin=sin)
    assert np.allclose(rust_out, python, atol=1e-5)


def test_engine():
    torch.manual_seed(0)
    # cnfg = config.MlaConfig(
    #     d_model=1024,
    #     n_heads=8,
    #     d_h=128,
    #     dh_R=64,
    #     d_c=256,
    #     dc_prime=512,
    #     n_layers=4,
    #     vocab_size=512,
    # )
    mlaEngine = engine.MlaEngine(config.MlaConfig())
    x = torch.tensor([1, 2, 3], dtype=torch.long)
    mlaEngine.prefill(token_ids=x)

    # Provenance pin: after prefill the cursor is the last token's embedding row.
    assert torch.equal(mlaEngine._h_last, mlaEngine.embed(torch.tensor([3], dtype=torch.long))[0])
    for _ in range(2):
        mlaEngine.step()
    assert mlaEngine.cache.seq_len == 5


def test_engine_2():
    torch.manual_seed(0)
    # cnfg = config.MlaConfig(
    #     d_model=1024,
    #     n_heads=8,
    #     d_h=128,
    #     dh_R=64,
    #     d_c=256,
    #     dc_prime=512,
    #     n_layers=4,
    #     vocab_size=512,
    # )
    mlaEngine = engine.MlaEngine(config.MlaConfig())
    x = torch.tensor([1, 2, 3], dtype=torch.long)
    mlaEngine.prefill(token_ids=x)
    ids = [mlaEngine.step(), mlaEngine.step()]
    assert ids == [200, 237]

    # Determinism: same seed -> same weights -> same ids. Re-seed before the
    # second construction; engine weights are drawn from the global RNG.
    torch.manual_seed(0)
    mlaEngine2 = engine.MlaEngine(config.MlaConfig())
    mlaEngine2.prefill(token_ids=x)
    ids2 = [mlaEngine2.step(), mlaEngine2.step()]
    assert ids2 == ids


def test_separate_engines():
    torch.manual_seed(0)
    # cnfg = config.MlaConfig(
    #     d_model=1024,
    #     n_heads=8,
    #     d_h=128,
    #     dh_R=64,
    #     d_c=256,
    #     dc_prime=512,
    #     n_layers=4,
    #     vocab_size=512,
    # )

    # Re-seed before each construction: weights are drawn from the global
    # RNG, so back-to-back builds get different weights and this comparison
    # would fail for reasons that have nothing to do with positions.
    torch.manual_seed(0)
    engineA = engine.MlaEngine(config.MlaConfig())
    torch.manual_seed(0)
    engineB = engine.MlaEngine(config.MlaConfig())

    # ------ engineA ----------
    engineA.prefill(torch.tensor([1, 2], dtype=torch.long))
    engineA.prefill(torch.tensor([3], dtype=torch.long))
    # ------ engineA ----------

    # ------ engineB ----------
    engineB.prefill(torch.tensor([1, 2, 3], dtype=torch.long))
    # ------ engineB ----------

    for layer in range(4):
        (_, k_r1) = engineA.cache.get(layer)
        (_, k_r2) = engineB.cache.get(layer)

        assert torch.allclose(k_r1, k_r2, atol=1e-5)


def test_step_commits_same_token_all_layers():
    torch.manual_seed(0)
    cnfg = config.MlaConfig()
    e = engine.MlaEngine(config=cnfg)
    e.prefill(torch.tensor([1, 2, 3], dtype=torch.long))
    next_id = e.step()
    # A step commits once: every layer's last row is its own projection
    # of the SAME sampled token.
    h_next = e.embed(torch.tensor(next_id))
    for l in range(cnfg.n_layers):
        c_l, _ = e.cache.get(l)
        expected = e.W_DKV[l](h_next).detach()
        assert torch.allclose(c_l[-1], expected, atol=1e-5)


def test_per_layer_weights_distinct_rows():
    torch.manual_seed(0)
    cnfg = config.MlaConfig()
    e = engine.MlaEngine(config=cnfg)
    e.prefill(torch.tensor([1, 2, 3], dtype=torch.long))
    e.step()
    e.step()
    for l in range(cnfg.n_layers):
        c_l, k_l = e.cache.get(l)
        for m in range(l + 1, cnfg.n_layers):
            c_m, k_m = e.cache.get(m)
            # V2.1: per-layer weights mean no two layer tables may coincide.
            # (v1 regression: shared weights made all four tables identical.)
            assert not torch.allclose(c_l, c_m)
            assert not torch.allclose(k_l, k_m)


def test_apply_rope_shape_guard():
    # 3 rotation pairs (6 slots) against a 4-wide x: guard must fire.
    with pytest.raises(ValueError):
        Rope.apply_rope(x=np.array([1, 0, 1, 0]), cos=np.ones(3), sin=np.zeros(3))


def test_rope_freqs_parity():
    for pos in (0, 1, 2, 7):
        rust_cos, rust_sin = _core.rope_freqs(64, 10000.0, pos)
        py_cos, py_sin = Rope.rope_freqs(dim=64, pos=pos, base=10000)
        assert np.allclose(rust_cos, py_cos, atol=1e-5)
        assert np.allclose(rust_sin, py_sin, atol=1e-5)


def test_yarn_inv_freq_parity():
    rust = _core.yarn_inv_freq(64, 10000.0, 8.0, 1.0, 32.0, 2048)
    py = Rope.yarn_inv_freq(dim=64, base=10000, scale=8, alpha=1, beta=32, orig_ctx=2048)
    assert np.allclose(rust, py, atol=1e-5)


def test_apply_rope_random_parity():
    rng = np.random.default_rng(0)
    x = rng.random(64).astype(np.float32)
    cos, sin = Rope.rope_freqs(dim=64, pos=2, base=10000)
    rust = _core.apply_rope(x, cos.tolist(), sin.tolist())
    py = Rope.apply_rope(x=x, cos=cos, sin=sin)
    assert np.allclose(rust, py, atol=1e-5)
