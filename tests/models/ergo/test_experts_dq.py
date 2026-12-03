# SPDX-License-Identifier: Apache-2.0
"""trn2 MXFP4 dequantisation (kernels/experts_dq.py): the numpy reference against an independent decode, and the NKI
tile against the reference in the simulator. Written on a laptop without running; run on a CPU instance."""
import numpy as np
import pytest

from sglang_neuron.models.ergo.kernels import experts_dq as dq


def _random_pack(rng, T=2, N=64):
    words = rng.integers(0, 1 << 16, size=(dq.P, T, N), dtype=np.uint16)
    scales = rng.integers(115, 135, size=(dq.GROUP_ROWS, T, N), dtype=np.uint8)
    return words, scales


def _independent_dense(words, scales):
    """Weight [t * 512 + 4 p + j, n], decoded one element at a time from the format's definition."""
    T, N = words.shape[1], words.shape[2]
    out = np.zeros((T * 512, N), dtype=np.float64)
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for t in range(T):
        for p in range(128):
            for j in range(4):
                for n in range(N):
                    code = (int(words[p, t, n]) >> (4 * j)) & 0xF
                    v = mags[code & 7] * (-1.0 if code & 8 else 1.0)
                    out[t * 512 + 4 * p + j, n] = v * 2.0 ** (int(scales[p // 8, t, n]) - 127)
    return out


def test_reference_matches_element_by_element_decode():
    words, scales = _random_pack(np.random.default_rng(0), T=2, N=16)
    np.testing.assert_array_equal(dq.dequant_matrix_reference(words, scales), _independent_dense(words, scales))


def test_scale_group_is_eight_partitions_by_four_slots():
    words = np.full((dq.P, 1, 4), 0x2222, dtype=np.uint16)      # code 2 = 1.0 in every slot
    scales = np.zeros((dq.GROUP_ROWS, 1, 4), dtype=np.uint8)
    scales[:, 0, :] = (127 + np.arange(dq.GROUP_ROWS))[:, None]  # group s scaled by 2**s
    w = dq.dequant_matrix_reference(words, scales)
    for p in (0, 7, 8, 127):
        assert np.all(w[4 * p:4 * p + 4] == 2.0 ** (p // 8))


def test_tables():
    assert dq.lut_e2m1().shape == (128, 16) and dq.lut_e2m1()[0, 9] == -0.5
    assert dq.lut_e8m0()[0, 127] == 1.0 and dq.lut_e8m0()[0, 128] == 2.0 and dq.lut_e8m0()[0, 255] == 0.0
    assert dq.onehot_groups().sum() == 128


nki = pytest.importorskip("nki")


def test_nki_tile_matches_reference_in_simulator():
    import ml_dtypes
    import nki.isa as nisa
    import nki.language as nl

    N = 64
    words, scales = _random_pack(np.random.default_rng(1), T=1, N=N)

    @nki.jit
    def kern(w_hbm, s_hbm):
        out = nl.ndarray((dq.P, 4, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        w = nl.ndarray((dq.P, N), dtype=nl.uint16, buffer=nl.sbuf)
        s = nl.ndarray((dq.GROUP_ROWS, N), dtype=nl.uint8, buffer=nl.sbuf)
        lut = nl.ndarray((dq.P, 16), dtype=nl.float32, buffer=nl.sbuf)
        oh = nl.ndarray((dq.GROUP_ROWS, dq.P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=w_hbm)
        nisa.dma_copy(dst=s, src=s_hbm)
        dq.build_tables(lut, oh)
        d = dq.dequant_block(w, s, lut, oh)
        nisa.dma_copy(dst=out, src=d)
        return out

    got = np.asarray(nki.simulate(kern)(words[:, 0, :], scales[:, 0, :])).astype(np.float32)
    want = dq.dequant_tile_reference(words[:, 0, :], scales[:, 0, :]).transpose(1, 0, 2)   # [128, 4, N]
    np.testing.assert_array_equal(got, want.astype(ml_dtypes.bfloat16).astype(np.float32))


def test_nki_tile_in_the_mx_scale_layout_matches_reference_in_simulator():
    """The prefill's scale tiles: group s on partition 32 (s // 4) + s % 4 of a [128, N] tile, every other partition
    junk (255 = the bf16 infinity of byte << 7): the same dequantised tile as the dense [16, N] layout."""
    import ml_dtypes
    import nki.isa as nisa
    import nki.language as nl

    N = 64
    words, scales = _random_pack(np.random.default_rng(3), T=1, N=N)
    scales = np.random.default_rng(4).integers(120, 130, size=scales.shape, dtype=np.uint8)
    mx = np.full((dq.P, N), 255, dtype=np.uint8)
    for sg in range(16):
        mx[32 * (sg // 4) + sg % 4] = scales[sg, 0, :]

    @nki.jit
    def kern(w_hbm, s_hbm):
        out = nl.ndarray((dq.P, 4, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        w = nl.ndarray((dq.P, N), dtype=nl.uint16, buffer=nl.sbuf)
        s = nl.ndarray((dq.P, N), dtype=nl.uint8, buffer=nl.sbuf)
        lut = nl.ndarray((dq.P, 16), dtype=nl.float32, buffer=nl.sbuf)
        oh = nl.ndarray((dq.P, dq.P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=w_hbm)
        nisa.dma_copy(dst=s, src=s_hbm)
        dq.build_tables(lut, oh)
        d = dq.dequant_block(w, s, lut, oh)
        nisa.dma_copy(dst=out, src=d)
        return out

    got = np.asarray(nki.simulate(kern)(words[:, 0, :], mx)).astype(np.float32)
    want = dq.dequant_tile_reference(words[:, 0, :], scales[:, 0, :]).transpose(1, 0, 2)
    np.testing.assert_array_equal(got, want.astype(ml_dtypes.bfloat16).astype(np.float32))


def test_expert_mlp_on_one_rank_matches_reference_in_simulator():
    """up (4 slot matmuls a tile, x transposed onto the partitions) -> relu^2 -> bf16 h slot -> down, the helpers
    decode/moe.py calls, on one rank's slice (H = 1024, I-slice 512, 512 output columns) against dense numpy."""
    import ml_dtypes
    import nki.isa as nisa
    import nki.language as nl

    B, H, ISL, HS = 4, 1024, 512, 512
    rng = np.random.default_rng(2)
    x = rng.standard_normal((B, H)).astype(ml_dtypes.bfloat16)
    wu, su = _random_pack(rng, T=H // 512, N=ISL)
    wd, sd = _random_pack(rng, T=1, N=HS)
    su = rng.integers(122, 126, size=su.shape, dtype=np.uint8)
    sd = rng.integers(122, 126, size=sd.shape, dtype=np.uint8)

    @nki.jit
    def kern(x_h, wu_h, su_h, wd_h, sd_h):
        out = nl.ndarray((B, HS), dtype=nl.float32, buffer=nl.shared_hbm)
        lut = nl.ndarray((dq.P, 16), dtype=nl.float32, buffer=nl.sbuf)
        oh = nl.ndarray((dq.GROUP_ROWS, dq.P), dtype=nl.bfloat16, buffer=nl.sbuf)
        dq.build_tables(lut, oh)
        xb = nl.ndarray((B, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb, src=x_h)
        wut = nl.ndarray((dq.P, H // 512, ISL), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wut, src=wu_h)
        sut = nl.ndarray((16, H // 512, ISL), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.dma_copy(dst=sut, src=su_h)
        wdt = nl.ndarray((dq.P, 1, HS), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wdt, src=wd_h)
        sdt = nl.ndarray((16, 1, HS), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.dma_copy(dst=sdt, src=sd_h)
        xT = dq.transpose_slots(xb, H)
        ps = dq.up_gemm(xT, wut, sut, lut, oh, H // 512, B, ISL)
        hc = dq.h_slots(ps, B, ISL)
        pss = dq.down_gemm(hc.reshape((dq.P, 1, 4 * B)), wdt, sdt, lut, oh, 1, B, HS)
        o = nl.ndarray((B, HS), dtype=nl.float32, buffer=nl.sbuf)
        for c, p in enumerate(pss):
            nisa.tensor_copy(dst=o[:, c * 512:(c + 1) * 512], src=p)
        nisa.dma_copy(dst=out, src=o)
        return out

    got = np.asarray(nki.simulate(kern)(x, wu, su, wd, sd)).astype(np.float64)
    bf = lambda a: np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float64)
    pre = x.astype(np.float64) @ bf(dq.dequant_matrix_reference(wu, su))
    h = bf(bf(np.maximum(pre, 0.0)) ** 2)
    want = h @ bf(dq.dequant_matrix_reference(wd, sd))
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert np.linalg.norm(want) > 0 and rel < 2e-2, rel
    # control: a wrong scale layout must be caught
    bad = h @ bf(dq.dequant_matrix_reference(wd, np.roll(sd, 1, axis=0)))
    assert np.linalg.norm(got - bad) / np.linalg.norm(bad) > 0.2
