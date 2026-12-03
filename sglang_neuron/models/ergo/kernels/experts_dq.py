# SPDX-License-Identifier: Apache-2.0
"""MXFP4 expert weights on a NeuronCore-v3 (trn2): dequantize to bf16 and use the ordinary matmul.

trn2 has no ``nc_matmul_mx`` / ``quantize_mx`` (NeuronCore-v4 only), so the routed experts' MXFP4 words are decoded on
the Vector / GpSimd engines and fed to ``nc_matmul`` as bf16. The pack is the one ``kernels/mx_common.py`` describes:

- a uint16 word [p, n] of contraction tile t holds four E2M1 codes, code j (nibble j, low nibble first) being the weight
  of contraction index ``t * 512 + 4 p + j``;
- one E8M0 scale byte covers 32 consecutive contraction indices = 8 partitions x 4 slots, so tile t of the scale array
  is [16, N]: row s scales partitions 8 s .. 8 s + 7 (all four slots).

So slot j of a tile is an ordinary [128, N] matmul operand over the partitions, with the activation operand
``x[:, t * 512 + j : (t + 1) * 512 : 4]`` transposed onto the partitions (what ``quant_rows_kmajor`` already builds,
minus the quantisation). ``dequant_tile`` produces the four [128, N] bf16 operands of one tile.

This file holds the numpy reference (CPU, always importable) and the NKI building block (needs ``nki``).
"""
from __future__ import annotations

import numpy as np

P = 128
Q = 4
TILE = P * Q
GROUP_ROWS = 16                      # scale rows of a tile: 128 partitions / 8
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def lut_e2m1() -> np.ndarray:
    """float32 [128, 16]: code -> value of E2M1 (sign in bit 3), replicated on every partition (the gather's table)."""
    row = np.array(list(E2M1_VALUES) + [-v for v in E2M1_VALUES], dtype=np.float32)
    return np.tile(row, (P, 1))


def lut_e8m0() -> np.ndarray:
    """float32 [16, 256]: scale byte -> 2**(byte - 127); the reserved byte 255 (NaN in the format) maps to 0."""
    vals = np.ldexp(1.0, np.arange(256) - 127).astype(np.float32)
    vals[255] = 0.0
    return np.tile(vals, (GROUP_ROWS, 1))


def onehot_groups() -> np.ndarray:
    """float32 [16, 128]: row s has ones on partitions 8 s .. 8 s + 7 (the PE broadcast of a scale row to its group)."""
    oh = np.zeros((GROUP_ROWS, P), dtype=np.float32)
    for s in range(GROUP_ROWS):
        oh[s, 8 * s:8 * s + 8] = 1.0
    return oh


def dequant_tile_reference(words: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """words uint16 [128, N], scales uint8 [16, N] -> float32 [4, 128, N]; slot j holds the weights of contraction
    index 4 p + j (within the tile)."""
    assert words.shape[0] == P and scales.shape == (GROUP_ROWS, words.shape[1]), (words.shape, scales.shape)
    codes = lut_e2m1()[0]
    scale = lut_e8m0()[0][scales.astype(np.int64)]                 # [16, N]
    scale = np.repeat(scale, P // GROUP_ROWS, axis=0)              # [128, N]
    out = np.empty((Q, P, words.shape[1]), dtype=np.float32)
    for j in range(Q):
        nib = (words.astype(np.int64) >> (4 * j)) & 0xF
        out[j] = codes[nib] * scale
    return out


def dequant_matrix_reference(words: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """words uint16 [128, T, N], scales uint8 [16, T, N] -> float32 [T * 512, N]: the dense weight matrix, row
    t * 512 + 4 p + j (the layout the MX matmul contracts)."""
    T, N = words.shape[1], words.shape[2]
    w = np.empty((T * TILE, N), dtype=np.float32)
    for t in range(T):
        tile = dequant_tile_reference(words[:, t, :], scales[:, t, :])        # [4, 128, N]
        w[t * TILE:(t + 1) * TILE] = tile.transpose(1, 0, 2).reshape(TILE, N)  # row 4 p + j
    return w


def matmul_reference(x: np.ndarray, words: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """x [B, T * 512] @ the dequantised weights -> float32 [B, N] (what the trn2 kernel must reproduce, up to bf16)."""
    return x.astype(np.float32) @ dequant_matrix_reference(words, scales)


try:
    import nki.isa as nisa
    import nki.language as nl
except ImportError:          # a CPU test host without nki still imports the reference above
    nisa = nl = None

if nl is not None:
    f32, bf16, u8, u16, u32 = nl.float32, nl.bfloat16, nl.uint8, nl.uint16, nl.uint32

    def build_tables(lut_sb, oh_sb):
        """Build the constant tables in SBUF (no kernel inputs): lut_sb float32 [128, 16] (``lut_e2m1()``) and the group
        one-hot oh_sb bfloat16: [16, 128] (``onehot_groups()``) for scales stored as 16 dense rows (the decode path), or
        [128, 128] for the nc_matmul_mx scale layout (scale group s on partition 32 (s // 4) + s % 4: the prefill's
        weight scale tiles; only those 16 partitions of a scale tile hold scales)."""
        vals = list(E2M1_VALUES) + [-v for v in E2M1_VALUES]
        for c, v in enumerate(vals):
            nisa.memset(lut_sb[:, c:c + 1], v)
        if oh_sb.shape[0] == P:
            for q in range(4):
                lo = 32 * q
                d = nl.ndarray((4, P), dtype=nl.int32, buffer=nl.sbuf)
                nisa.iota(d, pattern=[[1, P]], offset=-8 * 4 * q, channel_multiplier=-8)     # column - 8 s
                df = nl.ndarray((4, P), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=df, src=d)
                ge = nl.ndarray((4, P), dtype=f32, buffer=nl.sbuf)
                le = nl.ndarray((4, P), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ge, data=df, op0=nl.greater_equal, operand0=0.0)
                nisa.tensor_scalar(dst=le, data=df, op0=nl.less_equal, operand0=7.0)
                nisa.memset(oh_sb[lo:lo + 4, :], 0.0)
                nisa.tensor_tensor(dst=oh_sb[lo:lo + 4, :], data1=ge, data2=le, op=nl.multiply)
            return
        d = nl.ndarray((GROUP_ROWS, P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(d, pattern=[[1, P]], offset=0, channel_multiplier=-8)             # column - 8 row
        df = nl.ndarray((GROUP_ROWS, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=df, src=d)
        ge = nl.ndarray((GROUP_ROWS, P), dtype=f32, buffer=nl.sbuf)
        le = nl.ndarray((GROUP_ROWS, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge, data=df, op0=nl.greater_equal, operand0=0.0)
        nisa.tensor_scalar(dst=le, data=df, op0=nl.less_equal, operand0=7.0)
        nisa.tensor_tensor(dst=oh_sb, data1=ge, data2=le, op=nl.multiply)

    def expand_scale(sc_out, sc_u8, oh_sb):
        """sc_u8 SBUF uint8 [16, N] (N <= 512; or [128, N] in the nc_matmul_mx layout with a [128, 128] oh_sb) ->
        sc_out SBUF float32 [128, N]: 2**(byte - 127) on every partition of the byte's group. The E8M0 value is the
        bf16 whose bits are byte << 7 (exact for byte >= 1), the group broadcast a one-hot PE matmul (exact: one
        nonzero term of a power of two). In the mx layout only the four-partition scale groups are read (the other
        partitions of the tile are never contracted)."""
        n = sc_u8.shape[1]
        rows = sc_u8.shape[0]
        bits = nl.ndarray((rows, n), dtype=u16, buffer=nl.sbuf)
        ps = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        nisa.tensor_scalar(dst=bits, data=sc_u8, op0=nl.multiply, operand0=128, engine=nisa.vector_engine)
        if rows == P:
            for q in range(4):
                lo = 32 * q
                nisa.nc_matmul(dst=ps, stationary=oh_sb[lo:lo + 4, :], moving=bits[lo:lo + 4, :].view(bf16),
                               accumulate=(q > 0))
        else:
            nisa.nc_matmul(dst=ps, stationary=oh_sb, moving=bits.view(bf16), accumulate=False)
        nisa.tensor_copy(dst=sc_out, src=ps)

    def dequant_tile(dst, words_u16, sc_f32, lut_sb):
        """One contraction tile of an expert's weights: words_u16 SBUF uint16 [128, N], sc_f32 SBUF float32 [128, N]
        (``expand_scale``) -> dst SBUF bfloat16 [128, 4, N]; dst[:, j, :] is the matmul operand of slot j (contraction
        index 4 p + j of the tile)."""
        n = words_u16.shape[1]
        wi = nl.ndarray((P, n), dtype=u32, buffer=nl.sbuf)
        nib = nl.ndarray((P, n), dtype=u32, buffer=nl.sbuf)
        val = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        wf = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=wi, src=words_u16, engine=nisa.vector_engine)
        for j in range(Q):
            if j == 0:
                nisa.tensor_scalar(dst=nib, data=wi, op0=nl.bitwise_and, operand0=0xF, engine=nisa.vector_engine)
            else:
                nisa.tensor_scalar(dst=nib, data=wi, op0=nl.right_shift, operand0=4 * j, op1=nl.bitwise_and,
                                   operand1=0xF, engine=nisa.vector_engine)
            nisa.nc_n_gather(dst=val, data=lut_sb, indices=nib)
            nisa.tensor_tensor(dst=wf, data1=val, data2=sc_f32, op=nl.multiply)
            nisa.tensor_copy(dst=dst[:, j, :], src=wf)

    def dequant_block(words_u16, sc_u8, lut_sb, oh_sb):
        """words_u16 SBUF [128, N], sc_u8 SBUF [16, N] (N <= 512) -> bfloat16 [128, 4, N] matmul operands."""
        n = words_u16.shape[1]
        sc = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
        expand_scale(sc, sc_u8, oh_sb)
        d = nl.ndarray((P, Q, n), dtype=bf16, buffer=nl.sbuf)
        dequant_tile(d, words_u16, sc, lut_sb)
        return d

    def transpose_slots(xb, K):
        """Token rows xb SBUF bf16 [B, K] -> xT SBUF bf16 [128, K / 512, 4, B]: xT[p, t, j, b] = xb[b, 512 t + 4 p + j],
        the activation operand of slot j of tile t (what quant_rows_kmajor builds before quantising)."""
        nt = K // TILE
        B = xb.shape[0]
        xT = nl.ndarray((P, nt, Q, B), dtype=bf16, buffer=nl.sbuf)
        for t in range(nt):
            tp = nl.ndarray((P, Q, B), dtype=bf16, buffer=nl.psum)
            for j in range(Q):
                nisa.nc_transpose(dst=tp[:, j, :], data=xb[:, t * TILE + j:(t + 1) * TILE:Q])
            nisa.tensor_copy(dst=xT[:, t], src=tp)
        return xT

    def up_gemm(xT, wt, st, lut_sb, oh_sb, nt, B, isl):
        """The up projection of one expert for B rows: PSUM [B, isl] f32 = x @ W_up. xT from ``transpose_slots``, wt SBUF
        uint16 [128, nt, isl] words, st SBUF uint8 [16, nt, isl] scales."""
        ps = nl.ndarray((P, isl), dtype=f32, buffer=nl.psum)[:B]
        for k in range(nt):
            d = dequant_block(wt[:, k, :], st[:, k, :], lut_sb, oh_sb)
            for j in range(Q):
                nisa.nc_matmul(dst=ps, stationary=xT[:, k, j, :], moving=d[:, j, :], accumulate=(k + j > 0))
        return ps

    def h_slots(ps, B, isl):
        """relu^2 of an up GEMM (bf16 steps), then the bf16 h slot hc SBUF [128, 4 B]: hc[p, j B + b] = h[b, 4 p + j]
        (isl = 512: the slot of one rank's I-slice, the down projection's contraction tile)."""
        r = nl.ndarray((P, isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.activation(dst=r, op=nl.relu, data=ps)
        hb = nl.ndarray((P, isl), dtype=bf16, buffer=nl.sbuf)[:B]
        nisa.tensor_tensor(dst=hb, data1=r, data2=r, op=nl.multiply)
        tp = nl.ndarray((P, Q, B), dtype=bf16, buffer=nl.psum)
        for j in range(Q):
            nisa.nc_transpose(dst=tp[:, j, :], data=hb[:, j:isl:Q])
        hc = nl.ndarray((P, Q * B), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hc, src=tp.reshape((P, Q * B)))
        return hc

    def down_gemm(hbf, wd, sd, lut_sb, oh_sb, nt, B, hs):
        """The down projection: a list of PSUM [B, 512] f32 tiles (columns c 512 ..) = h @ W_down. hbf SBUF/view bf16
        [128, nt, 4 B] (tile s = rank s's slot), wd uint16 [128, nt, hs], sd uint8 [16, nt, hs]."""
        pss = []
        for c in range(hs // 512):
            ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)[:B]
            for t in range(nt):
                d = dequant_block(wd[:, t, c * 512:(c + 1) * 512], sd[:, t, c * 512:(c + 1) * 512], lut_sb, oh_sb)
                for j in range(Q):
                    nisa.nc_matmul(dst=ps, stationary=hbf[:, t, j * B:(j + 1) * B], moving=d[:, j, :],
                                   accumulate=(t + j > 0))
            pss.append(ps)
        return pss
