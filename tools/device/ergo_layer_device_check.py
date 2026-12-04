# SPDX-License-Identifier: Apache-2.0
"""Hardware check of one whole Ergo prefill layer (kernels/layer.py layer_body) on all 128 ranks, chunk 0 of a
16384-token prompt, seeded random weights in the pack's per-rank layout (pack_model.py). ``check_layer_device.py``
recomputes the layer with the reference model's math (modeling_ergo.ErgoDecoderLayer, written out in torch) from the
same seeds and compares every rank's rows.

    cp tools/device/ergo_layer_device_check.py <nki-library>/test/integration/
    cd <nki-library>
    ERGO_SN=<this repo> ERGO_CASE=pl_local PYTHONPATH=$PWD/src:$PWD:<this repo> python -m pytest -c test/pytest.ini \
      -p test.utils.pytest_plugin test/integration/ergo_layer_device_check.py --platform-target trn2 \
      --test-mode compile-and-infer -rA -s
    python <this repo>/tools/device/check_layer_device.py <the run's infer_result dir> --case pl_local

ERGO_CASE: pl_local (sliding window 512, RoPE, MoE), pl_global (NoPE, full causal, MoE), pl_dense (local, the dense
FFN of layer 0). The harness's own comparison is a placeholder; check_layer_device.py is the check.
"""
import os
import sys
import types

import numpy as np

_SN = os.environ.get("ERGO_SN")
if _SN and "sglang_neuron" not in sys.modules:
    _b = os.path.join(_SN, "sglang_neuron")
    for _d, _sub, _f in os.walk(os.path.join(_b, "models")):
        _n = "sglang_neuron" + _d[len(_b):].replace(os.sep, ".")
        _m = types.ModuleType(_n)
        _m.__path__ = [_d]
        sys.modules[_n] = _m
    _m = types.ModuleType("sglang_neuron")
    _m.__path__ = [_b]
    sys.modules["sglang_neuron"] = _m

import ml_dtypes  # noqa: E402

# ---------------------------------------------------------------- shapes and the seeded operands (shared with the check)
N, DEVICES, POS = 128, 16, 8
H, D, NQ, E, TOPK, NEXP = 8192, 128, 8, 16, 8, 256
T, TR, TB = 16384, 128, 1024
THETA = 1_000_000.0
RSF = 8 ** 0.5
EPS = 1e-12
CASE = os.environ.get("ERGO_CASE", "pl_local")
IS_GLOBAL = CASE == "pl_global"
IS_MOE = CASE != "pl_dense"
# seg: the serving prefill segment program (kernels/layer.py ergo_segment, dense_first, chunk 0): layers 0..3 = local
# dense, local MoE, local MoE, global MoE, each with its own seeds, at the serving MoE capacity
IS_SEG = CASE == "seg"
SEG_LAYERS = [(False, False), (False, True), (False, True), (True, True)]      # (is_global, is_moe)
SEG_KEYS = ["attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm", "gres_attn", "gres_ffn", "wqkv", "qn", "kn",
            "wo", "gate", "router_bias", "sh_up", "sh_dn", "sh_scale", "gid", "up_w", "up_s", "dn_w", "dn_s", "esc"]
BF16 = np.dtype(ml_dtypes.bfloat16)


def _bf(rng, shape, std):
    return (rng.standard_normal(shape, dtype=np.float32) * std).astype(BF16)


def gres_coef(s):
    sg = 1.0 / (1.0 + np.exp(-s))
    rc = np.sqrt(1.0 + sg) * np.exp(-0.5 * np.log1p(np.exp(s)))      # the reference's residual gate
    return np.stack([sg, rc]).astype(np.float32)


def common_weights(layer=None):
    """layer: a segment layer's index (its own seeds); None: the single-layer cases' seeds."""
    rng = np.random.default_rng(1 if layer is None else 1_000 + layer)
    u = lambda shape: rng.uniform(0.5, 1.5, shape).astype(np.float32)  # noqa: E731
    return dict(attn_norm=u((1, H)), post_attn_norm=u((1, H)), ffn_norm=u((1, H)), post_ffn_norm=u((1, H)),
                gres_attn=gres_coef(rng.uniform(-2, 2, H).astype(np.float32)),
                gres_ffn=gres_coef(rng.uniform(-2, 2, H).astype(np.float32)),
                qn=u((1, D)), kn=u((1, D)), gate=_bf(rng, (H, NEXP), H ** -0.5),
                router_bias=(rng.standard_normal((1, NEXP)) * 0.05).astype(np.float32), sh_scale=u((1, H)))


def position_weights(j, layer=None, dense=None):
    """Device position j's slices (TP8): KV head j's 8 q heads | k | v, its o_proj rows, its shared / dense slices."""
    rng = np.random.default_rng(100 + j if layer is None else 2_000 + 16 * layer + j)
    w = dict(wqkv=_bf(rng, (H, (NQ + 2) * D), H ** -0.5), wo=_bf(rng, (NQ * D, H), (64 * D) ** -0.5),
             sh_up=_bf(rng, (H, 1024), H ** -0.5), sh_dn=_bf(rng, (1024, H), 8192 ** -0.5))
    if (not IS_MOE) if dense is None else dense:
        w.update(d_up=_bf(rng, (H, 4096), H ** -0.5), d_dn=_bf(rng, (4096, H), 32768 ** -0.5))
    return w


def expert_weights(rank, layer=None):
    """Rank (d, j): its device's 16 experts (16 d ..), up I-slice j / down H-slice j, MXFP4 words + E8M0 scales."""
    d, j = divmod(rank, POS)
    rng = np.random.default_rng(10_000 + rank if layer is None else 100_000 + 1_000 * layer + rank)
    return dict(gid=(16 * d + np.arange(E, dtype=np.float32))[None],
                up_w=rng.integers(0, 1 << 16, size=(E, 128, 16, 512), dtype=np.uint16).view(np.int16),
                up_s=rng.integers(116, 120, size=(E, 16, 16, 512), dtype=np.uint8),
                dn_w=rng.integers(0, 1 << 16, size=(E, 128, 8, 1024), dtype=np.uint16).view(np.int16),
                dn_s=rng.integers(116, 120, size=(E, 16, 8, 1024), dtype=np.uint8),
                esc=rng.uniform(0.5, 1.5, size=(E, 1024)).astype(np.float32))


def chunk_rows():
    """h [T, H] fp32: the residual stream of the chunk's 16384 tokens (rank r holds rows 128 r ..)."""
    return np.random.default_rng(7).standard_normal((T, H), dtype=np.float32)


def cos_sin(d):
    inv = (1.0 / THETA ** (np.arange(0, D, 2, dtype=np.float64) / D))
    ang = np.outer(np.arange(d * TB, (d + 1) * TB, dtype=np.float64), inv)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


if __name__ == "__main__" or "pytest" in sys.modules and not os.environ.get("ERGO_NO_HARNESS"):
    import nki  # noqa: E402
    import nki.isa as nisa  # noqa: E402
    import nki.language as nl  # noqa: E402
    from nki.collectives import ReplicaGroup  # noqa: E402

    from sglang_neuron.models.ergo.kernels.layer import _copy_hbm, layer_body  # noqa: E402
    from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, NKICompilationMode  # noqa: E402
    from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework  # noqa: E402

    DEV = ReplicaGroup([list(range(POS * k, POS * k + POS)) for k in range(DEVICES)])
    HEAD = ReplicaGroup([list(range(j, N, POS)) for j in range(POS)])
    WORLD = ReplicaGroup([list(range(N))])
    C = 32768

    @nki.jit
    def ergo_layer_device_check(h, rinfo, cos, sin, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm, gres_attn,
                                gres_ffn, wqkv, qn, kn, wo, gate, router_bias, sh_up, sh_dn, sh_scale, gid, up_w,
                                up_s, dn_w, dn_s, esc, d_up, d_dn, kst, vst, tails, dev=None, head=None, world=None):
        di = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=di, src=rinfo)
        G = dict(T=T, Tb=TB, ndev=16, dev=dev, head=head, world=world, halo_pairs=None, cos=cos, sin=sin,
                 dev_i=di[0:1, 0:1], pos_i=di[0:1, 1:2], chunk_i=di[0:1, 2:3], CT=0, ret_stores=False, flags=[],
                 cap=0)
        W = dict(attn_norm=attn_norm, post_attn_norm=post_attn_norm, ffn_norm=ffn_norm, post_ffn_norm=post_ffn_norm,
                 gres_attn=gres_attn, gres_ffn=gres_ffn, wqkv=wqkv, qn=qn, kn=kn, wo=wo, gate=gate,
                 router_bias=router_bias, rsf=RSF, sh_up=sh_up, sh_dn=sh_dn, sh_scale=sh_scale, gid=gid,
                 up_w=up_w.view(nl.uint16), up_s=up_s, dn_w=dn_w.view(nl.uint16), dn_s=dn_s, esc=esc, d_up=d_up,
                 d_dn=d_dn, kst=kst, vst=vst, tails=tails)
        h_in = nl.ndarray((TR, H), dtype=nl.float32, buffer=nl.private_hbm, name="chk_hin")
        _copy_hbm(h_in, h, TR, H, nl.float32)
        h2 = layer_body(h_in, W, G, IS_GLOBAL, IS_MOE, C, EPS, "L")
        out = nl.ndarray((TR, H), dtype=nl.float32, buffer=nl.shared_hbm)
        _copy_hbm(out, h2, TR, H, nl.float32)
        return out

    _CACHE = {}

    def create(rank_id):
        if not _CACHE:
            _CACHE.update(rows=chunk_rows(), common=common_weights(),
                          pos=[position_weights(j) for j in range(POS)])
        d, j = divmod(rank_id, POS)
        cos, sin = cos_sin(d)
        z = np.zeros
        pw = dict(_CACHE["pos"][j])
        if IS_MOE:
            pw.update(d_up=z((128, 128), BF16), d_dn=z((128, 128), BF16))
            ew = expert_weights(rank_id)
        else:
            ew = dict(gid=z((1, E), np.float32), up_w=z((E, 128, 16, 512), np.int16), up_s=z((E, 16, 16, 512), np.uint8),
                      dn_w=z((E, 128, 8, 1024), np.int16), dn_s=z((E, 16, 8, 1024), np.uint8),
                      esc=z((E, 1024), np.float32))
        return dict(h=_CACHE["rows"][rank_id * TR:(rank_id + 1) * TR], rinfo=np.array([[d, j, 0, 0]], np.int32),
                    cos=cos, sin=sin, **_CACHE["common"], **pw, **ew,
                    kst=z((1, TB, D), BF16), vst=z((1, TB, D), BF16), tails=z((2, 512, D), BF16),
                    dev=DEV, head=HEAD, world=WORLD)

    from sglang_neuron.models.ergo.kernels.layer import ergo_segment  # noqa: E402
    from sglang_neuron.models.ergo.serve.layout import prefill_moe_capacity  # noqa: E402

    C_SEG = prefill_moe_capacity(T)

    @nki.jit
    def ergo_seg_device_check(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm,
                              s_gres_attn, s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn,
                              s_sh_scale, s_gid, s_up_w, s_up_s, s_dn_w, s_dn_s, s_esc, d_up, d_dn, kst, vst, tails,
                              dev=None, head=None, world=None):
        r = ergo_segment(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                         s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale,
                         s_gid, s_up_w.view(nl.uint16), s_up_s, s_dn_w.view(nl.uint16), s_dn_s, s_esc, d_up, d_dn,
                         kst, vst, tails, dev=dev, head=head, world=world, dense_first=True, T=T, C=C_SEG, CT=0,
                         rsf=RSF, eps=EPS, serve=False)
        return r[0]

    def create_seg(rank_id):
        d, j = divmod(rank_id, POS)
        if not _CACHE:
            _CACHE.update(rows=chunk_rows(), common=[common_weights(li) for li in range(4)],
                          pos=[[position_weights(jj, li, dense=li == 0) for jj in range(POS)] for li in range(4)])
        cos, sin = cos_sin(d)
        z = np.zeros
        ews = [expert_weights(rank_id, li) if SEG_LAYERS[li][1] else None for li in range(4)]
        ews[0] = {k: np.zeros_like(v) for k, v in ews[1].items()}      # layer 0 is dense: its experts are unused
        lay = [{**_CACHE["common"][li], **_CACHE["pos"][li][j], **ews[li]} for li in range(4)]
        st = {"s_" + k: np.stack([lay[li][k] for li in range(4)]) for k in SEG_KEYS}
        return dict(h=_CACHE["rows"][rank_id * TR:(rank_id + 1) * TR], rinfo=np.array([[d, j, 0, 0]], np.int32),
                    cos=cos, sin=sin, **st, d_up=_CACHE["pos"][0][j]["d_up"], d_dn=_CACHE["pos"][0][j]["d_dn"],
                    kst=z((1, TB, D), BF16), vst=z((1, TB, D), BF16), tails=z((3, 2, 512, D), BF16),
                    dev=DEV, head=HEAD, world=WORLD)

    def ref_seg(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale, s_gid,
                s_up_w, s_up_s, s_dn_w, s_dn_s, s_esc, d_up, d_dn, kst, vst, tails, dev=None, head=None, world=None):
        return {"out": np.zeros((TR, H), np.float32)}  # placeholder: check_layer_device.py is the check

    def ref(h, rinfo, cos, sin, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv, qn, kn,
            wo, gate, router_bias, sh_up, sh_dn, sh_scale, gid, up_w, up_s, dn_w, dn_s, esc, d_up, d_dn, kst, vst,
            tails, dev=None, head=None, world=None):
        return {"out": np.zeros((TR, H), np.float32)}  # placeholder: check_layer_device.py is the check

    def test_ergo_layer_device_check(test_manager, platform_target):
        kfn, rfn, cfn = ((ergo_seg_device_check, ref_seg, create_seg) if IS_SEG
                         else (ergo_layer_device_check, ref, create))
        CollectiveUnitTestFramework(test_manager, kfn, rfn, cfn, N).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1,
                                       nki_compilation_mode=NKICompilationMode.tracer),
            output_keys=["out"], rtol=1.0, atol=1e9,
            inference_args=InferenceArgs(collective_ranks=N, enable_determinism_check=False,
                                         num_runs=int(os.environ.get("ERGO_RUNS", "1")), profile_all_runs=False),
        )
