# SPDX-License-Identifier: Apache-2.0
"""Hardware check of one Ergo decode layer (decode/layer.py ergo_dec_layer_test, the serving step's paged global
store) on all 128 ranks: R = 4 requests, S = 1 token, at positions P0S, seeded random weights (the prefill check's
helpers, ergo_layer_device_check.py, own layer seeds) and seeded random K / V caches laid out as the serving step
keeps them (serve/layout.py): the global store pages ptab[i, p // 16384], row p % 1024, on device (p // 1024) % 16; the
local ring of cache slot g on device g % 16, ring slot g // 16, index p % 1024. ``check_dec_device.py`` recomputes
the layer from the same seeds and compares every rank's row.

    cp tools/device/ergo_dec_device_check.py tools/device/ergo_layer_device_check.py <nki-library>/test/integration/
    cd <nki-library>
    ERGO_SN=<this repo> ERGO_CASE=dl_local PYTHONPATH=$PWD/src:$PWD:<this repo> python -m pytest -c test/pytest.ini \
      -p test.utils.pytest_plugin test/integration/ergo_dec_device_check.py --platform-target trn2 \
      --test-mode compile-and-infer -rA -s
    python <this repo>/tools/device/check_dec_device.py <the run's infer_result dir> --case dl_local

ERGO_CASE: dl_local (window 511, RoPE, MoE) or dl_global (NoPE, full causal over the paged store, MoE).
"""
import importlib.util
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_prev = os.environ.get("ERGO_NO_HARNESS")
os.environ["ERGO_NO_HARNESS"] = "1"          # the weight helpers only, not the prefill check's harness
_spec = importlib.util.spec_from_file_location("ergo_layer_helpers", os.path.join(_HERE, "ergo_layer_device_check.py"))
LH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LH)
if _prev is None:
    os.environ.pop("ERGO_NO_HARNESS")
else:
    os.environ["ERGO_NO_HARNESS"] = _prev

from sglang_neuron.models.ergo.serve import layout as L  # noqa: E402

N, DEVICES, POS = LH.N, LH.DEVICES, LH.POS
H, D, NQ, E = LH.H, LH.D, LH.NQ, LH.E
BF16, EPS, RSF, THETA = LH.BF16, LH.EPS, LH.RSF, LH.THETA
CASE = os.environ.get("ERGO_CASE", "dl_local")
IS_GLOBAL = CASE == "dl_global"
LAYER = 20 if IS_GLOBAL else 21                     # weight seeds of this layer (the helpers' layer index)
P0S = [700, 5000, 20000, 33000]                     # request positions (the new token's)
SLOTS = [3, 0, 7, 12]                               # their cache slots
R, S = len(P0S), 1
NRS = 1                                             # ring slots a device (16 NRS cache slots)
MAXC = max(p // L.CHUNK for p in P0S) + 1           # page-table width: chunks of the longest request
NS = MAXC * 1024                                    # paged store rows a request a device
NPAGE = 1 + R * MAXC                                # page 0: the sink
TR = L.step_tr(R, S)
BP = 8 * TR
RING = 1024


def ptab2d():
    """[R, MAXC] int32: request i's chunk k on page 1 + MAXC i + k."""
    return (1 + MAXC * np.arange(R)[:, None] + np.arange(MAXC)[None]).astype(np.int32)


def step_rows():
    """h [BP, H] fp32: the step block (rows >= R padding)."""
    return np.random.default_rng(31 + LAYER).standard_normal((BP, H), dtype=np.float32)


def cache_kv(j, i):
    """(K, V) [P0S[i], D] bf16: KV head j's cached keys (post norm / RoPE) and values of request i, positions 0 ..
    p0 - 1 (the same arrays feed the global store and the local ring)."""
    rng = np.random.default_rng(50_000 + 1_000 * LAYER + 16 * j + i)
    p0 = P0S[i]
    return (rng.standard_normal((p0, D), dtype=np.float32).astype(BF16),
            rng.standard_normal((p0, D), dtype=np.float32).astype(BF16))


def rank_stores(d, j):
    """This rank's caches: global (kst, vst) [NPAGE, 1024, D] or local (kr, vr) [NRS + 1, RING, D]."""
    if IS_GLOBAL:
        kst, vst = np.zeros((NPAGE, 1024, D), BF16), np.zeros((NPAGE, 1024, D), BF16)
        pt = ptab2d()
        for i, p0 in enumerate(P0S):
            K, V = cache_kv(j, i)
            p = np.arange(p0)
            sel = (p // 1024) % DEVICES == d
            ps = p[sel]
            kst[pt[i, ps // L.CHUNK], ps % 1024] = K[ps]
            vst[pt[i, ps // L.CHUNK], ps % 1024] = V[ps]
        return kst, vst
    kr, vr = np.zeros((NRS + 1, RING, D), BF16), np.zeros((NRS + 1, RING, D), BF16)
    for i, (p0, g) in enumerate(zip(P0S, SLOTS)):
        if g % DEVICES != d:
            continue
        K, V = cache_kv(j, i)
        ps = np.arange(max(0, p0 - RING), p0)
        kr[g // DEVICES, ps % RING] = K[ps]
        vr[g // DEVICES, ps % RING] = V[ps]
    return kr, vr


if __name__ == "__main__" or "pytest" in sys.modules and not os.environ.get("ERGO_NO_HARNESS"):
    import nki  # noqa: E402
    import nki.language as nl  # noqa: E402
    from nki.collectives import ReplicaGroup  # noqa: E402

    from sglang_neuron.models.ergo.decode.layer import ergo_dec_layer_test  # noqa: E402
    from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, NKICompilationMode  # noqa: E402
    from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework  # noqa: E402

    DEV = ReplicaGroup([list(range(POS * k, POS * k + POS)) for k in range(DEVICES)])
    HEAD = ReplicaGroup([list(range(j, N, POS)) for j in range(POS)])
    WORLD = ReplicaGroup([list(range(N))])

    @nki.jit
    def ergo_dec_device_check(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, attn_norm,
                              post_attn_norm, ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv, qn, kn, wo, gate,
                              router_bias, sh_up, sh_dn, sh_scale, gid, up_w, up_s, dn_w, dn_s, esc, d_up, d_dn, kst,
                              vst, kr, vr, rpos, ptab, dev=None, head=None, world=None):
        r = ergo_dec_layer_test(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, attn_norm,
                                post_attn_norm, ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv, qn, kn, wo, gate,
                                router_bias, sh_up, sh_dn, sh_scale, gid, up_w.view(nl.uint16), up_s,
                                dn_w.view(nl.uint16), dn_s, esc, d_up, d_dn, kst, vst, kr, vr, rpos, ptab=ptab,
                                dev=dev, head=head, is_global=IS_GLOBAL, is_moe=True, R=R, S=S, rsf=RSF, eps=EPS,
                                NS=NS, world=world)
        return r[0]

    _CACHE = {}

    def create(rank_id):
        d, j = divmod(rank_id, POS)
        if not _CACHE:
            _CACHE.update(rows=step_rows(), common=LH.common_weights(LAYER),
                          pos=[LH.position_weights(jj, LAYER, dense=False) for jj in range(POS)])
        z = np.zeros
        am, kdst, ridx = L.decode_step_meta(P0S, ptab2d(), R, d, S)
        gslot, own, lsrc = L.decode_slot_tables(SLOTS, R, DEVICES * NRS)
        cos, sin = L.decode_rope(P0S, THETA, R, S)
        tcol, cbias = L.decode_consts(S)
        a, b = rank_stores(d, j)
        if IS_GLOBAL:
            kst, vst = a, b
            kr = vr = z((NRS + 1, RING, D), BF16)
        else:
            kr, vr = a, b
            kst = vst = z((NPAGE, 1024, D), BF16)
        return dict(h=_CACHE["rows"][j * TR:(j + 1) * TR], rinfo=np.array([[d, j, 0, 0]], np.int32), am=am,
                    kdst=kdst, ridx=ridx, gslot=gslot, own=own, lsrc=lsrc, cos=cos, sin=sin, tcol=tcol, cbias=cbias,
                    bones=L.bones(), **_CACHE["common"], **_CACHE["pos"][j], **LH.expert_weights(rank_id, LAYER),
                    d_up=z((128, 128), BF16), d_dn=z((128, 128), BF16), kst=kst, vst=vst, kr=kr, vr=vr,
                    rpos=L.decode_ring_positions(P0S, R), ptab=ptab2d().reshape(-1, 1), dev=DEV, head=HEAD,
                    world=WORLD)

    def ref(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, attn_norm, post_attn_norm,
            ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv, qn, kn, wo, gate, router_bias, sh_up, sh_dn, sh_scale,
            gid, up_w, up_s, dn_w, dn_s, esc, d_up, d_dn, kst, vst, kr, vr, rpos, ptab, dev=None, head=None,
            world=None):
        return {"out": np.zeros((TR, H), np.float32)}  # placeholder: check_dec_device.py is the check

    def test_ergo_dec_device_check(test_manager, platform_target):
        CollectiveUnitTestFramework(test_manager, ergo_dec_device_check, ref, create, N).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1,
                                       nki_compilation_mode=NKICompilationMode.tracer),
            output_keys=["out"], rtol=1.0, atol=1e9,
            inference_args=InferenceArgs(collective_ranks=N, enable_determinism_check=False,
                                         num_runs=int(os.environ.get("ERGO_RUNS", "1")), profile_all_runs=False),
        )
