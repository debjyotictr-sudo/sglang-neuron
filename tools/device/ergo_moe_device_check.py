# SPDX-License-Identifier: Apache-2.0
"""Hardware check of the Ergo routed experts on all 128 ranks (EP16 x TP8, LNC1): the prefill body
(kernels/moe_device.py moe_device_body, the T > SMALL_T path) or the decode body (decode/moe.py moe_decode_body), with
seeded random MXFP4 weights, activations and routing. Every rank returns its H-slice of the device's routed-expert sum;
``check_moe_device.py`` recomputes it in numpy (kernels/experts_dq.py's MXFP4 decode, the kernels' bf16 roundings) and
compares rank by rank.

Runs under nki-library's collective test harness (github.com/aws-neuron/nki-library at ad2f1b9), from its checkout:

    cp tools/device/ergo_moe_device_check.py <nki-library>/test/integration/
    cd <nki-library>
    ERGO_SN=<this repo> ERGO_CASE=prefill PYTHONPATH=$PWD/src:$PWD:<this repo> python -m pytest -c test/pytest.ini \
      -p test.utils.pytest_plugin test/integration/ergo_moe_device_check.py --platform-target trn2 \
      --test-mode compile-and-infer -rA -s
    python <this repo>/tools/device/check_moe_device.py <the run's infer_result dir> --case prefill

ERGO_CASE: ``prefill`` (T = ERGO_T rows, 2048 by default, every rank sees all of them, the large path) or ``decode``
(ERGO_ROWS rows, 4 by default). The harness's own comparison is a placeholder (rtol 1, atol 1e9);
check_moe_device.py is the check.
"""
import os
import sys
import types

import numpy as np

_SN = os.environ.get("ERGO_SN")
if _SN and "sglang_neuron" not in sys.modules:
    # sglang_neuron/__init__ pulls the serving stack; the kernels need only their own modules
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
import nki  # noqa: E402
import nki.language as nl  # noqa: E402
import pytest  # noqa: E402
from nki.collectives import ReplicaGroup  # noqa: E402

import nki.isa as nisa  # noqa: E402
from sglang_neuron.models.ergo.decode.moe import moe_decode_body  # noqa: E402
from sglang_neuron.models.ergo.kernels.moe_device import _zero_hbm, moe_device_body  # noqa: E402
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, NKICompilationMode  # noqa: E402
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework  # noqa: E402

N, DEVICES, POS = 128, 16, 8
H, E, P, NTH, ISL, NTI, HS = 8192, 16, 128, 16, 512, 8, 1024
TOPK, NEXP = 8, 256
CASE = os.environ.get("ERGO_CASE", "prefill")
T = int(os.environ.get("ERGO_T", "2048"))
ROWS = int(os.environ.get("ERGO_ROWS", "4"))
BP = 8 * max(1, (ROWS + 7) // 8)
NR = T if CASE == "prefill" else BP
C = int(os.environ.get("ERGO_C", "0")) or (-(-(T * TOPK + E * P + P) // 1024) * 1024)
BF16 = np.dtype(ml_dtypes.bfloat16)
DEV = ReplicaGroup([list(range(POS * k, POS * k + POS)) for k in range(DEVICES)])


def shared_inputs():
    """Rows and routing (identical on every rank): x [NR, H] bf16, meta [NR, 16] fp32 = [w_0..w_7 | id_0..id_7]."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((NR, H)).astype(BF16)
    ids = np.stack([rng.choice(NEXP, TOPK, replace=False) for _ in range(NR)]).astype(np.float32)
    w = rng.random((NR, TOPK)).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    if CASE == "decode":       # pad rows (>= ROWS) carry no route
        x[ROWS:] = 0
        w[ROWS:] = 0
        ids[ROWS:] = -1
    return x, np.concatenate([w, ids], axis=1).astype(np.float32)


def rank_weights(rank):
    """Rank (d, j)'s operands: its device's 16 experts' up I-slice j and down H-slice j (MXFP4 words + E8M0 scales)."""
    d, j = divmod(rank, POS)
    rng = np.random.default_rng(10_000 + rank)
    return dict(
        gid=(16 * d + np.arange(E, dtype=np.float32))[None],
        up_w=rng.integers(0, 1 << 16, size=(E, P, NTH, ISL), dtype=np.uint16).view(np.int16),
        up_s=rng.integers(118, 122, size=(E, 16, NTH, ISL), dtype=np.uint8),
        dn_w=rng.integers(0, 1 << 16, size=(E, P, NTI, HS), dtype=np.uint16).view(np.int16),
        dn_s=rng.integers(118, 122, size=(E, 16, NTI, HS), dtype=np.uint8),
        esc=rng.uniform(0.5, 1.5, size=(E, HS)).astype(np.float32),
    )


@nki.jit
def ergo_moe_device_check(x, mg, gid, up_w, up_s, dn_w, dn_s, esc, dev=None):
    if CASE == "prefill":
        e_full = nl.ndarray((T + P, HS), dtype=nl.float32, buffer=nl.private_hbm, name="chk_efull")
        _zero_hbm(e_full, nl.float32)
        flag_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        moe_device_body(x, mg, gid, up_w.view(nl.uint16), up_s, dn_w.view(nl.uint16), dn_s, esc, dev, POS, C, 1e-12,
                        e_full, flag_sb, None, tag="chk", small=False)
        out = nl.ndarray((T, HS), dtype=nl.float32, buffer=nl.shared_hbm)
        for r0 in range(0, T, P):
            t = nl.ndarray((P, HS), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=e_full[r0: r0 + P])
            nisa.dma_copy(dst=out[r0: r0 + P], src=t)
        return out
    out = nl.ndarray((BP, HS), dtype=nl.float32, buffer=nl.shared_hbm)
    moe_decode_body(x, mg, gid, up_w.view(nl.uint16), up_s, dn_w.view(nl.uint16), dn_s, esc, dev,
                    ROWS + ROWS % 2, 1e-12, out, "mc")
    return out


_SHARED = None


def create(rank_id):
    global _SHARED
    if _SHARED is None:
        _SHARED = shared_inputs()
    x, mg = _SHARED
    return dict(x=x, mg=mg, **rank_weights(rank_id), dev=DEV)


def ref(x, mg, gid, up_w, up_s, dn_w, dn_s, esc, dev=None):
    return {"out": np.zeros((NR, HS), np.float32)}  # placeholder: check_moe_device.py is the check


def test_ergo_moe_device_check(test_manager, platform_target):
    CollectiveUnitTestFramework(test_manager, ergo_moe_device_check, ref, create, N).run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1,
                                   nki_compilation_mode=NKICompilationMode.tracer),
        output_keys=["out"], rtol=1.0, atol=1e9,
        inference_args=InferenceArgs(collective_ranks=N, enable_determinism_check=False,
                                     num_runs=int(os.environ.get("ERGO_RUNS", "2")), profile_all_runs=False),
    )
