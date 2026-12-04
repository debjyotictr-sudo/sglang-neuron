# SPDX-License-Identifier: Apache-2.0
"""Probe NKI collectives over Ergo's replica groups on 128 ranks (LNC1), under nki-library's collective harness: does
the runtime execute them on this platform? One program runs the collectives of PROBE_OPS in order, e.g.
``ag:dev,ag:head,ag:world`` (ag all_gather, a2a all_to_all, ar all_reduce, rs reduce_scatter; dev = the 8 ranks of a
device, head = rank j of each of the 16 devices, world = all 128), each from a PROBE_ROWS x PROBE_COLS buffer (uint8
for ag / a2a, fp32 for ar / rs), each into its own destination. Returns the first 128 rows of the last destination.

    cp tools/device/cc_probe.py <nki-library>/test/integration/
    PROBE_OPS=ag:dev,ag:head,ag:world PYTHONPATH=$PWD/src:$PWD python -m pytest -c test/pytest.ini \
      -p test.utils.pytest_plugin test/integration/cc_probe.py --platform-target trn2 --test-mode compile-and-infer
"""
import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup

from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, NKICompilationMode
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

N, POS = 128, 8
GROUPS = {"dev": [list(range(POS * k, POS * k + POS)) for k in range(N // POS)],
          "head": [list(range(j, N, POS)) for j in range(POS)],
          "world": [list(range(N))]}
OPS = [tuple(s.split(":")) for s in os.environ.get("PROBE_OPS", "ag:dev").split(",")]
ROWS = int(os.environ.get("PROBE_ROWS", "256"))
COLS = int(os.environ.get("PROBE_COLS", "512"))
FLOAT = any(op in ("ar", "rs") for op, _ in OPS)
DT, NDT = (nl.float32, np.float32) if FLOAT else (nl.uint8, np.uint8)


def _rows_out(op, g):
    n = len(GROUPS[g][0])
    return {"ag": ROWS * n, "a2a": ROWS, "ar": ROWS, "rs": ROWS // n}[op]


OUT_ROWS = min(128, _rows_out(*OPS[-1]))


def _copy(dst, src, rows):
    for r0 in range(0, rows, 128):
        m = min(128, rows - r0)
        t = nl.ndarray((128, COLS), dtype=DT, buffer=nl.sbuf)[:m]
        nisa.dma_copy(dst=t, src=src[r0:r0 + m])
        nisa.dma_copy(dst=dst[r0:r0 + m], src=t)


@nki.jit
def cc_probe(x, dev=None, head=None, world=None):
    grp = {"dev": dev, "head": head, "world": world}
    src = nl.ndarray((ROWS, COLS), dtype=DT, buffer=nl.private_hbm, name="pr_src")
    _copy(src, x, ROWS)
    dst = None
    for i, (op, g) in enumerate(OPS):
        dst = nl.ndarray((_rows_out(op, g), COLS), dtype=DT, buffer=nl.private_hbm, name=f"pr_dst{i}")
        if op == "ag":
            ncc.all_gather(dsts=[dst], srcs=[src], replica_group=grp[g], collective_dim=0)
        elif op == "a2a":
            ncc.all_to_all(srcs=[src], dsts=[dst], replica_group=grp[g], collective_dim=0)
        elif op == "ar":
            ncc.all_reduce(srcs=[src], dsts=[dst], replica_group=grp[g], op=nl.add)
        else:
            ncc.reduce_scatter(srcs=[src], dsts=[dst], replica_group=grp[g], op=nl.add, collective_dim=0)
    out = nl.ndarray((OUT_ROWS, COLS), dtype=DT, buffer=nl.shared_hbm)
    _copy(out, dst, OUT_ROWS)
    return out


def create(rank_id):
    rng = np.random.default_rng(1000 + rank_id)
    x = rng.standard_normal((ROWS, COLS)).astype(NDT) if FLOAT else rng.integers(0, 256, (ROWS, COLS), dtype=np.uint8)
    return {"x": x, "dev": ReplicaGroup(GROUPS["dev"]), "head": ReplicaGroup(GROUPS["head"]),
            "world": ReplicaGroup(GROUPS["world"])}


def ref(x, dev=None, head=None, world=None):
    return {"out": np.zeros((OUT_ROWS, COLS), NDT)}


def test_cc_probe(test_manager, platform_target):
    CollectiveUnitTestFramework(test_manager, cc_probe, ref, create, N).run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1,
                                   nki_compilation_mode=NKICompilationMode.tracer),
        output_keys=["out"], rtol=1.0, atol=1e9,
        inference_args=InferenceArgs(collective_ranks=N, enable_determinism_check=False, num_runs=1,
                                     profile_all_runs=False),
    )
