# SPDX-License-Identifier: Apache-2.0
"""Compile the Ergo decode routed-expert body (decode/moe.py moe_decode_body) for one rank to a NEFF, no device.

Same path as tools/kernels/compile_smoke.py (nki.compiler.driver.compile_to_bir + neuronx-cc), at the per-rank shapes of
the 128-rank layout: H = 8192, 16 experts a device, I-slice 512, H-slice 1024, MXFP4 words (uint16). The expert path is
chosen by ERGO_MX_DEQUANT (1: trn2 dequantise + bf16 matmul, 0: the MX matmul of trn3); a target "trn2" needs 1.

    ERGO_MX_DEQUANT=1 PYTHONPATH=$PWD python tools/kernels/ergo_moe_decode_compile.py --out DIR --target trn2 --rows 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


def build(rows: int):
    import ml_dtypes
    import nki
    import nki.language as nl
    import numpy as np
    from nki.collectives import ReplicaGroup

    from sglang_neuron.models.ergo.decode.moe import moe_decode_body
    from sglang_neuron.models.ergo.serve import layout as L

    bf16 = np.dtype(ml_dtypes.bfloat16)
    H, E, P, NTH, ISL, NTI, HS = 8192, 16, 128, 16, 512, 8, 1024
    Bp = 8 * max(1, (rows + 7) // 8)
    dev = L.meshes()["dev"]

    @nki.jit
    def kernel(x_blk, mg, gid, up_w, up_s, dn_w, dn_s, esc):
        out = nl.ndarray((Bp, HS), dtype=nl.float32, buffer=nl.shared_hbm)
        grp = ReplicaGroup([list(g) for g in dev])
        moe_decode_body(x_blk, mg, gid, up_w.view(nl.uint16), up_s, dn_w.view(nl.uint16), dn_s, esc, grp,
                        rows + rows % 2, 1e-12, out, "mc")
        return out

    z = np.zeros
    return kernel, {
        "x_blk": z((Bp, H), bf16), "mg": z((Bp, 16), np.float32), "gid": z((1, E), np.float32),
        "up_w": z((E, P, NTH, ISL), np.int16), "up_s": z((E, 16, NTH, ISL), np.uint8),
        "dn_w": z((E, P, NTI, HS), np.int16), "dn_s": z((E, 16, NTI, HS), np.uint8),
        "esc": z((E, HS), np.float32),
    }


def compile_case(rows: int, out_dir: Path, target: str) -> dict:
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    rec = {"case": f"ergo_moe_decode_rows{rows}", "target": target}
    work = out_dir / rec["case"]
    work.mkdir(parents=True, exist_ok=True)
    try:
        kernel, inputs = build(rows)
        opts = CompileOptions(target=target, lnc=1, output_path=str(work / "file.neff"),
                              artifacts_dir=str(work / "artifacts"))
        if hasattr(opts, "disable_backend_optimizations"):
            opts = opts.disable_backend_optimizations()
        t0 = time.monotonic()
        bir = compile_to_bir(kernel_func=kernel, frontend=TracerFrontend(), inputs=inputs, compile_opts=opts)
        t1 = time.monotonic()
        args = [s.name for s in bir.descriptor.input_specs]
        outs = [s.name for s in bir.descriptor.output_specs]
        compiled = compile_bir_to_neff(opts, bir, [], args, outs)
        t2 = time.monotonic()
        neff = Path(compiled.neff_path)
        rec.update(status="ok", trace_s=round(t1 - t0, 2), neuronx_cc_s=round(t2 - t1, 2),
                   neff_bytes=neff.stat().st_size if neff.exists() else None)
    except Exception as err:  # noqa: BLE001 -- report every case
        rec.update(status="failed", error=f"{type(err).__name__}: {err}"[:1500], traceback=traceback.format_exc()[-3000:])
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", default="trn2")
    ap.add_argument("--rows", type=int, action="append", help="decode rows B (default 4)")
    args = ap.parse_args(argv)
    failed = 0
    for rows in args.rows or [4]:
        rec = compile_case(rows, args.out, args.target)
        failed += rec["status"] != "ok"
        print(json.dumps(rec), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
