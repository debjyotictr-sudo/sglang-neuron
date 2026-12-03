# SPDX-License-Identifier: Apache-2.0
"""Compile the Ergo prefill routed experts (kernels/moe_device.py ergo_moe_device) for one rank to a NEFF, no device
(same path as tools/kernels/compile_smoke.py). Per-rank shapes of the 128-rank layout: H = 8192, 16 experts a device,
I-slice 512, H-slice 1024, MXFP4 words (uint16), the 8 ranks of a device as the replica group.

    ERGO_MX_DEQUANT=1 PYTHONPATH=$PWD python tools/kernels/ergo_moe_prefill_compile.py --out DIR --target trn2 --case small
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

CASES = {"small": dict(T=1024, C=4096, small=True), "large": dict(T=2048, C=4096, small=False)}


def build(name: str):
    import ml_dtypes
    import nki
    import nki.language as nl
    import numpy as np
    from nki.collectives import ReplicaGroup

    from sglang_neuron.models.ergo.kernels.moe_device import moe_device_body, _zero_hbm
    from sglang_neuron.models.ergo.serve import layout as L

    c = CASES[name]
    bf16 = np.dtype(ml_dtypes.bfloat16)
    H, E, P, NTH, ISL, NTI, HS = 8192, 16, 128, 16, 512, 8, 1024
    T = c["T"]
    dev = L.meshes()["dev"]

    @nki.jit
    def kernel(xg, mg, gid, up_w, up_s, dn_w, dn_s, esc):
        grp = ReplicaGroup([list(g) for g in dev])
        e_full = nl.ndarray((T + P, HS), dtype=nl.float32, buffer=nl.private_hbm, name="efull")
        _zero_hbm(e_full, nl.float32)
        flag_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        moe_device_body(xg, mg, gid, up_w.view(nl.uint16), up_s, dn_w.view(nl.uint16), dn_s, esc, grp, 8, c["C"],
                        1e-12, e_full, flag_sb, None, tag="emd", small=c["small"])
        out = nl.ndarray((T, HS), dtype=nl.float32, buffer=nl.shared_hbm)
        for r0 in range(0, T, P):
            t = nl.ndarray((P, HS), dtype=nl.float32, buffer=nl.sbuf)
            import nki.isa as nisa
            nisa.dma_copy(dst=t, src=e_full[r0: r0 + P])
            nisa.dma_copy(dst=out[r0: r0 + P], src=t)
        return out

    z = np.zeros
    return kernel, {
        "xg": z((T, H), bf16), "mg": z((T, 16), np.float32), "gid": z((1, E), np.float32),
        "up_w": z((E, P, NTH, ISL), np.int16), "up_s": z((E, 16, NTH, ISL), np.uint8),
        "dn_w": z((E, P, NTI, HS), np.int16), "dn_s": z((E, 16, NTI, HS), np.uint8),
        "esc": z((E, HS), np.float32),
    }


def compile_case(name: str, out_dir: Path, target: str) -> dict:
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    rec = {"case": f"ergo_moe_prefill_{name}", "target": target}
    work = out_dir / rec["case"]
    work.mkdir(parents=True, exist_ok=True)
    try:
        kernel, inputs = build(name)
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
    except Exception as err:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(err).__name__}: {err}"[:1500], traceback=traceback.format_exc()[-2500:])
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", default="trn2")
    ap.add_argument("--case", action="append", choices=sorted(CASES))
    args = ap.parse_args(argv)
    failed = 0
    for name in args.case or sorted(CASES):
        rec = compile_case(name, args.out, args.target)
        failed += rec["status"] != "ok"
        print(json.dumps(rec), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
