# SPDX-License-Identifier: Apache-2.0
"""Compile the Ergo prefill attention (kernels/attn_block.py: projections, q/k norm, RoPE, attention_cte, o_proj) for one
attention-TP rank to a NEFF, no device (same path as tools/kernels/compile_smoke.py). Per-rank shapes of the 128-rank
layout: H = 8192, nq = 8 query heads + 1 KV head of d = 128, a 1024-token block.

    PYTHONPATH=$PWD python tools/kernels/ergo_attn_compile.py --out DIR --target trn2 --case local --case global
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

CASES = {"local": dict(rope=True, window=512, S=512), "global": dict(rope=False, window=0, S=2048)}


def build(name: str):
    import ml_dtypes
    import nki
    import nki.isa as nisa
    import nki.language as nl
    import numpy as np

    from sglang_neuron.models.ergo.kernels.attn_block import attn_core_oproj_body, attn_proj_body

    c = CASES[name]
    bf16 = np.dtype(ml_dtypes.bfloat16)
    L, H, nq, d, S = 1024, 8192, 8, 128, c["S"]

    @nki.jit
    def kernel(x, w_qkv, q_norm_w, k_norm_w, cos, sin, k_prior, v_prior, prior_len, w_o):
        q_hbm, k_blk, v_blk = attn_proj_body(x, w_qkv, q_norm_w, k_norm_w, cos, sin, c["rope"], 1e-12)
        pul = nl.ndarray((1,), dtype=nl.int32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=pul.reshape((1, 1)), src=prior_len)
        out = nl.ndarray((L, H), dtype=nl.float32, buffer=nl.shared_hbm)
        attn = nl.ndarray((nq, L, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        attn_core_oproj_body(q_hbm, k_blk, v_blk, k_prior, v_prior, pul, w_o, c["window"], out, attn)
        return out

    z = np.zeros
    return kernel, {
        "x": z((L, H), bf16), "w_qkv": z((H, (nq + 2) * d), bf16), "q_norm_w": z((1, d), np.float32),
        "k_norm_w": z((1, d), np.float32), "cos": z((L, d // 2), np.float32), "sin": z((L, d // 2), np.float32),
        "k_prior": z((1, d, S), bf16), "v_prior": z((1, S, d), bf16), "prior_len": z((1, 1), np.int32),
        "w_o": z((nq * d, H), bf16),
    }


def compile_case(name: str, out_dir: Path, target: str) -> dict:
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    rec = {"case": f"ergo_attn_{name}", "target": target}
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
