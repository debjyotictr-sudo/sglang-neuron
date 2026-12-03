# SPDX-License-Identifier: Apache-2.0
"""Compile an Ergo prefill segment (kernels/layer.py ergo_segment, serve=True, 4 layers) or a decode step (decode/step.py
ergo_dec_step, layers 0..3 with the device head) for one rank to a NEFF, no device (the path of tools/kernels/compile_smoke.py), at the per-rank shapes of the 128-rank layout.

    ERGO_MX_DEQUANT=1 PYTHONPATH=$PWD python tools/kernels/ergo_prog_compile.py --out DIR --target trn2 --case pl_local
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

H = 8192
CASES = {
    "seg_first": dict(kind="segment", dense_first=True, CT=0, T=16384),
    "seg_mid": dict(kind="segment", dense_first=False, CT=1, T=16384),
    "seg_small": dict(kind="segment", dense_first=False, CT=0, T=8192),
    "seg_resume": dict(kind="segment", dense_first=False, CT=1, T=4096, resume=True),
    "step4": dict(kind="step", NL=4),
    "step64": dict(kind="step", NL=64),
    "first": dict(kind="first"),
}


def _weights(np, bf16, dense_dims=True):
    z = np.zeros
    return dict(
        attn_norm=z((1, H), np.float32), post_attn_norm=z((1, H), np.float32), ffn_norm=z((1, H), np.float32),
        post_ffn_norm=z((1, H), np.float32), gres_attn=z((2, H), np.float32), gres_ffn=z((2, H), np.float32),
        wqkv=z((H, 1280), bf16), qn=z((1, 128), np.float32), kn=z((1, 128), np.float32), wo=z((1024, H), bf16),
        gate=z((H, 256), bf16), router_bias=z((1, 256), np.float32), sh_up=z((H, 1024), bf16), sh_dn=z((1024, H), bf16),
        sh_scale=z((1, H), np.float32), gid=z((1, 16), np.float32),
        up_w=z((16, 128, 16, 512), np.int16), up_s=z((16, 16, 16, 512), np.uint8),
        dn_w=z((16, 128, 8, 1024), np.int16), dn_s=z((16, 16, 8, 1024), np.uint8), esc=z((16, 1024), np.float32),
        d_up=z((H, 4096), bf16), d_dn=z((4096, H), bf16))


def build(name: str):
    import ml_dtypes
    import nki
    import nki.language as nl
    import numpy as np
    from nki.collectives import ReplicaGroup

    from sglang_neuron.models.ergo.serve import layout as L

    c = CASES[name]
    bf16 = np.dtype(ml_dtypes.bfloat16)
    z = np.zeros
    M = L.meshes()
    grp = lambda k: ReplicaGroup([list(g) for g in M[k]])  # noqa: E731
    W = _weights(np, bf16)
    NPAGE, NRS = 3, 1

    def u16(t):
        return t.view(nl.uint16) if t.dtype == nl.int16 else t

    if c["kind"] == "segment":
        from sglang_neuron.models.ergo.kernels.layer import ergo_segment

        T = c["T"]
        Tr, Tb, resume = 128, T // 16, c.get("resume", False)      # h: 128 rows (the small / resume programs pad)
        CT, df = c["CT"], c["dense_first"]
        C = L.prefill_moe_capacity(T)
        keys = [k for k in W if k not in ("d_up", "d_dn")]
        ins = dict(h=z((Tr, H), np.float32), rinfo=z((1, 8), np.int32), cos=z((Tb, 64), np.float32),
                   sin=z((Tb, 64), np.float32))
        for k in keys:
            ins["s_" + k] = np.zeros((4,) + W[k].shape, W[k].dtype)
        ins.update(d_up=W["d_up"] if df else z((128, 128), bf16), d_dn=W["d_dn"] if df else z((128, 128), bf16),
                   kst=z((16, NPAGE, 1024, 128), bf16), vst=z((16, NPAGE, 1024, 128), bf16),
                   tails=z((48, NPAGE, 2, 512, 128), bf16), kr=z((48, NRS + 1, 1024, 128), bf16),
                   vr=z((48, NRS + 1, 1024, 128), bf16), ptab=z((4, 1), np.int32))

        @nki.jit
        def kernel(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm, s_gres_attn,
                   s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up, s_sh_dn, s_sh_scale, s_gid,
                   s_up_w, s_up_s, s_dn_w, s_dn_s, s_esc, d_up, d_dn, kst, vst, tails, kr, vr, ptab):
            r = ergo_segment(h, rinfo, cos, sin, s_attn_norm, s_post_attn_norm, s_ffn_norm, s_post_ffn_norm,
                             s_gres_attn, s_gres_ffn, s_wqkv, s_qn, s_kn, s_wo, s_gate, s_router_bias, s_sh_up,
                             s_sh_dn, s_sh_scale, s_gid, u16(s_up_w), s_up_s, u16(s_dn_w), s_dn_s, s_esc, d_up, d_dn,
                             kst, vst, tails, kr=kr, vr=vr, ptab=ptab, dev=grp("dev"), head=grp("head"),
                             world=grp("world"), dense_first=df, T=T, C=C, CT=CT, serve=True, Cap=0, resume=resume)
            return r[0], r[1]

        return kernel, ins

    if c["kind"] == "first":
        from sglang_neuron.models.ergo.decode.first import ergo_first_token

        ins = dict(h=z((128, H), np.float32), rinfo=z((1, 8), np.int32), final_norm=z((1, H), np.float32),
                   w_head=z((H, 2048), bf16), bones=z((128, 128), np.float32))

        @nki.jit
        def kernel(h, rinfo, final_norm, w_head, bones):
            return ergo_first_token(h, rinfo, final_norm, w_head, bones, dev=grp("dev"), world=grp("world"),
                                    T=16384)

        return kernel, ins

    from sglang_neuron.models.ergo.decode.step import ergo_dec_step

    R, S, MAXC, NL = 1, 1, 2, c["NL"]
    NG, NLOC = NL // 4, NL - NL // 4
    Tr, Bp, C, NS = 1, 8, 2176, 2048
    ins = dict(h=z((Tr, H), np.float32), rinfo=z((1, 4), np.int32), am=z((R, 8), np.float32),
               kdst=z((Bp, 1), np.int32), ridx=z((Bp, 1), np.int32), gslot=z((R, 1), np.int32),
               own=z((16 * NRS, 1), np.int32), lsrc=z((R, 1), np.int32), cos=z((Bp, 64), np.float32),
               sin=z((Bp, 64), np.float32), tcol=z((8 * S, 1), np.float32), cbias=z((8 * S, S), np.float32),
               bones=z((128, 128), np.float32))
    for k in W:
        if k not in ("d_up", "d_dn"):
            ins["w_" + k] = np.zeros((NL,) + W[k].shape, W[k].dtype)
    ins.update(d_up=W["d_up"], d_dn=W["d_dn"], kst=z((NG, NPAGE + 1, 1024, 128), bf16),
               vst=z((NG, NPAGE + 1, 1024, 128), bf16), kr=z((NLOC, NRS + 1, 1024, 128), bf16),
               vr=z((NLOC, NRS + 1, 1024, 128), bf16), rpos=z((R, 1024), np.float32),
               final_norm=z((1, H), np.float32), w_head=z((H, 2048), bf16), ptab=z((R * MAXC, 1), np.int32))

    @nki.jit
    def kernel(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, w_attn_norm,
               w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn, w_wo,
               w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, w_up_w, w_up_s, w_dn_w, w_dn_s, w_esc,
               d_up, d_dn, kst, vst, kr, vr, rpos, final_norm, w_head, ptab):
        r = ergo_dec_step(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, w_attn_norm,
                          w_post_attn_norm, w_ffn_norm, w_post_ffn_norm, w_gres_attn, w_gres_ffn, w_wqkv, w_qn, w_kn,
                          w_wo, w_gate, w_router_bias, w_sh_up, w_sh_dn, w_sh_scale, w_gid, u16(w_up_w), w_up_s,
                          u16(w_dn_w), w_dn_s, w_esc, d_up, d_dn, kst, vst, kr, vr, rpos, final_norm=final_norm,
                          w_head=w_head, ptab=ptab, dev=grp("dev"), head=grp("head"), world=grp("world"), L0=0,
                          L1=NL, R=R, S=S, C=C, ret_state=False, NS=NS)
        return r[0], r[2]

    return kernel, ins


def compile_case(name: str, out_dir: Path, target: str) -> dict:
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    rec = {"case": f"ergo_prog_{name}", "target": target}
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
        rec.update(status="failed", error=f"{type(err).__name__}: {err}"[:900], traceback=" | ".join(l.strip() for l in traceback.format_exc().splitlines() if "sglang_neuron" in l or "Error" in l)[-1800:])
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
