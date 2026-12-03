# SPDX-License-Identifier: Apache-2.0
"""Compile one whole Ergo layer (prefill: kernels/layer.py layer_body; decode: decode/layer.py decode_layer_body) for one
rank to a NEFF, no device (the path of tools/kernels/compile_smoke.py), at the per-rank shapes of the 128-rank layout.

    ERGO_MX_DEQUANT=1 PYTHONPATH=$PWD python tools/kernels/ergo_layer_compile.py --out DIR --target trn2 --case pl_local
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
    "pl_local": dict(kind="prefill", is_global=False, is_moe=True, CT=0),
    "pl_global": dict(kind="prefill", is_global=True, is_moe=True, CT=1),
    "pl_dense": dict(kind="prefill", is_global=False, is_moe=False, CT=0),
    "dl_local": dict(kind="decode", is_global=False, is_moe=True),
    "dl_global": dict(kind="decode", is_global=True, is_moe=True),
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
    import nki.isa as nisa
    import nki.language as nl
    import numpy as np
    from nki.collectives import ReplicaGroup

    from sglang_neuron.models.ergo.serve import layout as L

    c = CASES[name]
    bf16 = np.dtype(ml_dtypes.bfloat16)
    z = np.zeros
    W = _weights(np, bf16)
    M = L.meshes()
    grp = lambda k: ReplicaGroup([list(g) for g in M[k]])  # noqa: E731
    wkeys = list(W)

    if c["kind"] == "prefill":
        from sglang_neuron.models.ergo.kernels.layer import _copy_hbm, layer_body

        T, Tr, Tb = 16384, 128, 1024
        CT = c["CT"]
        C = L.prefill_moe_capacity(T)
        ins = dict(h=z((Tr, H), np.float32), rinfo=z((1, 4), np.int32), cos=z((Tb, 64), np.float32),
                   sin=z((Tb, 64), np.float32), **W, kst=z((CT + 1, Tb, 128), bf16), vst=z((CT + 1, Tb, 128), bf16),
                   tails=z((2, 512, 128), bf16))

        @nki.jit
        def kernel(h, rinfo, cos, sin, attn_norm, post_attn_norm, ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv,
                   qn, kn, wo, gate, router_bias, sh_up, sh_dn, sh_scale, gid, up_w, up_s, dn_w, dn_s, esc, d_up, d_dn,
                   kst, vst, tails):
            di = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=di, src=rinfo)
            G = dict(T=T, Tb=Tb, ndev=16, dev=grp("dev"), head=grp("head"), world=grp("world"), halo_pairs=None, cos=cos,
                     sin=sin, dev_i=di[0:1, 0:1], pos_i=di[0:1, 1:2], chunk_i=di[0:1, 2:3], CT=CT, ret_stores=False,
                     flags=[], cap=0)
            Wd = dict(attn_norm=attn_norm, post_attn_norm=post_attn_norm, ffn_norm=ffn_norm,
                      post_ffn_norm=post_ffn_norm, gres_attn=gres_attn, gres_ffn=gres_ffn, wqkv=wqkv, qn=qn, kn=kn,
                      wo=wo, gate=gate, router_bias=router_bias, rsf=2.8284271247461903, sh_up=sh_up, sh_dn=sh_dn,
                      sh_scale=sh_scale, gid=gid, up_w=up_w.view(nl.uint16), up_s=up_s, dn_w=dn_w.view(nl.uint16),
                      dn_s=dn_s, esc=esc, d_up=d_up, d_dn=d_dn, kst=kst, vst=vst, tails=tails)
            h_in = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.private_hbm, name="lt_hin")
            _copy_hbm(h_in, h, Tr, H, nl.float32)
            h2 = layer_body(h_in, Wd, G, c["is_global"], c["is_moe"], C, 1e-12, "L")
            out = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.shared_hbm)
            _copy_hbm(out, h2, Tr, H, nl.float32)
            return out

        return kernel, ins

    from sglang_neuron.models.ergo.decode.layer import (_dev_index, _flag_out, _load_bones, decode_layer_body)
    from sglang_neuron.models.ergo.decode.attn import build_biases, store_ns
    from sglang_neuron.models.ergo.kernels.layer import _copy_hbm

    Tr, R, S, NBS, C = 1, 1, 7, 8, 2176
    Bp = 8 * Tr
    ins = dict(h=z((Tr, H), np.float32), rinfo=z((1, 4), np.int32), am=z((R, 8), np.float32),
               kdst=z((Bp, 1), np.int32), ridx=z((Bp, 1), np.int32), gslot=z((R, 1), np.int32),
               own=z((16, 1), np.int32), lsrc=z((R, 1), np.int32), cos=z((Bp, 64), np.float32),
               sin=z((Bp, 64), np.float32), tcol=z((8 * S, 1), np.float32), cbias=z((8 * S, S), np.float32),
               bones=z((128, 128), np.float32), **W, kst=z((R, NBS, 512, 128), bf16), vst=z((R, NBS, 512, 128), bf16),
               kr=z((R + 1, 1024, 128), bf16), vr=z((R + 1, 1024, 128), bf16), rpos=z((R, 1024), np.float32))

    @nki.jit
    def kernel(h, rinfo, am, kdst, ridx, gslot, own, lsrc, cos, sin, tcol, cbias, bones, attn_norm, post_attn_norm,
               ffn_norm, post_ffn_norm, gres_attn, gres_ffn, wqkv, qn, kn, wo, gate, router_bias, sh_up, sh_dn,
               sh_scale, gid, up_w, up_s, dn_w, dn_s, esc, d_up, d_dn, kst, vst, kr, vr, rpos):
        G = dict(Bp=Bp, R=R, S=S, eps=1e-12, C=C, dev=grp("dev"), head=grp("head"), cos=cos, sin=sin, flags=[],
                 meta=dict(am=am, kdst=kdst, ridx=ridx, gslot=gslot, own=own, lsrc=lsrc),
                 consts=dict(tcol=tcol, cbias=cbias), d_sb=_dev_index(rinfo), bones=_load_bones(bones, Tr),
                 world=grp("world"), moe=None)
        Wd = dict(attn_norm=attn_norm, post_attn_norm=post_attn_norm, ffn_norm=ffn_norm, post_ffn_norm=post_ffn_norm,
                  gres_attn=gres_attn, gres_ffn=gres_ffn, wqkv=wqkv, qn=qn, kn=kn, wo=wo, gate=gate,
                  router_bias=router_bias, rsf=2.8284271247461903, sh_up=sh_up, sh_dn=sh_dn, sh_scale=sh_scale,
                  gid=gid, up_w=up_w.view(nl.uint16), up_s=up_s, dn_w=dn_w.view(nl.uint16), dn_s=dn_s, esc=esc,
                  d_up=d_up, d_dn=d_dn)
        st = dict(k=kst, v=vst) if c["is_global"] else dict(k=kr, v=vr, rpos=rpos)
        lb, gb = build_biases(G["meta"], G["consts"], rpos, G["d_sb"], R, S, 8, store_ns(kst), "bb")
        G["meta"].update(lbias=lb, gbias=gb)
        h_in = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.private_hbm, name="dl_hin")
        _copy_hbm(h_in, h, Tr, H, nl.float32)
        h2 = decode_layer_body(h_in, Wd, G, st, c["is_global"], c["is_moe"], "D")
        out = nl.ndarray((Tr, H), dtype=nl.float32, buffer=nl.shared_hbm)
        _copy_hbm(out, h2, Tr, H, nl.float32)
        return out

    return kernel, ins


def compile_case(name: str, out_dir: Path, target: str) -> dict:
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    rec = {"case": f"ergo_layer_{name}", "target": target}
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
