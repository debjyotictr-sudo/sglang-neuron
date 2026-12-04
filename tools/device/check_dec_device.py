# SPDX-License-Identifier: Apache-2.0
"""Compare ergo_dec_device_check.py's hardware outputs with the reference decode layer, rank by rank.

Usage: ERGO_SN=<this repo> PYTHONPATH=<this repo> python tools/device/check_dec_device.py <infer_result dir> \
    --case dl_local|dl_global

The reference: the R step rows through modeling_ergo.ErgoDecoderLayer's math in torch (check_layer_device.py's
numerics), attention of each new token over its request's cached K / V (the arrays ergo_dec_device_check.py laid
into the stores) plus its own key: global all positions 0 .. p0, local p0 - 511 .. p0. Rank (d, j) returns step row
j (Tr = 1); every device returns every row, so all 16 copies of a row are checked. A row whose router top-8 nearly
ties is reported apart.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir")
    ap.add_argument("--case", required=True, choices=["dl_local", "dl_global"])
    ap.add_argument("--tol", type=float, default=3e-2)
    ap.add_argument("--margin", type=float, default=1e-3)
    args = ap.parse_args(argv)
    os.environ["ERGO_CASE"] = args.case
    os.environ["ERGO_NO_HARNESS"] = "1"
    m = _load("chk_dec", "ergo_dec_device_check.py")
    cl = _load("chk_layer_ref", "check_layer_device.py")
    from sglang_neuron.models.ergo.kernels.experts_dq import dequant_matrix_reference as dqm
    bf, rms = cl.bf, cl.rms
    LH = m.LH
    H, D, NQ, POS, EPS = m.H, m.D, m.NQ, m.POS, m.EPS
    R, LAYER = m.R, m.LAYER

    cw = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in LH.common_weights(LAYER).items()}
    pw = [LH.position_weights(j, LAYER, dense=False) for j in range(POS)]
    X = torch.from_numpy(m.step_rows()[:R])                         # the real rows
    xn = bf(rms(X, cw["attn_norm"][0], EPS))
    inv = 1.0 / m.THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
    pos = torch.tensor(m.P0S, dtype=torch.float32)
    ang = torch.outer(pos, inv.float())                              # the step's angles (f32, decode_rope)
    cos, sin = ang.cos(), ang.sin()

    def rope(x):                                                     # x [R, n, D]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], -1).flatten(-2)

    sc = D ** -0.5
    attn = torch.empty(R, 64 * D)
    for j in range(POS):
        qkv = bf(xn @ torch.from_numpy(np.asarray(pw[j]["wqkv"], np.float32)))
        q = qkv[:, :NQ * D].reshape(R, NQ, D)
        k = qkv[:, NQ * D:(NQ + 1) * D].reshape(R, 1, D)
        v = bf(qkv[:, (NQ + 1) * D:])
        q, k = bf(rms(q, cw["qn"][0], EPS)), bf(rms(k, cw["kn"][0], EPS))
        if not m.IS_GLOBAL:
            q, k = bf(rope(q)), bf(rope(k))
        for i, p0 in enumerate(m.P0S):
            Kc, Vc = (torch.from_numpy(np.asarray(t, np.float32)) for t in m.cache_kv(j, i))
            lo = 0 if m.IS_GLOBAL else max(0, p0 - 511)
            Kall = torch.cat([Kc[lo:p0], k[i]], 0)
            Vall = torch.cat([Vc[lo:p0], v[i:i + 1]], 0)
            s = (q[i] @ Kall.T) * sc                                   # [NQ, keys]
            p = bf(torch.softmax(s, -1))
            attn[i, j * NQ * D:(j + 1) * NQ * D] = bf(p @ Vall).reshape(-1)
    o = bf(attn @ torch.from_numpy(np.concatenate([np.asarray(p["wo"], np.float32) for p in pw], 0)))
    a = rms(o, cw["post_attn_norm"][0], EPS)
    h1 = cw["gres_attn"][0] * a + cw["gres_attn"][1] * X
    out, margin = cl.ffn_ref(LH, h1, cw, pw, dqm, True, LAYER)
    ref = out.numpy()
    print("reference done; router margins of the rows: " + " ".join(f"{x:.1e}" for x in margin), flush=True)

    bad, worst, spread = 0, 0.0, 0.0
    for i in range(R):
        tie = margin[i] <= args.margin
        copies = []
        for d in range(m.DEVICES):
            r = d * POS + i                                            # rank (d, j = i) holds row i
            wdir = os.path.join(args.result_dir, f"output_worker_{r}")
            names = sorted(n for n in (os.listdir(wdir) if os.path.isdir(wdir) else ()) if n.split(".")[0] == "out")
            if not names:
                print(f"row {i} rank {r:3d}: no output")
                bad += 1
                continue
            o_ = np.fromfile(os.path.join(wdir, names[0]), dtype=np.float32).reshape(m.TR, H)[0]
            copies.append(o_)
            nan, inf = int(np.isnan(o_).sum()), int(np.isinf(o_).sum())
            rel = float(np.linalg.norm(np.nan_to_num(o_) - ref[i]) / np.linalg.norm(ref[i]))
            ok = nan == 0 and inf == 0 and (rel <= args.tol or tie)
            if not tie:
                worst = max(worst, rel)
            bad += not ok
            if not ok or d == 0:
                print(f"row {i} (p0 {m.P0S[i]}) rank {r:3d}: rel_l2 {rel:.3e} nan {nan} inf {inf} margin "
                      f"{margin[i]:.1e}{' (near tie)' if tie else ''}{'' if ok else '  <-- BAD'}", flush=True)
        if len(copies) > 1:
            c = np.stack(copies)
            spread = max(spread, float(np.abs(c - c[0]).max()))
    print(f"SUMMARY case={args.case} rows={R} ranks={R * m.DEVICES} bad={bad} worst_rel_l2={worst:.3e} "
          f"tol={args.tol} max_cross_device_diff={spread:.2e}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
