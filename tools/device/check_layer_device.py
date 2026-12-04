# SPDX-License-Identifier: Apache-2.0
"""Compare ergo_layer_device_check.py's hardware outputs with the reference layer(s), rank by rank.

Usage: ERGO_SN=<this repo> PYTHONPATH=<this repo> python tools/device/check_layer_device.py <infer_result dir> \
    --case pl_local|pl_global|pl_dense|seg

The reference is modeling_ergo.ErgoDecoderLayer's forward written out in torch (fp32 math, bf16 roundings where the
reference's bf16 branch rounds), on the full weights rebuilt from the per-rank operands the kernel took (the same
seeds): the 8 positions' qkv / o_proj / shared / dense slices, every device's experts decoded from MXFP4 by
kernels/experts_dq.py. Chunk 0 of a 16384-token prompt: positions 0 .. 16383, no prior. seg chains the segment's four
layers (local dense, local MoE, local MoE, global MoE), each on the reference's own previous output.

A row whose router top-8 nearly ties (8th minus 9th biased score <= --margin, in any MoE layer) may route differently
on the device; a rank is judged on its clear rows. Prints per rank the relative L2 error, the rows above 5e-2, NaN /
Inf counts, the error split by routing margin at several cutoffs, the margins of the worst clear rows, and a summary;
exits 0 when every rank is finite and within --tol.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def bf(t):
    return t.to(torch.bfloat16).to(torch.float32)


def rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def layer_ref(m, X, dqm, is_global, is_moe, layer=None, t0=0.0):
    """One layer on X [T, H] fp32 -> (out [T, H] fp32 torch, margin [T] numpy or None)."""
    H, D, NQ, T, POS, EPS = m.H, m.D, m.NQ, m.T, m.POS, m.EPS
    cw = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in m.common_weights(layer).items()}
    pw = [m.position_weights(j, layer, dense=not is_moe) for j in range(POS)]
    cat = lambda key, axis: torch.from_numpy(np.concatenate([np.asarray(p[key], np.float32) for p in pw], axis))  # noqa

    # ---------------- attention ----------------
    xn = bf(rms(X, cw["attn_norm"][0], EPS))
    qkv = [bf(xn @ torch.from_numpy(np.asarray(p["wqkv"], np.float32))) for p in pw]   # [T, 1280] per KV head j
    inv = 1.0 / m.THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
    ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)
    cos, sin = ang.cos().float(), ang.sin().float()                   # [T, 64] per pair

    def rope(x):                                                       # x [T, n, D] interleaved pairs
        x0, x1 = x[..., 0::2], x[..., 1::2]
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], -1).flatten(-2)

    sc = D ** -0.5
    attn = torch.empty(T, 64 * D)
    for j in range(POS):
        q = qkv[j][:, :NQ * D].reshape(T, NQ, D)
        k = qkv[j][:, NQ * D:(NQ + 1) * D].reshape(T, 1, D)
        v = qkv[j][:, (NQ + 1) * D:]
        q, k = bf(rms(q, cw["qn"][0], EPS)), bf(rms(k, cw["kn"][0], EPS))
        if not is_global:
            q, k = bf(rope(q)), bf(rope(k))
        k = k[:, 0]
        for h in range(NQ):
            qh = q[:, h]
            out = torch.empty(T, D)
            B = 512
            for q0 in range(0, T, B):
                k0 = 0 if is_global else max(0, q0 - 511)
                s = (qh[q0:q0 + B] @ k[k0:q0 + B].T) * sc
                qi = torch.arange(q0, q0 + B)[:, None]
                ki = torch.arange(k0, q0 + B)[None]
                mask = ki > qi
                if not is_global:
                    mask |= ki < qi - 511
                s = s.masked_fill(mask, float("-inf"))
                p = bf(torch.softmax(s, -1))
                out[q0:q0 + B] = p @ v[k0:q0 + B]
            attn[:, (j * NQ + h) * D:(j * NQ + h + 1) * D] = bf(out)
    o = bf(attn @ cat("wo", 0))
    del attn, qkv
    a = rms(o, cw["post_attn_norm"][0], EPS)
    h1 = cw["gres_attn"][0] * a + cw["gres_attn"][1] * X
    print(f"  layer {layer}: attention done {time.time() - t0:.0f}s", flush=True)
    return ffn_ref(m, h1, cw, pw, dqm, is_moe, layer, t0)


def ffn_ref(m, h1, cw, pw, dqm, is_moe, layer=None, t0=0.0):
    """The FFN half of a layer on h1 [T, H] -> (out [T, H] fp32 torch, router margin [T] numpy or None)."""
    T, H, EPS, POS = h1.shape[0], m.H, m.EPS, m.POS
    cat = lambda key, axis: torch.from_numpy(np.concatenate([np.asarray(p[key], np.float32) for p in pw], axis))  # noqa
    xf = bf(rms(h1, cw["ffn_norm"][0], EPS))
    margin = None
    if is_moe:
        logits = xf @ cw["gate"]
        s = torch.sigmoid(logits)
        biased = s + cw["router_bias"][0]
        top9 = biased.topk(m.TOPK + 1, dim=-1).values
        margin = (top9[:, m.TOPK - 1] - top9[:, m.TOPK]).numpy()      # 8th - 9th choice: a near tie can flip
        idx = biased.topk(m.TOPK, dim=-1).indices
        w = s.gather(1, idx)
        w = bf(w / (w.sum(-1, keepdim=True) + 1e-20) * m.RSF)
        moe = torch.zeros(T, H)
        for d in range(m.DEVICES):
            ew = [m.expert_weights(d * POS + j, layer) for j in range(POS)]
            for e in range(m.E):
                g = 16 * d + e
                sel = idx == g
                rows = sel.any(1).nonzero()[:, 0]
                if rows.numel() == 0:
                    continue
                wt = (w * sel).sum(1)[rows]
                up = torch.from_numpy(np.concatenate(
                    [dqm(ew[j]["up_w"][e].view(np.uint16), ew[j]["up_s"][e]) for j in range(POS)], 1))
                hh = bf(bf(torch.relu(bf(xf[rows] @ up))) ** 2)
                del up
                dn = torch.from_numpy(np.concatenate(
                    [dqm(ew[j]["dn_w"][e].view(np.uint16), ew[j]["dn_s"][e]) for j in range(POS)], 1))
                oe = bf(hh @ dn)
                esc = torch.from_numpy(np.concatenate([ew[j]["esc"][e] for j in range(POS)]))
                moe[rows] += bf(rms(oe, esc, EPS)) * wt[:, None]
        moe = bf(moe)
        hs = bf(bf(torch.relu(bf(xf @ cat("sh_up", 1)))) ** 2)
        sh = bf(rms(bf(hs @ cat("sh_dn", 0)), cw["sh_scale"][0], EPS))
        ffn = bf(moe + sh)
    else:
        hd = bf(bf(torch.relu(bf(xf @ cat("d_up", 1)))) ** 2)
        ffn = bf(hd @ cat("d_dn", 0))
    f = rms(ffn, cw["post_ffn_norm"][0], EPS)
    print(f"  layer {layer}: done {time.time() - t0:.0f}s", flush=True)
    return cw["gres_ffn"][0] * f + cw["gres_ffn"][1] * h1, margin


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir")
    ap.add_argument("--case", required=True, choices=["pl_local", "pl_global", "pl_dense", "seg"])
    ap.add_argument("--tol", type=float, default=3e-2)
    ap.add_argument("--margin", type=float, default=1e-3,
                    help="rows whose 8th and 9th biased router scores are closer than this count as near ties")
    args = ap.parse_args(argv)
    os.environ["ERGO_CASE"] = args.case
    os.environ["ERGO_NO_HARNESS"] = "1"
    torch.set_num_threads(os.cpu_count() or 8)
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("chk_layer", os.path.join(here, "ergo_layer_device_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from sglang_neuron.models.ergo.kernels.experts_dq import dequant_matrix_reference as dqm

    H = m.H
    t0 = time.time()
    X = torch.from_numpy(m.chunk_rows())
    if args.case == "seg":
        margin = None
        for li, (g, moe) in enumerate(m.SEG_LAYERS):
            X, mg = layer_ref(m, X, dqm, g, moe, layer=li, t0=t0)
            if mg is not None:
                margin = mg if margin is None else np.minimum(margin, mg)
    else:
        X, margin = layer_ref(m, X, dqm, m.IS_GLOBAL, m.IS_MOE, t0=t0)
    ref = X.numpy()
    print(f"reference done {time.time() - t0:.0f}s", flush=True)

    bad, worst = 0, 0.0
    rows_all, mg_all = [], []
    for r in range(m.N):
        wdir = os.path.join(args.result_dir, f"output_worker_{r}")
        names = sorted(n for n in (os.listdir(wdir) if os.path.isdir(wdir) else ()) if n.split(".")[0] == "out")
        if not names:
            print(f"rank {r:3d}: no output")
            bad += 1
            continue
        o_ = np.fromfile(os.path.join(wdir, names[0]), dtype=np.float32).reshape(m.TR, H)
        rf = ref[r * m.TR:(r + 1) * m.TR]
        nan, inf = int(np.isnan(o_).sum()), int(np.isinf(o_).sum())
        dif = np.nan_to_num(o_) - rf
        rel = float(np.linalg.norm(dif) / np.linalg.norm(rf))
        row = np.linalg.norm(dif, axis=1) / np.linalg.norm(rf, axis=1)
        if margin is not None:
            mg = margin[r * m.TR:(r + 1) * m.TR]
            rows_all.append(row)
            mg_all.append(mg)
            # a near-tie row may route differently on the device (fp32 rounding): judge the rank on its clear rows
            rel = float(np.sqrt(np.mean(row[mg > args.margin] ** 2))) if (mg > args.margin).any() else 0.0
        worst = max(worst, rel)
        ok = nan == 0 and inf == 0 and rel <= args.tol
        bad += not ok
        if not ok or r % 16 == 0:
            print(f"rank {r:3d}: rel_l2 {rel:.3e} rows>5e-2 {int((row > 5e-2).sum())}/{m.TR} max_row {row.max():.2e} "
                  f"nan {nan} inf {inf}{'' if ok else '  <-- BAD'}", flush=True)
    if rows_all:
        ra, ma = np.concatenate(rows_all), np.concatenate(mg_all)
        q = lambda a: " ".join(f"{p}%={np.percentile(a, p):.2e}" for p in (50, 99, 100)) if a.size else "-"  # noqa
        print(f"ROUTING rows>5e-2: {int((ra > 5e-2).sum())} of {ra.size}")
        for cut in sorted({args.margin, 1e-3, 3e-3, 5e-3, 1e-2}):
            te, ce = ra[ma <= cut], ra[ma > cut]
            print(f"ROUTING cut {cut:.0e}: near-tie {te.size} rows ({te.size / ra.size:.1%}) >5e-2 "
                  f"{int((te > 5e-2).sum())}; clear {ce.size} rows {q(ce)} >5e-2 {int((ce > 5e-2).sum())}")
        o = np.argsort(-np.where(ma > args.margin, ra, 0))[:12]
        print("ROUTING worst clear rows (err, margin): " +
              " ".join(f"({ra[i]:.2e},{ma[i]:.1e})" for i in o if ma[i] > args.margin and ra[i] > 5e-2))
    print(f"SUMMARY case={args.case} ranks={m.N} bad={bad} worst_rel_l2={worst:.3e} tol={args.tol}"
          f"{' (clear-routing rows, margin > %g)' % args.margin if rows_all else ''}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
