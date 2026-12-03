# SPDX-License-Identifier: Apache-2.0
"""Compare ergo_moe_device_check.py's hardware outputs with a numpy reference, rank by rank.

Usage: ERGO_CASE=prefill|decode [ERGO_T / ERGO_ROWS as the run] PYTHONPATH=<this repo>:<nki-library> \
    python tools/device/check_moe_device.py <infer_result dir> [--runs 2] [--ranks 128]

The reference is the expert MLP of each route on the device's experts with the full weights (all 8 ranks' slices,
decoded by kernels/experts_dq.py), with the kernels' roundings: up GEMM -> bf16, relu -> bf16, square -> bf16, down
GEMM -> bf16 o, sum of squares over the full H, y = bf16(o * rsqrt(ss / H + eps) * scale_e), times the route weight,
summed in fp32. Prints per rank the relative L2 error, the max abs error, NaN / Inf counts and whether execution 2
equals execution 1; exits 0 when every rank is within --tol (relative L2) and finite.
"""
import argparse
import os
import sys

import ml_dtypes
import numpy as np


def bf(a):
    return a.astype(ml_dtypes.bfloat16).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--ranks", type=int, default=128)
    ap.add_argument("--tol", type=float, default=2e-2)
    args = ap.parse_args(argv)

    # the test module's generators (same seeds); its harness imports are not needed here
    sys.modules.setdefault("pytest", type(sys)("pytest"))
    here = os.path.dirname(os.path.abspath(__file__))
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk", os.path.join(here, "ergo_moe_device_check.py"))
    src = open(spec.origin).read()
    head = src[:src.index("import ml_dtypes  # noqa: E402")]
    gen_src = src[src.index("N, DEVICES, POS = 128"):src.index("@nki.jit")]
    g = {}
    exec(head + "import ml_dtypes\nimport numpy as np\nclass ReplicaGroup:\n    def __init__(self, v): self.v = v\n"
         + gen_src, g)
    from sglang_neuron.models.ergo.kernels.experts_dq import dequant_matrix_reference as dqm

    NR, HS, H, POS, E, TOPK = g["NR"], g["HS"], g["H"], g["POS"], g["E"], g["TOPK"]
    x, mg = g["shared_inputs"]()
    x = x.astype(np.float32)
    w_r, id_r = mg[:, :TOPK], mg[:, TOPK:]
    eps = 1e-12
    worst, bad = 0.0, 0
    for d in range(args.ranks // POS):
        W = [g["rank_weights"](d * POS + j) for j in range(POS)]
        ref = np.zeros((POS, NR, HS), np.float32)
        for e in range(E):
            gid = 16 * d + e
            sel = id_r == gid
            rows = np.nonzero(sel.any(1))[0]
            if rows.size == 0:
                continue
            wt = (w_r * sel).sum(1)[rows]
            up = np.concatenate([dqm(W[j]["up_w"][e].view(np.uint16), W[j]["up_s"][e]) for j in range(POS)], axis=1)
            h = bf(bf(np.maximum(bf(x[rows] @ up), 0.0)) ** 2)
            del up
            os_ = []
            for j in range(POS):
                dn = dqm(W[j]["dn_w"][e].view(np.uint16), W[j]["dn_s"][e])
                os_.append(bf(h @ dn))
            ss = sum((o * o).sum(1) for o in os_)
            rstd = 1.0 / np.sqrt(ss / H + eps)
            for j in range(POS):
                y = bf(os_[j] * rstd[:, None] * W[j]["esc"][e][None])
                ref[j, rows] += y * wt[:, None]
        for j in range(POS):
            r = d * POS + j
            wdir = os.path.join(args.result_dir, f"output_worker_{r}")
            names = sorted((n for n in (os.listdir(wdir) if os.path.isdir(wdir) else ())
                            if n == "out" or (n.startswith("out.") and n[4:].isdigit())),
                           key=lambda n: int(n[4:] or 1) if n != "out" else 1)
            outs = [np.fromfile(os.path.join(wdir, n), dtype=np.float32).reshape(NR, HS) for n in names]
            if r == 0:
                print(f"rank 0 output files: {names}")
            o = outs[0] if outs else None
            if o is None:
                print(f"rank {r:3d}: no output")
                bad += 1
                continue
            nan, inf = int(np.isnan(o).sum()), int(np.isinf(o).sum())
            rel = float(np.linalg.norm(np.nan_to_num(o) - ref[j]) / max(np.linalg.norm(ref[j]), 1e-30))
            mx = float(np.nanmax(np.abs(o - ref[j])))
            same = f"{len(outs)} files, identical {all(np.array_equal(v, o) for v in outs[1:])}"
            worst = max(worst, rel)
            ok = nan == 0 and inf == 0 and rel <= args.tol
            bad += not ok
            if not ok or r % 16 == 0:
                print(f"rank {r:3d}: rel_l2 {rel:.3e} max_abs {mx:.3e} ref_norm {np.linalg.norm(ref[j]):.3e} "
                      f"nan {nan} inf {inf} runs_identical {same}{'' if ok else '  <-- BAD'}", flush=True)
    print(f"SUMMARY case={g['CASE']} ranks={args.ranks} bad={bad} worst_rel_l2={worst:.3e} tol={args.tol}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
