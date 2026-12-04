# SPDX-License-Identifier: Apache-2.0
"""List every collective an Ergo serving program issues, with its op, replica group and bytes a rank, by tracing the
program (ergo_prog_compile.py's builds, compile_to_bir only, no neuronx-cc, no device) with the nki.collectives calls
wrapped. Flags the sizes the trn2 runtime refuses or that no hardware probe has covered yet.

    ERGO_MX_DEQUANT=1 PYTHONPATH=$PWD python tools/kernels/ergo_cc_audit.py --target trn2 [--case seg_first ...]

trn2.48xlarge hardware probes (128 ranks, LNC1): all_to_all over the head group (16 ranks, one a device) fails above
16 MiB ("not a supported operation for mesh (op_type 7)"); all_to_all / all_gather / reduce_scatter over dev, head and
world ran at 32 MiB; all_reduce ran small only. Bytes are the sum of the call's srcs, a rank (the runtime's total_sz).
"""
from __future__ import annotations

import argparse
import collections
import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MIB = 1 << 20
HEAD_A2A_MAX = 16 * MIB     # head-group all_to_all: 16 MiB ran, 32 MiB refused
PROBED_MAX = 32 * MIB       # largest size probed for the other ops / groups
AR_PROBED = 1 * MIB         # all_reduce: only small sizes probed
OPS = ("all_to_all", "all_gather", "reduce_scatter", "all_reduce", "send", "recv", "collective_permute",
       "permute", "broadcast")

_ITEM = {"float32": 4, "fp32": 4, "int32": 4, "uint32": 4, "float16": 2, "bfloat16": 2, "bf16": 2, "int16": 2,
         "uint16": 2, "int8": 1, "uint8": 1, "float8": 1, "fp8": 1, "float64": 8, "int64": 8}


def _itemsize(dt) -> int:
    for a in ("itemsize", "nbytes"):
        v = getattr(dt, a, None)
        if isinstance(v, int) and v > 0:
            return v
    s = str(dt).lower()
    if "x4" in s:
        return 4 if "float8" in s else 2
    for k in sorted(_ITEM, key=len, reverse=True):
        if k in s:
            return _ITEM[k]
    raise ValueError(f"unknown dtype {dt!r}")


def _nbytes(t) -> int:
    n = 1
    for d in t.shape:
        n *= int(d)
    return n * _itemsize(t.dtype)


def _groups(rg):
    for a in ("groups", "replica_groups", "_groups", "group", "_replica_groups"):
        v = getattr(rg, a, None)
        if isinstance(v, (list, tuple)) and v:
            return [list(map(int, g)) for g in v]
    for v in vars(rg).values() if hasattr(rg, "__dict__") else ():
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
            return [list(map(int, g)) for g in v]
    nums = re.findall(r"\[([\d, ]+)\]", repr(rg))
    return [list(map(int, x.split(","))) for x in nums]


def _group_name(rg) -> str:
    g = _groups(rg)
    if not g:
        return f"?{rg!r}"[:60]
    g0, n = sorted(g[0]), len(g[0])
    if n == 128:
        return "world"
    if n == 8 and g0 == list(range(g0[0], g0[0] + 8)):
        return "dev"
    if n == 16 and all(b - a == 8 for a, b in zip(g0, g0[1:])):
        return "head"
    return f"{len(g)}x{n}:{g0[:4]}"


RECS: list = []


def _site() -> str:
    for fr in inspect.stack()[2:]:
        if "sglang_neuron" in fr.filename:
            p = fr.filename.replace(os.sep, "/")
            return f"{p[p.index('sglang_neuron'):]}:{fr.lineno} {fr.function}"
    return "?"


def _wrap(mod, name):
    f = getattr(mod, name)

    def w(*a, **k):
        try:
            srcs = k.get("srcs", a[0] if a else None)
            srcs = srcs if isinstance(srcs, (list, tuple)) else [srcs]
            rg = k.get("replica_group")
            RECS.append(dict(op=name, group=_group_name(rg) if rg is not None else "?", bytes=sum(map(_nbytes, srcs)),
                             shapes=[f"{tuple(int(d) for d in s.shape)} {s.dtype}" for s in srcs], site=_site()))
        except Exception as e:  # noqa: BLE001
            RECS.append(dict(op=name, group="?", bytes=-1, shapes=[], site=_site(), err=repr(e)[:200]))
        return f(*a, **k)
    w.__wrapped__ = f
    setattr(mod, name, w)


def verdict(r) -> str:
    b, op, g = r["bytes"], r["op"], r["group"]
    if b < 0:
        return "UNKNOWN"
    if op == "all_to_all" and g == "head" and b > HEAD_A2A_MAX:
        return "FAILS"
    if op == "all_reduce" and b > AR_PROBED:
        return "UNPROBED"
    if b > PROBED_MAX or g not in ("dev", "head", "world") or op not in ("all_to_all", "all_gather",
                                                                         "reduce_scatter", "all_reduce"):
        return "UNPROBED"
    return "ok"


def main(argv=None) -> int:
    import nki.collectives as ncc
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions

    import ergo_prog_compile as pc

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", default="trn2")
    ap.add_argument("--case", action="append", choices=sorted(pc.CASES))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ergo_cc_audit"))
    args = ap.parse_args(argv)
    for n in OPS:
        if hasattr(ncc, n):
            _wrap(ncc, n)
    worst = 0
    for name in args.case or ["seg_first", "seg_mid", "seg_small", "seg_resume", "first", "step64"]:
        RECS.clear()
        work = args.out / name
        work.mkdir(parents=True, exist_ok=True)
        try:
            kernel, inputs = pc.build(name)
            opts = CompileOptions(target=args.target, lnc=1, output_path=str(work / "file.neff"),
                                  artifacts_dir=str(work / "artifacts"))
            compile_to_bir(kernel_func=kernel, frontend=TracerFrontend(), inputs=inputs, compile_opts=opts)
            status = "traced"
        except Exception as err:  # noqa: BLE001
            status = f"trace failed: {type(err).__name__}: {err}"[:300]
            traceback.print_exc(limit=3)
        agg = collections.OrderedDict()
        for r in RECS:
            key = (r["op"], r["group"], r["bytes"], r["site"])
            agg.setdefault(key, dict(r, calls=0))["calls"] += 1
        rows = list(agg.values())
        bad = [r for r in rows if verdict(r) != "ok"]
        worst = max(worst, 2 if any(verdict(r) == "FAILS" for r in rows) else 1 if bad else 0)
        print(f"PROGRAM {name}: {status}; {len(RECS)} collective calls, {len(rows)} distinct; "
              f"FAILS {sum(verdict(r) == 'FAILS' for r in rows)}, UNPROBED {sum(verdict(r) == 'UNPROBED' for r in rows)}",
              flush=True)
        big = collections.Counter()
        for r in rows:
            big[(r["op"], r["group"])] = max(big[(r["op"], r["group"])], r["bytes"])
        print("  max bytes a rank by op/group: " + ", ".join(f"{o}/{g} {b / MIB:.2f}MiB" for (o, g), b in big.items()))
        for r in sorted(rows, key=lambda r: -r["bytes"]):
            v = verdict(r)
            if v != "ok" or r["bytes"] >= 8 * MIB:
                print(f"  {v:8s} {r['op']:14s} {r['group']:6s} {r['bytes'] / MIB:9.3f} MiB x{r['calls']:<4d} "
                      f"{r['site']}  {' + '.join(r['shapes'])[:120]}{'  ' + r['err'] if 'err' in r else ''}", flush=True)
        (work / "collectives.json").write_text(json.dumps(rows, indent=1))
    print(f"AUDIT {'FAILS' if worst == 2 else 'UNPROBED sizes present' if worst else 'all within probed limits'}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
