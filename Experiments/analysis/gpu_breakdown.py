#!/usr/bin/env python3
"""
Wall-clock GPU time per kernel category and per cycle, from rocprofv3
kernel_trace.csv files (plain Python 3, no extra packages).

"Wall-clock" means the union of kernel intervals: kernels of the 4 species
that run at the same time on different queues are counted once, unlike
kernel_stats.csv, which adds them up.

Usage:
    python3 analysis/gpu_breakdown.py TRACE_DIR [TRACE_DIR ...] [--skip 5]
    e.g.
    python3 analysis/gpu_breakdown.py profiles/main/weak_1x/N1/{before,after}_graph_no_nccl/trace

Columns: cyc = cycle length, busy = GPU busy, idle = cyc - busy, then one
column per category; extra columns show single kernels named with --kernel.
"""
import argparse
import csv
import glob
import os
import re

CATEGORIES = [
    ("moments", r"cellAwareMoment|momentKernel"),
    ("sort", r"cell_sort_"),
    ("mover", r"moverKernel|exitingKernel|compactParticles|injectionKernel|scatterAoSToSoA"),
    ("rccl", r"ncclDevKernel|ncclKernel"),
    ("halo", r"k_batch(Un)?Pack|k_batchAdd|k_batchDouble|PackCorners|UnpackCorners"),
    ("reduce", r"norm2Reduce|batchedDotNorm|k_dot|k_norm"),
    ("field", r"^void k_|^k_|gpuBC|perfectConductor|gpuPackField"),
    ("memset", r"__amd_rocclr"),
]


def category(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def union_ms(intervals):
    total, cs, ce = 0, None, None
    for s, e in sorted(intervals):
        if ce is None or s > ce:
            if ce is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        total += ce - cs
    return total / 1e6


def analyze(trace_dir, skip, extra, species):
    files = sorted(glob.glob(os.path.join(trace_dir, "*kernel_trace.csv")))
    if not files:
        print(f"{trace_dir}: no kernel_trace.csv")
        return
    rows = list(csv.DictReader(open(files[0])))
    k = [(r["Kernel_Name"], int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in rows]
    # one cycle = from one batch of moverKernel launches to the next
    starts = sorted(t for n, t, _ in k if n.startswith("moverKernel"))[::species]
    if len(starts) <= skip + 1:
        print(f"{trace_dir}: too few cycles ({len(starts)})")
        return
    t0, t1 = starts[skip], starts[-1]
    n = len(starts) - 1 - skip
    w = [x for x in k if t0 <= x[1] < t1]

    def u(pred):
        return union_ms([(a, b) for nm, a, b in w if pred(nm)]) / n

    cyc = (t1 - t0) / 1e6 / n
    busy = u(lambda nm: True)
    vals = [u(lambda nm, c=c: category(nm) == c) for c, _ in CATEGORIES]
    vals += [u(lambda nm, e=e: e in nm) for e in extra]
    label = os.path.relpath(trace_dir).replace("/trace", "")[-55:]
    print(f"{label:55s} {n:3d} {cyc:7.1f} {busy:7.1f} {cyc - busy:6.1f} "
          + " ".join(f"{v:8.1f}" for v in vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dirs", nargs="+")
    ap.add_argument("--skip", type=int, default=5, help="warm-up cycles to skip")
    ap.add_argument("--species", type=int, default=4, help="moverKernel launches per cycle")
    ap.add_argument("--kernel", action="append", default=["sorted_indices", "scatter_partial"],
                    help="extra single-kernel column (substring of the name); repeatable")
    a = ap.parse_args()
    cols = [c for c, _ in CATEGORIES] + a.kernel
    print(f"{'run':55s} {'n':>3s} {'cyc':>7s} {'busy':>7s} {'idle':>6s} "
          + " ".join(f"{c[:8]:>8s}" for c in cols) + "   (ms per cycle)")
    for d in a.trace_dirs:
        analyze(d, a.skip, a.kernel, a.species)


if __name__ == "__main__":
    main()
