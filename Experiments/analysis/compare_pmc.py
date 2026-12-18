#!/usr/bin/env python3
"""
Compare rocprofv3 hardware counters (counter_collection.csv) of one kernel
between two or more profiled runs, e.g. before/after.

    python3 analysis/compare_pmc.py profiles/pmc_moments/weak_1x/N1/{before,after}_graph_no_nccl/trace \
        [--kernel cellAwareMoment] [--skip 4] [--cells 262144] [--pcl-per-cell 448]

Per run it prints, for every counter: the mean value per dispatch (first
--skip dispatches dropped: setup and warm-up), and that value per wave, per
cell and per particle when --cells / --pcl-per-cell are given. It also prints
the register/scratch columns that rocprofv3 records for each dispatch.
Plain Python 3, no extra packages.
"""
import argparse
import collections
import csv
import glob
import os


def load(trace_dir, kernel, skip):
    files = sorted(glob.glob(os.path.join(trace_dir, "*counter_collection.csv")))
    if not files:
        raise SystemExit(f"{trace_dir}: no *counter_collection.csv")
    per_disp = collections.defaultdict(dict)   # dispatch -> counter -> value
    info = {}
    for row in csv.DictReader(open(files[0])):
        if kernel not in row["Kernel_Name"]:
            continue
        d = int(row["Dispatch_Id"])
        per_disp[d][row["Counter_Name"]] = per_disp[d].get(row["Counter_Name"], 0.0) + float(row["Counter_Value"])
        if not info:
            info = {k: row.get(k, "?") for k in ("Grid_Size", "Workgroup_Size", "VGPR_Count", "Accum_VGPR_Count",
                                                  "SGPR_Count", "Scratch_Size", "LDS_Block_Size")}
    disps = sorted(per_disp)[skip:]
    if not disps:
        raise SystemExit(f"{trace_dir}: no dispatches of '{kernel}' after skipping {skip}")
    counters = sorted({c for d in disps for c in per_disp[d]})
    mean = {c: sum(per_disp[d].get(c, 0.0) for d in disps) / len(disps) for c in counters}
    return mean, info, len(disps)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dirs", nargs="+")
    ap.add_argument("--kernel", default="cellAwareMoment")
    ap.add_argument("--skip", type=int, default=4, help="first dispatches to drop (setup)")
    ap.add_argument("--cells", type=float, default=0, help="cells per dispatch (for per-cell values)")
    ap.add_argument("--pcl-per-cell", type=float, default=0, help="particles per cell per species")
    a = ap.parse_args()

    runs = []
    for d in a.trace_dirs:
        mean, info, n = load(d, a.kernel, a.skip)
        label = os.path.relpath(d).replace("/trace", "").split("/")[-1]
        runs.append((label, mean, info, n))

    print(f"kernel matching '{a.kernel}'")
    for label, _, info, n in runs:
        print(f"  {label:28s} dispatches used {n:3d}  " + "  ".join(f"{k}={v}" for k, v in info.items()))

    counters = sorted({c for _, m, _, _ in runs for c in m})
    base = runs[0][1]
    print(f"\n{'counter':22s}" + "".join(f"{lab[:20]:>22s}" for lab, *_ in runs) + "   ratio last/first")
    for c in counters:
        vals = [m.get(c, float('nan')) for _, m, _, _ in runs]
        ratio = vals[-1] / vals[0] if vals[0] else float('nan')
        print(f"{c:22s}" + "".join(f"{v:22.4g}" for v in vals) + f"   {ratio:8.3f}")

    waves = {lab: m.get("SQ_WAVES") for lab, m, _, _ in runs}
    if all(waves.values()):
        print(f"\nper wave (one wave = one cell in cellAwareMomentKernel)")
        for c in counters:
            if c == "SQ_WAVES":
                continue
            vals = [m.get(c, 0) / waves[lab] for lab, m, _, _ in runs]
            print(f"{c:22s}" + "".join(f"{v:22.2f}" for v in vals))
    if a.cells and a.pcl_per_cell:
        npcl = a.cells * a.pcl_per_cell
        print(f"\nper particle ({npcl:.4g} particles per dispatch)")
        for c in counters:
            vals = [m.get(c, 0) / npcl for _, m, _, _ in runs]
            print(f"{c:22s}" + "".join(f"{v:22.3f}" for v in vals))


if __name__ == "__main__":
    main()
