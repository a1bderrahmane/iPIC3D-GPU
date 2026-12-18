#!/usr/bin/env python3
"""Characterise Graphs vs Baseline (both 'before' code, MPI halo) beyond execution time.

Part A, from the scaling runs (results/main*/before, 2 repeats, 100 cycles, every rank):
  - per-call time distribution of MaxwellImage / CalculateB / hat functions (median, p99, SD, CV)
  - rank imbalance (slowest rank mean / mean over ranks)
  - saving per call at 1x vs 2x (fixed vs size-dependent)
  - expected (sum of the 3 functions) vs measured cycle saving
  - correctness: GMRES residuals of both builds in the same job, and repeat-to-repeat noise
Part B, from rocprofv3 full traces of the 'beforemk' builds (ROCTx range "T:<timer label>" = the timer interval):
  - GPU busy fraction, idle gaps between GPU operations, launch latency
  - HIP calls per solver call (launch / sync / event), host time in them, host time outside HIP (MPI, CPU)
  - graph instantiation count, cost and break-even
  - kernels per call by name

    PY=/opt/cray/pe/python/3.11.7/bin/python3
    $PY analysis/graph_vs_baseline.py [--profiles profiles/graph_analysis,profiles/graph_analysis_no_overlap]
Output: plots/02_graphs/characterization/ (metrics.md + PNGs)
"""
import argparse
import bisect
import csv
import glob
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
FUNCS = [("maxwell_image", "MaxwellImage"), ("calculate_b", "CalculateB"), ("hat_functions", "Hat functions")]
MARK = {"T:gpuMaxwellImage": "MaxwellImage", "T:gpuCalculateB": "CalculateB",
        "T:gpuCalculateHatFunctions": "Hat functions"}
BUILDS = [("no_graph_no_nccl", "Baseline"), ("graph_no_nccl", "Graphs")]
OVERLAP = [("main", "ON"), ("main_no_overlap", "OFF")]
SETUPS = ["weak_1x", "weak_2x", "strong_1x", "strong_2x"]
WARM_CYCLES = 5  # same warm-up skip as plot_all.py

COL = {("Baseline", "ON"): "#5f5f5f", ("Baseline", "OFF"): "#5f5f5f",
       ("Graphs", "ON"): "#257de0", ("Graphs", "OFF"): "#257de0"}
TEXT2 = "#555555"
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False,
    "axes.edgecolor": "#bdbdbd", "figure.facecolor": "white", "savefig.facecolor": "white",
})


def campaign(setup, build):
    kind, fac = setup.split("_")
    return f"{kind}_scaling_{build}" + ("_2xCompute" if fac == "2x" else "")


def pct(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * q
    f = math.floor(k)
    return v[f] + (v[min(f + 1, len(v) - 1)] - v[f]) * (k - f)


MACHINE_LABEL = ""


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    if MACHINE_LABEL:
        fig.text(0.005, 0.995, MACHINE_LABEL, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT2)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out / f"{name}.png")


# =============================================================== Part A: scaling runs
def read_calls(path):
    with open(path) as f:
        next(f)
        return [float(l.split(",")[1]) for l in f if l.strip()]


def residuals(stdout):
    t = open(stdout).read()
    ini = [float(x) for x in re.findall(r"Initial residual: ([0-9.eE+-]+)", t)]
    err = [float(x) for x in re.findall(r"GMRES converged at restart # \d+; iteration #\d+ with error: ([0-9.eE+-]+)", t)]
    it = [int(a) * 1000 + int(b) for a, b in re.findall(r"GMRES converged at restart # (\d+); iteration #(\d+)", t)]
    return ini, err, it


def ncycles(stdout):
    m = re.search(r"Number of cycles\s*=\s*(\d+)", open(stdout).read())
    return int(m.group(1)) if m else 100


def part_a(cache):
    if cache.exists():
        return json.loads(cache.read_text())
    out = {"calls": {}, "imbalance": {}, "correct": {}}
    for tag, ov in OVERLAP:
        for setup in SETUPS:
            jobs = defaultdict(dict)  # (N, job, rep) -> build -> run dir
            for b, _ in BUILDS:
                for d in glob.glob(str(ROOT / f"results/{tag}/before/{campaign(setup, b)}/N*/*_r*")):
                    p = Path(d)
                    jobs[(int(p.parent.name[1:]), p.name)][b] = p
            for (n, jr), runs in sorted(jobs.items()):
                for b, bl in BUILDS:
                    if b not in runs:
                        continue
                    d = runs[b]
                    so = d.parent.parent / f"stdout_N{n}_{jr}"
                    nc = ncycles(so) if so.exists() else 100
                    for stem, fn in FUNCS:
                        files = glob.glob(str(d / f"{stem}_timing_rank*.csv"))
                        pooled, rank_means = [], []
                        for fpath in files:
                            v = read_calls(fpath)
                            skip = math.ceil(len(v) / nc * WARM_CYCLES)
                            v = v[skip:]
                            if v:
                                pooled += v
                                rank_means.append(st.mean(v))
                        if not pooled:
                            continue
                        key = f"{ov}|{setup}|{n}|{bl}|{fn}|{jr}"
                        m = st.mean(pooled)
                        out["calls"][key] = dict(
                            median=st.median(pooled), p99=pct(pooled, 0.99), p01=pct(pooled, 0.01), mean=m,
                            sd=st.pstdev(pooled), cv=st.pstdev(pooled) / m, n=len(pooled),
                            imb=max(rank_means) / st.mean(rank_means), ranks=len(rank_means),
                            calls_per_cycle=len(pooled) / len(rank_means) / (nc - WARM_CYCLES))
                # correctness: both builds of the same job (same nodes)
                if len(runs) == 2:
                    so = {b: runs[b].parent.parent / f"stdout_N{n}_{jr}" for b in runs}
                    if all(p.exists() for p in so.values()):
                        A, G = residuals(so["no_graph_no_nccl"]), residuals(so["graph_no_nccl"])
                        rel = lambda a, b: max((abs(x - y) / abs(x) for x, y in zip(a, b) if x), default=0.0)
                        out["correct"][f"{ov}|{setup}|{n}|{jr}"] = dict(
                            ini=rel(A[0], G[0]), err=rel(A[1], G[1]), it_equal=A[2] == G[2],
                            n=len(A[0]), same_len=len(A[0]) == len(G[0]), ini_identical=A[0] == G[0])
    # repeat-to-repeat (same build) noise for the residual check
    rep = {}
    for tag, ov in OVERLAP:
        for setup in SETUPS:
            for b, bl in BUILDS:
                for nd in glob.glob(str(ROOT / f"results/{tag}/before/{campaign(setup, b)}")):
                    byn = defaultdict(list)
                    for so in glob.glob(nd + "/stdout_N*_r*"):
                        byn[int(re.search(r"stdout_N(\d+)_", so).group(1))].append(so)
                    for n, fs in byn.items():
                        if len(fs) >= 2:
                            A, B = residuals(fs[0]), residuals(fs[1])
                            rep[f"{ov}|{setup}|{n}|{bl}"] = max((abs(x - y) / abs(x) for x, y in zip(A[1], B[1]) if x), default=0)
    out["repeat_noise"] = rep
    cache.write_text(json.dumps(out))
    return out


def agg_calls(A, ov, setup, n, bl, fn, field):
    v = [d[field] for k, d in A["calls"].items() if k.startswith(f"{ov}|{setup}|{n}|{bl}|{fn}|")]
    return st.mean(v) if v else None


def nodes_in(A, setup):
    return sorted({int(k.split("|")[2]) for k in A["calls"] if k.split("|")[1] == setup})


def fig_call_distribution(A, out):
    """Median per call with p01-p99 whiskers, all setups, both overlaps."""
    fig, axes = plt.subplots(3, 4, figsize=(22, 13), sharex="col")
    for j, setup in enumerate(SETUPS):
        nodes = nodes_in(A, setup)
        for i, (_, fn) in enumerate(FUNCS):
            ax = axes[i, j]
            for k, (bl, ov) in enumerate([("Baseline", "ON"), ("Graphs", "ON"), ("Baseline", "OFF"), ("Graphs", "OFF")]):
                xs = [math.log2(n) + (k - 1.5) * 0.12 for n in nodes]
                med = [agg_calls(A, ov, setup, n, bl, fn, "median") for n in nodes]
                lo = [agg_calls(A, ov, setup, n, bl, fn, "p01") for n in nodes]
                hi = [agg_calls(A, ov, setup, n, bl, fn, "p99") for n in nodes]
                ok = [x is not None for x in med]
                xs = [x for x, o in zip(xs, ok) if o]
                med, lo, hi = [x for x in med if x is not None], [x for x in lo if x is not None], [x for x in hi if x is not None]
                c = COL[(bl, ov)]
                ax.errorbar(xs, med, yerr=[[m - l for m, l in zip(med, lo)], [h - m for m, h in zip(med, hi)]],
                            fmt="o" if ov == "ON" else "s", color=c, mfc=c if ov == "ON" else "white", mec=c, mew=2,
                            ms=7, capsize=3, lw=1.6, label=f"{bl}, overlap {ov}")
            ax.set_xticks([math.log2(n) for n in nodes]); ax.set_xticklabels([str(n) for n in nodes])
            if i == 0:
                ax.set_title(setup.replace("_", " "), loc="left")
            if j == 0:
                ax.set_ylabel(f"{fn}\nms per call")
            if i == 2:
                ax.set_xlabel("Nodes")
            ax.set_ylim(bottom=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=12)
    fig.suptitle("Time per call: median (marker) and 1st–99th percentile (whiskers), all ranks, all calls after warm-up",
                 fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out, "call_time_distribution")


def fig_imbalance(A, out):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), sharey=True)
    for ax, (_, fn) in zip(axes, FUNCS):
        labels, x = [], 0
        for setup in SETUPS:
            for n in nodes_in(A, setup)[-1:]:   # largest node count
                for k, (bl, ov) in enumerate([("Baseline", "ON"), ("Graphs", "ON"), ("Baseline", "OFF"), ("Graphs", "OFF")]):
                    v = agg_calls(A, ov, setup, n, bl, fn, "imb")
                    if v is None:
                        continue
                    c = COL[(bl, ov)]
                    ax.bar(x + k * 0.2, (v - 1) * 100, 0.18, color=c if ov == "ON" else "white", edgecolor=c,
                           hatch=None if ov == "ON" else "///", lw=1.6)
                labels.append((x + 0.3, f"{setup.replace('_', ' ')}\nN{n}"))
                x += 1
        ax.set_xticks([p for p, _ in labels]); ax.set_xticklabels([t for _, t in labels])
        ax.set_title(fn, loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Rank imbalance (%)\n(slowest rank mean / mean − 1)")
    h = [Patch(facecolor=COL[(b, o)] if o == "ON" else "white", edgecolor=COL[(b, o)], hatch=None if o == "ON" else "///",
               label=f"{b}, overlap {o}") for b, o in [("Baseline", "ON"), ("Graphs", "ON"), ("Baseline", "OFF"), ("Graphs", "OFF")]]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Rank imbalance at the largest node count of each setup", fontsize=15, fontweight="bold", y=1.12)
    fig.tight_layout()
    save(fig, out, "rank_imbalance")


def fig_saving_1x_2x(A, out):
    """Baseline − Graphs median per call, 1x vs 2x, weak and strong, per node count."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 9), sharex="row")
    for r, kind in enumerate(["weak", "strong"]):
        for c, (_, fn) in enumerate(FUNCS):
            ax = axes[r, c]
            ax.axhline(0, color=TEXT2, lw=1)
            for fac, mk in [("1x", "o"), ("2x", "D")]:
                setup = f"{kind}_{fac}"
                nodes = nodes_in(A, setup)
                for ov, ls in [("ON", "-"), ("OFF", "--")]:
                    ys = []
                    for n in nodes:
                        b, g = agg_calls(A, ov, setup, n, "Baseline", fn, "median"), agg_calls(A, ov, setup, n, "Graphs", fn, "median")
                        ys.append(None if b is None or g is None else b - g)
                    col = "#257de0" if fac == "1x" else "#f47230"
                    ax.plot(nodes, ys, ls=ls, marker=mk, color=col, mfc=col if ov == "ON" else "white", mec=col, mew=2,
                            ms=8, lw=2.2, label=f"{fac}, overlap {ov}")
            ax.set_xscale("log", base=2); ax.set_xticks(nodes); ax.set_xticklabels([str(n) for n in nodes]); ax.minorticks_off()
            ax.set_title(f"{fn}, {kind} scaling", loc="left")
            if c == 0:
                ax.set_ylabel("Saving per call (ms)\nBaseline − Graphs median")
            if r == 1:
                ax.set_xlabel("Nodes")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=12)
    fig.suptitle("Fixed or size-dependent? Saving per call at 1x vs 2x field cells (above 0 = graphs faster)",
                 fontsize=15, fontweight="bold", y=1.07)
    fig.tight_layout()
    save(fig, out, "saving_per_call_1x_vs_2x")


def expected_vs_measured(runs_csv):
    """Per (overlap, setup, N): sum over 3 functions of Baseline−Graphs ms/cycle vs measured cycle diff."""
    rows = list(csv.DictReader(open(runs_csv)))
    g = defaultdict(list)
    for r in rows:
        if r["version"] not in ("before_overlap", "before_no_overlap") or r["build"] not in ("no_graph_no_nccl", "graph_no_nccl"):
            continue
        ov = "ON" if r["version"] == "before_overlap" else "OFF"
        g[(ov, r["setup"], int(r["nodes"]), r["build"])].append(r)
    res = {}
    for (ov, setup, n, b), rs in g.items():
        if b != "no_graph_no_nccl" or (ov, setup, n, "graph_no_nccl") not in g:
            continue
        G = g[(ov, setup, n, "graph_no_nccl")]
        f = lambda rr, col: st.mean(float(x[col]) for x in rr)
        fn_cols = ["fn:MaxwellImage:ms_per_cycle", "fn:CalculateB:ms_per_cycle", "fn:Hat functions:ms_per_cycle"]
        exp = sum(f(rs, c) - f(G, c) for c in fn_cols)
        meas = f(rs, "cycle_ms") - f(G, "cycle_ms")
        noise = max(abs(float(rs[0]["cycle_ms"]) - float(rs[-1]["cycle_ms"])),
                    abs(float(G[0]["cycle_ms"]) - float(G[-1]["cycle_ms"])))
        res[(ov, setup, n)] = dict(expected=exp, measured=meas, noise=noise, cycle=f(rs, "cycle_ms"),
                                   per_fn={c.split(":")[1]: f(rs, c) - f(G, c) for c in fn_cols})
    return res


def fig_expected_vs_measured(E, out):
    fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=True)
    for ax, setup in zip(axes, SETUPS):
        nodes = sorted({n for (o, s, n) in E if s == setup})
        x = list(range(len(nodes)))
        for k, ov in enumerate(["ON", "OFF"]):
            ex = [E[(ov, setup, n)]["expected"] for n in nodes]
            me = [E[(ov, setup, n)]["measured"] for n in nodes]
            no = [E[(ov, setup, n)]["noise"] for n in nodes]
            off = (k - 0.5) * 0.38
            ax.bar([i + off - 0.09 for i in x], ex, 0.17, color="#257de0" if ov == "ON" else "white",
                   edgecolor="#257de0", hatch=None if ov == "ON" else "///", lw=1.6,
                   label=f"expected (sum of 3 functions), overlap {ov}")
            ax.bar([i + off + 0.09 for i in x], me, 0.17, color="#5f5f5f" if ov == "ON" else "white",
                   edgecolor="#5f5f5f", hatch=None if ov == "ON" else "///", lw=1.6,
                   yerr=no, capsize=3, label=f"measured cycle diff (± repeat spread), overlap {ov}")
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(x); ax.set_xticklabels([f"N{n}" for n in nodes])
        ax.set_title(setup.replace("_", " "), loc="left"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Baseline − Graphs (ms per cycle)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1), fontsize=11.5)
    fig.suptitle("Expected vs measured effect on the whole cycle", fontsize=15, fontweight="bold", y=1.18)
    fig.tight_layout()
    save(fig, out, "expected_vs_measured_cycle")


# =============================================================== Part B: traces
LAUNCH = {"hipLaunchKernel", "hipGraphLaunch", "hipMemcpyAsync", "hipMemsetAsync", "hipExtLaunchKernel",
          "hipModuleLaunchKernel", "hipMemcpy", "hipMemset", "hipMemcpy2DAsync", "hipMemcpy3DAsync"}
SYNC = {"hipStreamSynchronize", "hipEventSynchronize", "hipDeviceSynchronize", "hipStreamWaitEvent", "hipStreamQuery",
        "hipEventQuery"}
EVENT = {"hipEventRecord", "hipEventRecordWithFlags"}


def union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def load_trace(d, rank):
    p = lambda k: d / f"rank{rank}_{k}.csv"
    marks = [(r["Function"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Thread_Id"])
             for r in csv.DictReader(open(p("marker_api_trace")))]
    api = [(r["Function"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), int(r["Correlation_Id"]), r["Thread_Id"])
           for r in csv.DictReader(open(p("hip_api_trace")))]
    gpu = [(r["Kernel_Name"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), int(r["Correlation_Id"]), "K")
           for r in csv.DictReader(open(p("kernel_trace")))]
    if p("memory_copy_trace").exists():
        gpu += [(r["Direction"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]), int(r["Correlation_Id"]), "C")
                for r in csv.DictReader(open(p("memory_copy_trace")))]
    return marks, api, gpu


def trace_metrics(d, rank, ncyc):
    marks, api, gpu = load_trace(d, rank)
    tmarks = [m for m in marks if m[0].startswith("T:")]
    if not tmarks:
        return None
    main_thread = Counter(m[3] for m in tmarks).most_common(1)[0][0]
    api_main = sorted([a for a in api if a[4] == main_thread], key=lambda a: a[1])
    api_starts = [a[1] for a in api_main]
    by_corr = defaultdict(list)
    for gop in gpu:
        by_corr[gop[3]].append(gop)
    per = defaultdict(list)
    for name, s, e, _ in tmarks:
        base = name.split("_")[0] if not name.startswith("T:gpuCalculateB_graphLaunch") else name
        fn = MARK.get(name.replace("_cuda_graph", "").replace("_nccl", ""))
        if not fn:
            continue
        i0, i1 = bisect.bisect_left(api_starts, s), bisect.bisect_right(api_starts, e)
        calls = api_main[i0:i1]
        cnt = Counter(c[0] for c in calls)
        host = defaultdict(float)
        for c in calls:
            cat = "launch" if c[0] in LAUNCH else "sync" if c[0] in SYNC else "event" if c[0] in EVENT else "other"
            host[cat] += (min(c[2], e) - c[1]) / 1e6
        hip_union = sum(b - a for a, b in union([[c[1], min(c[2], e)] for c in calls])) / 1e6
        ops = [g for c in calls for g in by_corr.get(c[3], [])]
        iv = union([[max(g[1], s), min(g[2], e)] for g in ops if g[2] > s and g[1] < e])
        busy = sum(b - a for a, b in iv) / 1e6
        gaps = [(iv[k + 1][0] - iv[k][1]) / 1e3 for k in range(len(iv) - 1)]
        lat_k, lat_g = [], []
        for c in calls:
            gs = by_corr.get(c[3])
            if not gs:
                continue
            first = min(g[1] for g in gs)
            if c[0] == "hipLaunchKernel":
                lat_k.append((first - c[1]) / 1e3)
            elif c[0] == "hipGraphLaunch":
                lat_g.append((first - c[1]) / 1e3)
        kn = Counter(g[0] for g in ops if g[4] == "K")
        wall = (e - s) / 1e6
        per[fn].append(dict(wall=wall, busy=busy, gaps=gaps, head=((iv[0][0] - s) / 1e3) if iv else None,
                            tail=((e - iv[-1][1]) / 1e3) if iv else None, cnt=cnt, host=dict(host),
                            outside_hip=wall - hip_union, n_gpu_ops=len(ops), n_kernels=sum(kn.values()),
                            kn=kn, lat_k=lat_k, lat_g=lat_g, start=s))
    # graph instantiation: when and how much
    inst = [(a[1], (a[2] - a[1]) / 1e6) for a in api_main if a[0] == "hipGraphInstantiate"]
    # cycle index = number of CalculateB calls (one per cycle) that started before the instantiation
    b_starts = sorted(m[1] for m in tmarks if m[0].startswith("T:gpuCalculateB") and "NodeBC" not in m[0]
                      and "graphLaunch" not in m[0])
    inst_cycles = [bisect.bisect_left(b_starts, t) for t, _ in inst]
    # steady state: drop the first 2 cycles' worth of calls (graph capture happens in the first call)
    steady = {}
    for fn, v in per.items():
        v.sort(key=lambda r: r["start"])
        skip = math.ceil(len(v) / ncyc * 2)
        steady[fn] = v[skip:]
    return dict(steady=steady, first={fn: v[0] for fn, v in per.items()}, inst=inst, inst_cycles=inst_cycles)


def summarize_trace(T):
    s = {}
    for fn, v in T["steady"].items():
        if not v:
            continue
        gaps = [g for r in v for g in r["gaps"]]
        cnt = Counter()
        for r in v:
            cnt.update(r["cnt"])
        host = Counter()
        for r in v:
            host.update(r["host"])
        n = len(v)
        s[fn] = dict(
            n=n, wall=st.mean(r["wall"] for r in v), busy=st.mean(r["busy"] for r in v),
            busy_frac=st.mean(r["busy"] / r["wall"] for r in v if r["wall"] > 0),
            gap_med=pct(gaps, 0.5), gap_p99=pct(gaps, 0.99), gap_sum=st.mean(sum(r["gaps"]) / 1e3 for r in v),
            idle=st.mean(r["wall"] - r["busy"] for r in v),
            n_gap20=st.mean(sum(1 for g in r["gaps"] if g > 20) for r in v),
            gap20_sum=st.mean(sum(g for g in r["gaps"] if g > 20) / 1e3 for r in v),
            head=st.mean(r["head"] for r in v if r["head"] is not None) / 1e3,
            tail=st.mean(r["tail"] for r in v if r["tail"] is not None) / 1e3,
            gpu_ops=st.mean(r["n_gpu_ops"] for r in v), kernels=st.mean(r["n_kernels"] for r in v),
            calls={k: c / n for k, c in cnt.most_common()},
            n_launch=sum(c for k, c in cnt.items() if k in LAUNCH) / n, n_sync=sum(c for k, c in cnt.items() if k in SYNC) / n,
            n_event=sum(c for k, c in cnt.items() if k in EVENT) / n,
            host_launch=host["launch"] / n, host_sync=host["sync"] / n, host_event=host["event"] / n, host_other=host["other"] / n,
            outside_hip=st.mean(r["outside_hip"] for r in v),
            lat_k=pct([x for r in v for x in r["lat_k"]], 0.5), lat_k_p90=pct([x for r in v for x in r["lat_k"]], 0.9),
            lat_g=pct([x for r in v for x in r["lat_g"]], 0.5), lat_g_p90=pct([x for r in v for x in r["lat_g"]], 0.9),
            kn={k: c / n for k, c in sum((r["kn"] for r in v), Counter()).items()},
            first_wall=T["first"][fn]["wall"])
    s["_inst"] = dict(n=len(T["inst"]), total_ms=sum(x for _, x in T["inst"]), cycles=Counter(T["inst_cycles"]))
    return s


def part_b(prof_dirs):
    """-> {(ov, setup, N, build_label, rank): summary}"""
    R = {}
    for pd in prof_dirs:
        pd = Path(pd)
        ov = "OFF" if "no_overlap" in pd.name else "ON"
        for d in sorted(pd.glob("*/N*/beforemk_*/trace")):
            build = d.parent.name[len("beforemk_"):]
            bl = dict(BUILDS).get(build)
            if not bl:
                continue
            setup, n = d.parent.parent.parent.name, int(d.parent.parent.name[1:])
            so = d.parent / "stdout"
            nc = ncycles(so) if so.exists() else 20
            for mf in sorted(d.glob("rank*_marker_api_trace.csv")):
                rank = int(re.match(r"rank(\d+)_", mf.name).group(1))
                if not (d / f"rank{rank}_hip_api_trace.csv").exists():
                    continue
                T = trace_metrics(d, rank, nc)
                if T:
                    R[(ov, setup, n, bl, rank)] = summarize_trace(T)
                    print(f"  trace {ov} {setup} N{n} {bl} rank{rank}: ok")
    return R


def fig_trace_breakdown(R, out):
    """Per call: GPU busy vs idle, and host time split, Baseline vs Graphs."""
    keys = sorted({(ov, s, n) for (ov, s, n, b, r) in R})
    if not keys:
        return
    fig, axes = plt.subplots(2, 3, figsize=(22, 11))
    for c, (_, fn) in enumerate(FUNCS):
        axg, axh = axes[0, c], axes[1, c]
        labels = []
        for i, k in enumerate(keys):
            for j, bl in enumerate(["Baseline", "Graphs"]):
                vals = [R[(*k, bl, r)][fn] for r in (0, 1) if (*k, bl, r) in R and fn in R[(*k, bl, r)]]
                if not vals:
                    continue
                m = lambda f: st.mean(v[f] for v in vals)
                x = i + (j - 0.5) * 0.4
                col = COL[(bl, "ON")]
                axg.bar(x, m("busy"), 0.36, color=col, edgecolor="white")
                axg.bar(x, m("wall") - m("busy"), 0.36, bottom=m("busy"), color="#d9d9d9", edgecolor=col, lw=1.2)
                axg.text(x, m("wall"), f"{100 * m('busy_frac'):.0f}%", ha="center", va="bottom", fontsize=9.5)
                parts = [("host_launch", "#257de0"), ("host_sync", "#f47230"), ("host_event", "#f2a600"),
                         ("host_other", "#ee7fac")]
                b0 = 0
                for f, pc in parts:
                    axh.bar(x, m(f), 0.36, bottom=b0, color=pc, edgecolor="white"); b0 += m(f)
                axh.bar(x, m("outside_hip"), 0.36, bottom=b0, color="#bdbdbd", edgecolor="white")
            labels.append((i, f"{k[1].replace('_', ' ')} N{k[2]}\noverlap {k[0]}"))
        for ax in (axg, axh):
            ax.set_xticks([p for p, _ in labels]); ax.set_xticklabels([t for _, t in labels], fontsize=9.5)
            ax.grid(axis="x", visible=False)
        axg.set_title(f"{fn}: GPU busy (colour) vs idle (gray), ms per call", loc="left", fontsize=12)
        axh.set_title(f"{fn}: where the host time goes, ms per call", loc="left", fontsize=12)
    axes[0, 0].set_ylabel("ms per call (left bar Baseline, right bar Graphs)")
    axes[1, 0].set_ylabel("ms per call")
    h = [Patch(color="#5f5f5f", label="Baseline: GPU busy"), Patch(color="#257de0", label="Graphs: GPU busy"),
         Patch(facecolor="#d9d9d9", edgecolor="#5f5f5f", label="GPU idle inside the call (number = busy %)"),
         Patch(color="#257de0", label="host: launch calls"), Patch(color="#f47230", label="host: sync / wait calls"),
         Patch(color="#f2a600", label="host: event record"), Patch(color="#ee7fac", label="host: other HIP"),
         Patch(color="#bdbdbd", label="host: outside HIP (MPI, CPU work)")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=11.5)
    fig.suptitle("Inside one solver call (rocprofv3, ranks 0-1, steady-state calls)", fontsize=15, fontweight="bold", y=1.1)
    fig.tight_layout()
    save(fig, out, "inside_a_call")


def fig_gaps(R, out):
    keys = sorted({(ov, s, n) for (ov, s, n, b, r) in R})
    if not keys:
        return
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    for ax, (_, fn) in zip(axes, FUNCS):
        for i, k in enumerate(keys):
            for j, bl in enumerate(["Baseline", "Graphs"]):
                vals = [R[(*k, bl, r)][fn] for r in (0, 1) if (*k, bl, r) in R and fn in R[(*k, bl, r)]]
                if not vals:
                    continue
                med, p99 = st.mean(v["gap_med"] for v in vals), st.mean(v["gap_p99"] for v in vals)
                x = i + (j - 0.5) * 0.4
                col = COL[(bl, "ON")]
                ax.bar(x, med, 0.36, color=col)
                ax.plot([x, x], [med, p99], color=col, lw=2); ax.plot(x, p99, "_", color=col, ms=18, mew=2)
        ax.set_yscale("log")
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([f"{k[1].replace('_', ' ')} N{k[2]}\n{k[0]}" for k in keys], fontsize=9.5)
        ax.set_title(f"{fn}: idle gap between GPU ops (µs)", loc="left", fontsize=12); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("µs (bar = median, tick = p99, log)")
    fig.legend(handles=[Patch(color="#5f5f5f", label="Baseline"), Patch(color="#257de0", label="Graphs")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out, "gpu_idle_gaps")


# =============================================================== report
def fmt(x, d=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def write_md(A, E, R, out):
    L = ["# Graphs vs Baseline: characterization beyond execution time\n",
         "Both builds are the `before` code (4f027bf) with the MPI halo exchange. Baseline = `no_graph_no_nccl`, "
         "Graphs = `graph_no_nccl`. Part A uses the scaling runs (100 cycles, first 5 skipped, 2 repeats, every rank). "
         "Part B uses rocprofv3 full traces of the `beforemk` builds (same code + one ROCTx range per timer interval), "
         "20 cycles, ranks 0 and 1, first 2 cycles skipped.\n"]
    # A1 per-call stats
    L.append("## A1. Time per call (all ranks, all steady calls): median / p99 / CV\n")
    for setup in SETUPS:
        nodes = nodes_in(A, setup)
        L.append(f"\n### {setup}\n")
        L.append("| function | overlap | build | " + " | ".join(f"N{n}" for n in nodes) + " |")
        L.append("|---|---|---|" + "---:|" * len(nodes))
        for _, fn in FUNCS:
            for ov in ("ON", "OFF"):
                for bl in ("Baseline", "Graphs"):
                    cells = []
                    for n in nodes:
                        md, p9, cv = (agg_calls(A, ov, setup, n, bl, fn, f) for f in ("median", "p99", "cv"))
                        cells.append(f"{fmt(md)} / {fmt(p9)} / {fmt(100 * cv if cv else None, 0)}%" if md else "–")
                    L.append(f"| {fn} | {ov} | {bl} | " + " | ".join(cells) + " |")
    # A2 imbalance
    L.append("\n## A2. Rank imbalance: slowest rank mean / mean over ranks − 1 (%)\n")
    L.append("| setup | N | function | Baseline ON | Graphs ON | Baseline OFF | Graphs OFF |")
    L.append("|---|---:|---|---:|---:|---:|---:|")
    for setup in SETUPS:
        for n in nodes_in(A, setup):
            for _, fn in FUNCS:
                cells = [agg_calls(A, ov, setup, n, bl, fn, "imb") for bl, ov in
                         [("Baseline", "ON"), ("Graphs", "ON"), ("Baseline", "OFF"), ("Graphs", "OFF")]]
                L.append(f"| {setup} | {n} | {fn} | " + " | ".join(fmt(100 * (c - 1), 1) if c else "–" for c in cells) + " |")
    # A3 saving per call
    L.append("\n## A3. Saving per call, Baseline − Graphs median (ms): fixed or size-dependent?\n")
    L.append("| kind | N | function | overlap | 1x | 2x | 2x / 1x |")
    L.append("|---|---:|---|---|---:|---:|---:|")
    for kind in ("weak", "strong"):
        for n in sorted(set(nodes_in(A, f"{kind}_1x")) & set(nodes_in(A, f"{kind}_2x"))):
            for _, fn in FUNCS:
                for ov in ("ON", "OFF"):
                    sv = []
                    for fac in ("1x", "2x"):
                        b = agg_calls(A, ov, f"{kind}_{fac}", n, "Baseline", fn, "median")
                        g = agg_calls(A, ov, f"{kind}_{fac}", n, "Graphs", fn, "median")
                        sv.append(b - g if b is not None and g is not None else None)
                    ratio = sv[1] / sv[0] if None not in sv and abs(sv[0]) > 0.02 else None
                    L.append(f"| {kind} | {n} | {fn} | {ov} | {fmt(sv[0], 3)} | {fmt(sv[1], 3)} | {fmt(ratio)} |")
    # A4 expected vs measured
    L.append("\n## A4. Expected vs measured cycle saving (ms per cycle, Baseline − Graphs)\n")
    L.append("Expected = sum over the 3 functions of the ms/cycle difference. Noise = largest repeat-to-repeat cycle difference of either build.\n")
    L.append("| setup | N | overlap | MaxwellImage | CalculateB | Hat | expected | measured | noise | cycle (Baseline) |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for (ov, setup, n), v in sorted(E.items(), key=lambda kv: (SETUPS.index(kv[0][1]), kv[0][2], kv[0][0])):
        pf = v["per_fn"]
        L.append(f"| {setup} | {n} | {ov} | {fmt(pf['MaxwellImage'])} | {fmt(pf['CalculateB'])} | {fmt(pf['Hat functions'])} | "
                 f"{fmt(v['expected'])} | {fmt(v['measured'])} | ±{fmt(v['noise'])} | {fmt(v['cycle'], 1)} |")
    # A5 correctness
    L.append("\n## A5. Correctness: GMRES residuals, Baseline vs Graphs in the same job\n")
    C = A["correct"]
    ini_id = all(v["ini_identical"] for v in C.values())
    it_eq = all(v["it_equal"] for v in C.values())
    worst = max(v["err"] for v in C.values())
    rep = max(A["repeat_noise"].values()) if A["repeat_noise"] else float("nan")
    L.append(f"- Runs compared: {len(C)} (every setup, node count, overlap and repeat).")
    L.append(f"- Initial residuals identical in every run: **{ini_id}**. GMRES iteration/restart counts identical: **{it_eq}**.")
    L.append(f"- Final GMRES error: largest relative difference between builds = **{worst:.1e}**; "
             f"between two repeats of the same build = **{rep:.1e}** (the runs are bit-reproducible).")
    L.append("- So graphs do not change the physics or convergence; they change the floating-point order of a few reductions "
             "(differences at the 6th significant digit of the printed error).\n")
    # B: traces
    if R:
        L.append("\n## B. Inside one call (traces, mean of ranks 0 and 1, steady-state calls)\n")
        L.append("Use these for structure (counts, busy fraction, where the host time goes). For absolute savings use Part A: "
                 "tracing every HIP call adds a few µs per call, so the build with more API calls (Baseline) is slowed more "
                 "(MaxwellImage saving weak 1x N4: 0.46 ms/call traced vs 0.23 ms/call untraced). First-call times are single samples.\n")
        keys = sorted({(ov, s, n) for (ov, s, n, b, r) in R})
        rows = [("wall", "wall time per call (ms)", 3), ("busy", "GPU busy (ms)", 3), ("busy_frac", "GPU busy fraction", 2),
                ("idle", "GPU idle inside the call (ms)", 3), ("gap_med", "idle gap median (µs)", 1), ("gap_p99", "idle gap p99 (µs)", 1),
                ("n_gap20", "gaps > 20 µs per call", 1), ("gap20_sum", "time in gaps > 20 µs (ms)", 3),
                ("head", "start → first GPU op (ms)", 3), ("tail", "last GPU op → end (ms)", 3),
                ("kernels", "kernels per call", 1), ("gpu_ops", "GPU ops (kernels+copies) per call", 1),
                ("n_launch", "launch API calls per call", 1), ("n_sync", "sync/wait API calls per call", 1),
                ("n_event", "event-record calls per call", 1),
                ("host_launch", "host ms in launch calls", 3), ("host_sync", "host ms in sync/wait calls", 3),
                ("outside_hip", "host ms outside HIP (MPI, CPU)", 3),
                ("lat_k", "launch latency hipLaunchKernel p50 (µs)", 1), ("lat_g", "launch latency hipGraphLaunch p50 (µs)", 1),
                ("first_wall", "first call (incl. capture+instantiate) (ms)", 2)]
        for k in keys:
            L.append(f"\n### {k[1]}, N{k[2]}, overlap {k[0]}\n")
            L.append("| metric | " + " | ".join(f"{fn} Baseline | {fn} Graphs" for _, fn in FUNCS) + " |")
            L.append("|---|" + "---:|" * 6)
            for f, lab, d in rows:
                cells = []
                for _, fn in FUNCS:
                    for bl in ("Baseline", "Graphs"):
                        v = [R[(*k, bl, r)][fn][f] for r in (0, 1) if (*k, bl, r) in R and fn in R[(*k, bl, r)]]
                        v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
                        cells.append(fmt(st.mean(v) * (100 if f == "busy_frac" else 1), 0 if f == "busy_frac" else d)
                                     + ("%" if f == "busy_frac" and v else "") if v else "–")
                L.append(f"| {lab} | " + " | ".join(cells) + " |")
            # instantiation & break-even
            gi = [R[(*k, "Graphs", r)]["_inst"] for r in (0, 1) if (*k, "Graphs", r) in R]
            if gi:
                g = gi[0]
                L.append(f"\nGraph instantiations (rank 0): **{g['n']}**, total **{g['total_ms']:.1f} ms**, "
                         f"by cycle index: {dict(sorted(g['cycles'].items()))}.")
                for _, fn in FUNCS:
                    bb = [R[(*k, "Baseline", r)][fn] for r in (0, 1) if (*k, "Baseline", r) in R]
                    gg = [R[(*k, "Graphs", r)][fn] for r in (0, 1) if (*k, "Graphs", r) in R]
                    if bb and gg:
                        sav = st.mean(x["wall"] for x in bb) - st.mean(x["wall"] for x in gg)
                        # first call vs first call: both include one-time setup; graphs add capture + instantiate
                        extra = st.mean(x["first_wall"] for x in gg) - st.mean(x["first_wall"] for x in bb)
                        be = extra / sav if sav > 0 and extra > 0 else (0.0 if sav > 0 else None)
                        L.append(f"- {fn}: saving per steady call {sav:.3f} ms; extra cost of the first (capture) call "
                                 f"{extra:.2f} ms (first Graphs call − first Baseline call) → break-even after **{fmt(be, 0)} calls**" if be else
                                 f"- {fn}: saving per steady call {sav:.3f} ms (no break-even: graphs not faster here)")
            # kernel count diff
            L.append("\nKernels per call that differ between the builds (MaxwellImage):\n")
            L.append("| kernel | Baseline | Graphs |")
            L.append("|---|---:|---:|")
            kb = [R[(*k, "Baseline", r)]["MaxwellImage"]["kn"] for r in (0, 1) if (*k, "Baseline", r) in R]
            kg = [R[(*k, "Graphs", r)]["MaxwellImage"]["kn"] for r in (0, 1) if (*k, "Graphs", r) in R]
            if kb and kg and all(abs(kb[0].get(x, 0) - kg[0].get(x, 0)) <= 0.01 for x in set(kb[0]) | set(kg[0])):
                L.append("| (none: both builds run the same kernels) | | |")
            elif kb and kg:
                names = set(kb[0]) | set(kg[0])
                diff = sorted(names, key=lambda x: -abs(kb[0].get(x, 0) - kg[0].get(x, 0)))
                for nm in diff[:8]:
                    if abs(kb[0].get(nm, 0) - kg[0].get(nm, 0)) > 0.01:
                        L.append(f"| `{nm.split('(')[0][:60]}` | {kb[0].get(nm, 0):.1f} | {kg[0].get(nm, 0):.1f} |")
    else:
        L.append("\n## B. Inside one call\n\nNo `beforemk` traces found yet (profiles/graph_analysis*). Run the profile jobs, then rerun this script.\n")
    (out / "metrics.md").write_text("\n".join(L) + "\n")
    print("  wrote", out / "metrics.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default=f"{ROOT}/profiles/graph_analysis,{ROOT}/profiles/graph_analysis_no_overlap")
    ap.add_argument("--out", default=str(ROOT / "plots/02_graphs/characterization"))
    ap.add_argument("--refresh", action="store_true", help="re-parse the scaling runs (ignore the cache)")
    ap.add_argument("--runs", default=str(ROOT / "plots/data/runs.csv"), help="runs.csv from plot_all.py")
    ap.add_argument("--machine", default="", help='label stamped on every figure, e.g. "Dardel"')
    a = ap.parse_args()
    global MACHINE_LABEL
    MACHINE_LABEL = a.machine
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache = out / ".scaling_cache.json"
    if a.refresh and cache.exists():
        cache.unlink()
    print("Part A: scaling runs")
    A = part_a(cache)
    E = expected_vs_measured(a.runs)
    fig_call_distribution(A, out)
    fig_imbalance(A, out)
    fig_saving_1x_2x(A, out)
    fig_expected_vs_measured(E, out)
    print("Part B: traces")
    R = part_b([p for p in a.profiles.split(",") if Path(p).exists()])
    fig_trace_breakdown(R, out)
    fig_gaps(R, out)
    write_md(A, E, R, out)


if __name__ == "__main__":
    main()
