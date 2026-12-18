#!/usr/bin/env python3
"""Story plots for the iPIC3D-GPU campaign: baseline -> graphs -> NCCL -> Optimized Moments.

Reads one runs.csv (as written by plot_all.py: one row per run) and writes
plots/{01_baseline,02_graphs,03_nccl,04_optimized_moments,05_all_versions,06_cycle_time}
plus summary.md.

    PY=/opt/cray/pe/python/3.11.7/bin/python3
    $PY analysis/plot_story.py                       # plots/data/runs.csv -> plots/
    $PY analysis/plot_story.py --runs X.csv --out Y

Colour = code version (Baseline gray, Graphs blue, NCCL orange, Optimized Moments aqua).
Line style = halo overlap (solid + filled marker = ON, dashed + hollow marker = OFF).
Points are the mean of the repeats; shaded bands show min-max over repeats.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- configurations
# key: (version folder names accepted, build, family, overlap)
CONFIGS = {
    "base_on":   (("before_overlap",), "no_graph_no_nccl", "Baseline", True),
    "base_off":  (("before_no_overlap",), "no_graph_no_nccl", "Baseline", False),
    "graph_on":  (("before_overlap",), "graph_no_nccl", "Graphs", True),
    "graph_off": (("before_no_overlap",), "graph_no_nccl", "Graphs", False),
    "nccl_on":   (("before_overlap",), "graph_nccl", "Graphs + NCCL", True),
    "opt_on":    (("opt_moment_overlap", "after_overlap"), "graph_no_nccl", "Optimized Moments", True),
    "opt_off":   (("opt_moment_no_overlap", "after_no_overlap"), "graph_no_nccl", "Optimized Moments", False),
}
ORDER = list(CONFIGS)

# Categorical slots 1-3 of the reference palette (validated all-pairs) + neutral gray for the baseline.
FAMILY_COLOR = {
    "Baseline": "#5f5f5f",
    "Graphs": "#257de0",
    "Graphs + NCCL": "#f47230",
    "Optimized Moments": "#00b894",
}
FAMILY_NOTE = {
    "Baseline": "no graphs, MPI halo",
    "Graphs": "HIP graphs, MPI halo",
    "Graphs + NCCL": "HIP graphs, RCCL halo",
    "Optimized Moments": "graphs + MPI + new moment kernel",
}

SETUPS = ["weak_1x", "weak_2x", "strong_1x", "strong_2x"]
SETUP_TITLE = {
    "weak_1x": "Weak scaling, 1x (64³ cells/GPU)",
    "weak_2x": "Weak scaling, 2x field cells",
    "strong_1x": "Strong scaling, 1x (256³ global)",
    "strong_2x": "Strong scaling, 2x (256x512x256)",
}
FUNCS = [
    ("fn:MaxwellImage:ms_per_cycle", "MaxwellImage"),
    ("fn:CalculateB:ms_per_cycle", "CalculateB"),
    ("fn:Hat functions:ms_per_cycle", "Hat functions"),
]
# stdout phase buckets, bottom -> top of the stack. Their sum is the cycle time.
PHASES = [
    ("phase:B", "B update bucket = host waiting for moment kernels"),
    ("phase:exchange+sort+moments", "particle exchange + sort + moment launch"),
    ("phase:mover+out", "particle mover"),
    ("phase:field", "field solve (E, GMRES)"),
    ("phase:momentsAwait", "moments await"),
]
PHASE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#bdbdbd"]  # slots 1-5 in order + gray "other"

TEXT, TEXT2, GRID = "#191919", "#555555", "#e6e6e6"
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 12,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def label(cfg, short=False):
    fam, ov = CONFIGS[cfg][2], CONFIGS[cfg][3]
    return f"{fam}, overlap {'ON' if ov else 'OFF'}"


def style(cfg, lw=2.5):
    fam, ov = CONFIGS[cfg][2], CONFIGS[cfg][3]
    c = FAMILY_COLOR[fam]
    return dict(color=c, lw=lw, ls="-" if ov else (0, (5, 2.5)), marker="o" if ov else "s", ms=8,
                mfc=c if ov else "white", mec=c, mew=2)


# ---------------------------------------------------------------- data
def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load(path):
    vb = {}
    for k, (vers, build, *_rest) in CONFIGS.items():
        for v in vers:
            vb[(v, build)] = k
    raw = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r.get("completed") != "True":
            continue
        k = vb.get((r["version"], r["build"]))
        if k:
            raw[(k, r["setup"], int(r["nodes"]))].append(r)
    data = {}
    for key, runs in raw.items():
        d = {}
        for col in runs[0]:
            vals = [fnum(r[col]) for r in runs]
            vals = [v for v in vals if v is not None]
            if vals and col not in ("nodes", "repeat", "job"):
                d[col] = (st.mean(vals), min(vals), max(vals))
        d["_n"] = len(runs)
        data[key] = d
    return data


def nodes_of(data, setup):
    return sorted({n for (k, s, n) in data if s == setup})


def series(data, cfg, setup, col):
    xs, m, lo, hi = [], [], [], []
    for n in nodes_of(data, setup):
        v = data.get((cfg, setup, n), {}).get(col)
        if v:
            xs.append(n); m.append(v[0]); lo.append(v[1]); hi.append(v[2])
    return xs, m, lo, hi


def val(data, cfg, setup, n, col="cycle_ms"):
    v = data.get((cfg, setup, n), {}).get(col)
    return v[0] if v else None


# ---------------------------------------------------------------- helpers
def node_axis(ax, nodes, xlabel=True):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes)
    ax.set_xticklabels([str(n) for n in nodes])
    ax.minorticks_off()
    if xlabel:
        ax.set_xlabel("Nodes (8 GPUs each)")


def log_ms(ax):
    """Log y axis with plain ms tick labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 30, 50, 100, 200, 300, 500, 1000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def plot_cfg(ax, data, cfg, setup, col, band=True, transform=None, **kw):
    xs, m, lo, hi = series(data, cfg, setup, col)
    if not xs:
        return None
    if transform:
        m, lo, hi = transform(xs, m), transform(xs, lo), transform(xs, hi)
    s = style(cfg); s.update(kw)
    ax.plot(xs, m, label=label(cfg), zorder=3, **s)
    if band and len(xs) > 0:
        ax.fill_between(xs, lo, hi, color=s["color"], alpha=0.13, lw=0, zorder=1)
    return xs[-1], m[-1]


def legend_top(fig, cfgs, ncol=None, extra=(), y=1.0):
    h = [Line2D([], [], **style(c), label=label(c)) for c in cfgs] + list(extra)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or min(len(h), 4),
               fontsize=12, handlelength=3.2, columnspacing=1.8)


MACHINE_LABEL = ""   # --machine: stamped on every figure, e.g. "Dardel"


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    if MACHINE_LABEL:
        fig.text(0.005, 0.995, MACHINE_LABEL, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT2,
                 transform=fig.transFigure)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out / f"{name}.png")


def note(fig, text, y=-0.01):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=10.5, color=TEXT2, wrap=True)


# ---------------------------------------------------------------- figures
def fig_weak(data, cfgs, out, name, title, foot=""):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex="col")
    for j, setup in enumerate(["weak_1x", "weak_2x"]):
        nodes = nodes_of(data, setup)
        at, ae = axes[0, j], axes[1, j]
        for c in cfgs:
            plot_cfg(at, data, c, setup, "cycle_ms")
            plot_cfg(ae, data, c, setup, "cycle_ms", band=False,
                     transform=lambda xs, ys: [100 * ys[0] / y for y in ys])
        at.set_title(SETUP_TITLE[setup], loc="left")
        at.set_ylabel("Time per cycle (ms)")
        at.set_ylim(bottom=0)
        ae.axhline(100, color=TEXT2, lw=1, ls=":")
        ae.set_ylabel(f"Weak efficiency (%) vs {nodes[0]} node")
        lo = min(min(ae.get_ylim()[0], 90), 90)
        ae.set_ylim(lo, 105)
        node_axis(at, nodes, xlabel=False); node_axis(ae, nodes)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.04)
    legend_top(fig, cfgs, y=1.0)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, name)


def fig_strong(data, cfgs, out, name, title, foot=""):
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex="col")
    for j, setup in enumerate(["strong_1x", "strong_2x"]):
        nodes = nodes_of(data, setup)
        n0 = nodes[0]
        at, asp, ae = axes[:, j]
        for c in cfgs:
            plot_cfg(at, data, c, setup, "cycle_ms")
            plot_cfg(asp, data, c, setup, "cycle_ms", band=False,
                     transform=lambda xs, ys: [ys[0] / y for y in ys])
            plot_cfg(ae, data, c, setup, "cycle_ms", band=False,
                     transform=lambda xs, ys: [100 * ys[0] * xs[0] / (y * x) for x, y in zip(xs, ys)])
        asp.plot(nodes, [n / n0 for n in nodes], color=TEXT2, lw=1.2, ls=":", label="ideal")
        asp.text(nodes[-1], nodes[-1] / n0, "  ideal", va="center", color=TEXT2, fontsize=10)
        at.set_title(SETUP_TITLE[setup], loc="left")
        log_ms(at); at.set_ylabel("Time per cycle (ms, log)")
        asp.set_ylabel(f"Speedup vs {n0} nodes")
        ae.axhline(100, color=TEXT2, lw=1, ls=":")
        ae.set_ylabel(f"Parallel efficiency (%) vs {n0} nodes")
        ae.set_ylim(min(ae.get_ylim()[0], 60), 105)
        for a in (at, asp):
            node_axis(a, nodes, xlabel=False)
        node_axis(ae, nodes)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.03)
    legend_top(fig, cfgs, y=1.0)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, name)


def fig_functions(data, cfgs, kind, out, name, title, foot=""):
    setups = [s for s in SETUPS if s.startswith(kind)]
    fig, axes = plt.subplots(len(FUNCS), 2, figsize=(14, 12.5), sharex="col")
    for j, setup in enumerate(setups):
        nodes = nodes_of(data, setup)
        for i, (col, fname) in enumerate(FUNCS):
            ax = axes[i, j]
            for c in cfgs:
                plot_cfg(ax, data, c, setup, col)
            ax.set_ylim(bottom=0)
            ax.set_ylabel(f"{fname}\nms per cycle")
            if i == 0:
                ax.set_title(SETUP_TITLE[setup], loc="left")
            node_axis(ax, nodes, xlabel=(i == len(FUNCS) - 1))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.03)
    legend_top(fig, cfgs, y=1.0)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, name)


def fig_func_speedup(data, pairs, out, name, title, foot=""):
    """pairs: list of (cfg, ref_cfg, line_label, style_cfg_for_linestyle). Speedup = t_ref / t_cfg."""
    fig, axes = plt.subplots(len(FUNCS), 4, figsize=(20, 12), sharex="col", sharey="row")
    for j, setup in enumerate(SETUPS):
        nodes = nodes_of(data, setup)
        for i, (col, fname) in enumerate(FUNCS):
            ax = axes[i, j]
            ax.axhline(1.0, color=TEXT2, lw=1.2, ls=":")
            for cfg, ref, lab, sty in pairs:
                xs, ys = [], []
                for n in nodes:
                    a, b = val(data, cfg, setup, n, col), val(data, ref, setup, n, col)
                    if a and b:
                        xs.append(n); ys.append(b / a)
                s = style(sty); s["color"] = s["mec"] = FAMILY_COLOR[CONFIGS[cfg][2]]
                if sty != cfg:  # same cfg vs a different reference: keep cfg colour, vary line by ref
                    s.update(mfc="white")
                ax.plot(xs, ys, label=lab, **s)
            if i == 0:
                ax.set_title(SETUP_TITLE[setup], loc="left", fontsize=12)
            if j == 0:
                ax.set_ylabel(f"{fname}\nspeedup (×)")
            node_axis(ax, nodes, xlabel=(i == len(FUNCS) - 1))
    h = []
    for cfg, ref, lab, sty in pairs:
        s = style(sty); s["color"] = s["mec"] = FAMILY_COLOR[CONFIGS[cfg][2]]
        if sty != cfg:
            s.update(mfc="white")
        h.append(Line2D([], [], label=lab, **s))
    h.append(Line2D([], [], color=TEXT2, ls=":", lw=1.2, label="no change (1×)"))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.03)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(h), fontsize=12,
               handlelength=3.2)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, name)


def pick_nodes(data, setup, want):
    have = nodes_of(data, setup)
    if not want:
        return have
    got = [n for n in want if n in have]
    if have and have[-1] not in got:
        got.append(have[-1])
    return got


def fig_breakdown(data, cfgs, out, name, title, pick=None, foot=""):
    """Stacked phase bars. pick: setup -> node counts to show (default: all)."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    short = {"base_on": "Baseline ON", "base_off": "Baseline OFF", "graph_on": "Graphs ON", "graph_off": "Graphs OFF",
             "nccl_on": "NCCL ON", "opt_on": "Opt. Moments ON", "opt_off": "Opt. Moments OFF"}
    for ax, setup in zip(axes.flat, SETUPS):
        nodes = pick_nodes(data, setup, (pick or {}).get(setup))
        x, ticks, tlabels, group_mid = 0.0, [], [], []
        width = 0.8
        for n in nodes:
            start = x
            for c in cfgs:
                d = data.get((c, setup, n))
                if not d:
                    continue
                bottom = 0.0
                total = d["cycle_ms"][0]
                vals = [d.get(k, (0,))[0] for k, _ in PHASES]
                vals.append(max(total - sum(vals), 0.0))
                for v, colr in zip(vals, PHASE_COLORS):
                    ax.bar(x, v, width, bottom=bottom, color=colr, edgecolor="white", linewidth=1.2)
                    bottom += v
                ax.text(x, total, f"{total:.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
                ticks.append(x); tlabels.append(short[c])
                x += 1
            group_mid.append(((start + x - 1) / 2, n))
            x += 0.8
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlabels, fontsize=10, rotation=90)
        for t, c in zip(ax.get_xticklabels(), [c for n in nodes for c in cfgs if data.get((c, setup, n))]):
            t.set_color(FAMILY_COLOR[CONFIGS[c][2]] if CONFIGS[c][2] != "Optimized Moments" else "#007a62")
            t.set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        ymax = ax.get_ylim()[1]
        for mid, n in group_mid:
            ax.text(mid, ymax * 1.02, f"{n} node{'s' if n > 1 else ''}", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=TEXT2)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_title(SETUP_TITLE[setup], loc="left", pad=22)
        ax.set_ylabel("ms per cycle (mean over ranks)")
    h = [Patch(facecolor=c, label=l) for c, (_, l) in zip(PHASE_COLORS, PHASES)]
    h.append(Patch(facecolor=PHASE_COLORS[-1], label="other (sort tail, copies)"))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.04)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12)
    note(fig, (foot + "\n" if foot else "") +
         "Bars: phases from the 'Execution time cycle' line in stdout; their sum is the cycle time (number on top). "
         "The B bucket is mostly the host waiting for the moment kernels (the B GPU work itself is ~9 ms).")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, name)


def fig_moment_phases(data, cfgs, out, name, title, foot=""):
    rows = [("phase:B", "B bucket = waiting for\nmoment kernels (ms/cycle)"),
            ("phase:exchange+sort+moments", "exchange + sort +\nmoment launch (ms/cycle)")]
    fig, axes = plt.subplots(2, 4, figsize=(21, 9.5), sharex="col")
    for j, setup in enumerate(SETUPS):
        nodes = nodes_of(data, setup)
        for i, (col, lab) in enumerate(rows):
            ax = axes[i, j]
            for c in cfgs:
                plot_cfg(ax, data, c, setup, col)
            if setup.startswith("strong"):
                log_ms(ax)
            else:
                ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(SETUP_TITLE[setup], loc="left", fontsize=12)
            node_axis(ax, nodes, xlabel=(i == 1))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.04)
    legend_top(fig, cfgs, y=1.0)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, name)


def end_labels(ax, ends, fmt, unit=""):
    """Direct labels at line ends. Ends closer than ~5% of the axis are merged into one group label
    (the legend carries their identity), so labels never pile up."""
    if not ends:
        return
    import math
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    tr = (lambda v: math.log10(v)) if log else (lambda v: v)
    gap = 0.05 * (tr(hi) - tr(lo))
    ends = sorted(ends, key=lambda e: tr(e[2]))
    groups = [[ends[0]]]
    for e in ends[1:]:
        (groups[-1].append(e) if tr(e[2]) - tr(groups[-1][-1][2]) < gap else groups.append([e]))
    for g in groups:
        x = max(e[1] for e in g)
        y = st.mean(e[2] for e in g)
        if len(g) == 1:
            txt = fmt(g[0][0], g[0][2])
            colr = FAMILY_COLOR[CONFIGS[g[0][0]][2]]
        else:
            fams = []
            for e in g:
                f = CONFIGS[e[0]][2]
                if f not in fams:
                    fams.append(f)
            ys = [e[2] for e in g]
            txt = (f"{len(g)} versions ({', '.join(fams)}):\n" + (f"{min(ys):.2f}–{max(ys):.2f}×" if unit == '×' else f"{min(ys):.0f}–{max(ys):.0f}{unit}"))
            colr = TEXT2
        ax.annotate(txt, xy=(x, y), xytext=(x * 1.1, y), fontsize=11, va="center", color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=colr, lw=1.2), annotation_clip=False)


def fig_all_big(data, cfgs, setup, out, name, foot=""):
    nodes = nodes_of(data, setup)
    panels = [("cycle_ms", "Whole cycle")] + [(c, f) for c, f in FUNCS]
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    plt.rcParams["font.size"] = 14
    for ax, (col, t) in zip(axes.flat, panels):
        ends = []
        for c in cfgs:
            e = plot_cfg(ax, data, c, setup, col, lw=3.2, ms=10)
            if e:
                ends.append((c, *e))
        if col == "cycle_ms" and setup.startswith("strong"):
            log_ms(ax)
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(f"{t}  (ms per cycle)", loc="left", fontsize=16)
        node_axis(ax, nodes)
        ax.tick_params(labelsize=13)
        ax.set_xlim(nodes[0] / 1.15, nodes[-1] * (2.6 if col == "cycle_ms" else 1.15))
        if col == "cycle_ms":
            end_labels(ax, ends, lambda c, y: f"{label(c)}: {y:.0f} ms", " ms")
    plt.rcParams["font.size"] = 12
    fig.suptitle(f"All versions: {SETUP_TITLE[setup]}", fontsize=20, fontweight="bold", y=1.035)
    h = [Line2D([], [], **style(c, lw=3.2), label=label(c)) for c in cfgs]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=14, handlelength=3.4)
    if foot:
        note(fig, foot)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, name)


def fig_cycle_all(data, cfgs, out, name):
    fig, axes = plt.subplots(2, 2, figsize=(20, 13))
    for ax, setup in zip(axes.flat, SETUPS):
        nodes = nodes_of(data, setup)
        ends = []
        for c in cfgs:
            e = plot_cfg(ax, data, c, setup, "cycle_ms", lw=3)
            if e:
                ends.append((c, *e))
        if setup.startswith("strong"):
            log_ms(ax); ax.set_ylabel("Time per cycle (ms, log)")
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.05); ax.set_ylabel("Time per cycle (ms)")
        node_axis(ax, nodes)
        ax.set_xlim(nodes[0] / 1.15, nodes[-1] * 2.4)
        ax.set_title(SETUP_TITLE[setup], loc="left", fontsize=15)
        end_labels(ax, ends, lambda c, y: f"{label(c)}: {y:.0f} ms", " ms")
    fig.suptitle("Time per cycle, every version", fontsize=19, fontweight="bold", y=1.035)
    legend_top(fig, cfgs, y=1.0)
    note(fig, "Mean of 2 repeats, band = min-max. The 5 pre-moment versions overlap almost exactly: "
              "graphs, NCCL and overlap change the cycle by less than its noise.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, name)


def fig_speedup_vs_base(data, cfgs, out, name, ref="base_on"):
    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharey=True)
    for ax, setup in zip(axes.flat, SETUPS):
        nodes = nodes_of(data, setup)
        ends = []
        ax.axhline(1.0, color=TEXT2, lw=1.2, ls=":")
        for c in cfgs:
            if c == ref:
                continue
            xs, ys = [], []
            for n in nodes:
                a, b = val(data, c, setup, n), val(data, ref, setup, n)
                if a and b:
                    xs.append(n); ys.append(b / a)
            ax.plot(xs, ys, label=label(c), **style(c, lw=3))
            if xs:
                ends.append((c, xs[-1], ys[-1]))
        node_axis(ax, nodes)
        ax.set_xlim(nodes[0] / 1.15, nodes[-1] * 2.4)
        ax.set_ylim(0.8, 2.3)
        ax.set_title(SETUP_TITLE[setup], loc="left", fontsize=15)
        ax.set_ylabel("Cycle speedup vs Baseline, overlap ON (×)")
        end_labels(ax, ends, lambda c, y: f"{label(c)}: {y:.2f}×", "×")
    fig.suptitle("Whole-cycle speedup over the Baseline (overlap ON)", fontsize=19, fontweight="bold", y=1.035)
    legend_top(fig, [c for c in cfgs if c != ref], y=1.0)
    note(fig, "Speedup = Baseline-ON cycle time / version cycle time, same setup and node count. "
              "1× = as fast as the Baseline.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, name)


def fig_cycle_bars(data, cfgs, out, name, pick, ref="base_on"):
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    width = 0.8 / len(cfgs)
    for ax, setup in zip(axes.flat, SETUPS):
        nodes = pick_nodes(data, setup, pick.get(setup))
        for i, c in enumerate(cfgs):
            fam, ov = CONFIGS[c][2], CONFIGS[c][3]
            for g, n in enumerate(nodes):
                t, b = val(data, c, setup, n), val(data, ref, setup, n)
                if t is None:
                    continue
                x = g + (i - (len(cfgs) - 1) / 2) * width
                ax.bar(x, t, width * 0.92, color=FAMILY_COLOR[fam] if ov else "white",
                       edgecolor=FAMILY_COLOR[fam], linewidth=2, hatch=None if ov else "///")
                ax.text(x, t, f"{b / t:.2f}×", ha="center", va="bottom", fontsize=9.5, rotation=90,
                        color=TEXT, fontweight="bold" if fam == "Optimized Moments" else "normal")
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels([f"{n} node{'s' if n > 1 else ''}" for n in nodes], fontsize=13)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_ylabel("Time per cycle (ms)")
        ax.set_title(SETUP_TITLE[setup], loc="left", fontsize=15)
    h = [Patch(facecolor=FAMILY_COLOR[CONFIGS[c][2]] if CONFIGS[c][3] else "white",
               edgecolor=FAMILY_COLOR[CONFIGS[c][2]], lw=2, hatch=None if CONFIGS[c][3] else "///",
               label=label(c)) for c in cfgs]
    fig.suptitle("Time per cycle with speedup over Baseline (overlap ON)", fontsize=19, fontweight="bold", y=1.035)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=13)
    note(fig, "Number above each bar = Baseline-ON cycle time / that bar. Filled = overlap ON, hatched = overlap OFF.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, name)


# ---------------------------------------------------------------- summary table
def write_summary(data, cfgs, path):
    L = ["# Cycle time and speedups\n",
         "Mean of the repeats (ms per cycle). Speedup = Baseline overlap ON / version, same setup and node count.",
         "Solver-function columns: ms per cycle, speedup vs Baseline with the **same** overlap setting.\n",
         "Versions: " + "; ".join(f"**{f}** = {FAMILY_NOTE[f]}" for f in FAMILY_COLOR) + ".\n"]
    for setup in SETUPS:
        nodes = nodes_of(data, setup)
        L.append(f"\n## {SETUP_TITLE[setup]}\n")
        L.append("### Whole cycle: ms (speedup vs Baseline ON)\n")
        L.append("| version | " + " | ".join(f"N{n}" for n in nodes) + " |")
        L.append("|---|" + "---:|" * len(nodes))
        for c in cfgs:
            cells = []
            for n in nodes:
                t, b = val(data, c, setup, n), val(data, "base_on", setup, n)
                cells.append(f"{t:.1f} ({b / t:.2f}×)" if t and b else "–")
            L.append(f"| {label(c)} | " + " | ".join(cells) + " |")
        for col, fname in FUNCS:
            L.append(f"\n### {fname}: ms per cycle (speedup vs Baseline, same overlap)\n")
            L.append("| version | " + " | ".join(f"N{n}" for n in nodes) + " |")
            L.append("|---|" + "---:|" * len(nodes))
            for c in cfgs:
                ref = "base_on" if CONFIGS[c][3] else "base_off"
                cells = []
                for n in nodes:
                    t, b = val(data, c, setup, n, col), val(data, ref, setup, n, col)
                    cells.append(f"{t:.2f} ({b / t:.2f}×)" if t and b else "–")
                L.append(f"| {label(c)} | " + " | ".join(cells) + " |")
        # efficiency
        n0 = nodes[0]
        L.append(f"\n### {'Weak' if setup.startswith('weak') else 'Parallel'} efficiency at N{nodes[-1]} vs N{n0}\n")
        L.append("| version | efficiency |")
        L.append("|---|---:|")
        for c in cfgs:
            a, b = val(data, c, setup, n0), val(data, c, setup, nodes[-1])
            if a and b:
                e = a / b if setup.startswith("weak") else a * n0 / (b * nodes[-1])
                L.append(f"| {label(c)} | {100 * e:.1f}% |")
    path.write_text("\n".join(L) + "\n")
    print("  wrote", path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(HERE / "plots/data/runs.csv"))
    ap.add_argument("--out", default=str(HERE / "plots"))
    ap.add_argument("--machine", default="", help='label stamped on every figure, e.g. "Dardel"')
    a = ap.parse_args()
    global MACHINE_LABEL
    MACHINE_LABEL = a.machine
    data = load(a.runs)
    out = Path(a.out)

    reps = sorted({d["_n"] for d in data.values()})
    print(f"loaded {len(data)} points, repeats per point: {reps}")

    BASE = ["base_on", "base_off"]
    GR = BASE + ["graph_on", "graph_off"]
    NC = ["graph_on", "graph_off", "nccl_on"]
    ALL = ORDER
    # drop configurations without data (e.g. no RCCL build on Dardel) so legends stay honest
    present = {k for (k, s_, n) in data}
    BASE, GR, NC, ALL = ([c for c in L if c in present] for L in (BASE, GR, NC, ALL))
    graph_note = "Graphs = HIP graphs for the field solver, halo exchange still over MPI. Overlap = halo exchange overlapped with interior work."
    nccl_note = ("NCCL is only shown with overlap ON: the graph_nccl build without overlap does not compile "
                 "(gpuDivC2N_interior undeclared in EMfields3DGraph.cpp).")
    opt_note = ("Optimized Moments = Graphs (MPI) + the rewritten cellAwareMomentKernel; it also carries the earlier solver "
                "changes of branch solver-opt, so its CalculateB is lower for reasons other than graphs.")

    print("01 baseline")
    o = out / "01_baseline"
    fig_weak(data, BASE, o, "weak_scaling", "Baseline (no graphs, MPI): weak scaling", graph_note)
    fig_strong(data, BASE, o, "strong_scaling", "Baseline (no graphs, MPI): strong scaling", graph_note)
    fig_breakdown(data, BASE, o, "cycle_breakdown", "Baseline: where a cycle goes")

    print("02 graphs")
    o = out / "02_graphs"
    for kind in ("weak", "strong"):
        fig_functions(data, GR, kind, o, f"solver_functions_{kind}",
                      f"Graphs vs Baseline: the 3 solver functions, {kind} scaling", graph_note)
    fig_func_speedup(data, [("graph_on", "base_on", "Graphs ON vs Baseline ON", "graph_on"),
                            ("graph_off", "base_off", "Graphs OFF vs Baseline OFF", "graph_off")],
                     o, "solver_functions_speedup", "Graphs: speedup of each solver function over the Baseline",
                     "Speedup = Baseline time / Graphs time, same overlap setting. Above 1× = graphs faster.")

    print("03 nccl")
    o = out / "03_nccl"
    if "nccl_on" not in present:
        print("  skipped: no graph_nccl runs")
    else:
        for kind in ("weak", "strong"):
            fig_functions(data, NC, kind, o, f"solver_functions_{kind}",
                          f"Graphs + NCCL vs Graphs (MPI): the 3 solver functions, {kind} scaling", nccl_note)
        fig_func_speedup(data, [("nccl_on", "graph_on", "NCCL ON vs Graphs ON", "nccl_on"),
                                ("nccl_on", "graph_off", "NCCL ON vs Graphs OFF", "graph_off")],
                         o, "solver_functions_speedup", "Graphs + NCCL: speedup of each solver function over Graphs (MPI)",
                         "Speedup = Graphs time / NCCL time. Below 1× = NCCL slower. " + nccl_note)

    print("04 optimized moments")
    o = out / "04_optimized_moments"
    fig_weak(data, ALL, o, "weak_scaling", "Optimized Moments vs every earlier version: weak scaling", opt_note)
    fig_strong(data, ALL, o, "strong_scaling", "Optimized Moments vs every earlier version: strong scaling", opt_note)
    fig_moment_phases(data, ALL, o, "moment_phases", "Where Optimized Moments saves time: the moment phases", opt_note)
    fig_breakdown(data, ALL, o, "cycle_breakdown", "Where a cycle goes, every version",
                  pick={"weak_1x": [1, 8, 64], "weak_2x": [1, 8, 64], "strong_1x": [8, 64], "strong_2x": [8, 64]})

    print("05 all versions")
    o = out / "05_all_versions"
    for setup in SETUPS:
        fig_all_big(data, ALL, setup, o, f"all_{setup}", opt_note + " " + nccl_note)

    print("06 cycle time")
    o = out / "06_cycle_time"
    fig_cycle_all(data, ALL, o, "cycle_time_all")
    fig_speedup_vs_base(data, ALL, o, "speedup_vs_baseline")
    fig_cycle_bars(data, ALL, o, "cycle_time_bars",
                   pick={"weak_1x": [1, 8, 64], "weak_2x": [1, 8, 64], "strong_1x": [8, 16, 32, 64],
                         "strong_2x": [8, 16, 32, 64]})

    write_summary(data, ALL, out / "summary.md")


if __name__ == "__main__":
    main()
