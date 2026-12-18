#!/usr/bin/env python3
"""Overlap ON vs OFF, before vs opt_moment: every line easy to tell apart.

  python3 analysis/plot_overlap_vs_no_overlap.py \
      results/main_no_overlap/plots_overlap_vs_no_overlap/runs.csv \
      --out results/main_no_overlap/plots_overlap_vs_no_overlap

runs.csv is the plot_all.py output for versions before_overlap, before_no_overlap,
opt_moment_overlap, opt_moment_no_overlap (builds graph_no_nccl, no_graph_no_nccl).

Encoding, the same in every figure:
  colour      one distinct colour per (version, overlap, build) - 8 lines, 8 colours
  line style  solid  = before the changes      dashed = opt_moment
  marker      circle = overlap ON              triangle = overlap OFF
So "-o-" is the baseline (before, overlap ON) and every triangle is overlap OFF.
Because ON and OFF differ by only ~1% in most runs, every figure has a zoomed
row that plots the difference directly. Shaded bands: fastest..slowest repeat.

Writes (png): weak_scaling, strong_scaling, speedup_vs_before_overlap,
total_time, solver_functions_<setup>; phases_* and summary.md are left as made
by plot_all.py.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#555555", "#e6e6e6", "#ffffff"
BUILDS = ["graph_no_nccl", "no_graph_no_nccl"]
BUILD_LABEL = {"graph_no_nccl": "Graphs + MPI halo", "no_graph_no_nccl": "No graphs + MPI halo"}
VERSIONS = ["before_overlap", "before_no_overlap", "opt_moment_overlap", "opt_moment_no_overlap"]
VERSION_LABEL = {"before_overlap": "before, overlap ON", "before_no_overlap": "before, overlap OFF",
                 "opt_moment_overlap": "opt_moment, overlap ON", "opt_moment_no_overlap": "opt_moment, overlap OFF"}
# 8 well-separated hues, all dark enough for good contrast on white
COLOR = {
    ("before_overlap", "graph_no_nccl"): "#0b4fd1",      # strong blue
    ("before_no_overlap", "graph_no_nccl"): "#8e24aa",   # purple
    ("opt_moment_overlap", "graph_no_nccl"): "#d00000",       # red
    ("opt_moment_no_overlap", "graph_no_nccl"): "#f77f00",    # orange
    ("before_overlap", "no_graph_no_nccl"): "#00838f",   # teal
    ("before_no_overlap", "no_graph_no_nccl"): "#111111",  # black
    ("opt_moment_overlap", "no_graph_no_nccl"): "#2e8b00",    # green
    ("opt_moment_no_overlap", "no_graph_no_nccl"): "#e0119d",  # magenta
}
SETUPS = ["weak_1x", "weak_2x", "strong_1x", "strong_2x"]
SETUP_TITLE = {"weak_1x": "Weak 1x", "weak_2x": "Weak 2x", "strong_1x": "Strong 1x", "strong_2x": "Strong 2x"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight",
})


def code(v):
    return re.sub(r"_(?:no_)?overlap$", "", v)


def off(v):
    return v.endswith("no_overlap")


def style(v):
    ls = "-" if code(v) == "before" else (0, (5, 2.5))
    mk = "^" if off(v) else "o"
    ms = 8.5 if off(v) else 7.5
    return ls, mk, ms


def line(ax, x, y, v, b, lo=None, hi=None, label=None):
    c = COLOR[(v, b)]
    ls, mk, ms = style(v)
    z = 4 if off(v) else 3   # triangles on top so a circle underneath still peeks out
    ax.plot(x, y, ls=ls, color=c, lw=2, marker=mk, ms=ms, mfc=c, mec=SURFACE, mew=1.2, zorder=z, label=label)
    if lo is not None and (pd.Series(lo).values != pd.Series(hi).values).any():
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0, zorder=2)


def nodes_axis(ax, nodes, label=True):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(nodes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlim(nodes[0] / 1.25, nodes[-1] * 1.25)
    if label:
        ax.set_xlabel("Nodes (8 GPUs each)")


def handle(v, b, label=None):
    c = COLOR[(v, b)]
    ls, mk, ms = style(v)
    return Line2D([], [], color=c, ls=ls, lw=2, marker=mk, ms=ms, mfc=c, mec=SURFACE, mew=1.2,
                  label=label or f"{VERSION_LABEL[v]}  ({BUILD_LABEL[b]})")


def legend(fig, versions=VERSIONS, y=1.0, title=None, extra=()):
    """Two legend columns per build: one entry per line, so colour + marker + style are all named."""
    hs = [handle(v, b) for b in BUILDS for v in versions] + list(extra)
    leg = fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, y), ncol=2 if len(versions) < 4 else 4,
                     fontsize=9, handlelength=3.4, columnspacing=1.8, title=title, title_fontsize=10)
    if title:
        leg.get_title().set_color(TEXT2)
    return leg


def save(fig, out, name):
    for ext in ("png",):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.png")


# ------------------------------------------------------------------ data
def load(csv):
    d = pd.read_csv(csv)
    d = d[d.completed.astype(str).str.lower().isin(["true", "1"])]
    return d[d.version.isin(VERSIONS) & d.build.isin(BUILDS)]


def agg(d, col):
    g = d.groupby(["setup", "build", "version", "nodes"])[col]
    return g.agg(mean="mean", lo="min", hi="max").reset_index()


def sel(a, setup, b, v):
    return a[(a.setup == setup) & (a.build == b) & (a.version == v)].sort_values("nodes")


def pct_off_vs_on(a, setup, b, c):
    """% change of overlap OFF vs ON for code version c (before/opt_moment)."""
    on, of = sel(a, setup, b, f"{c}_overlap"), sel(a, setup, b, f"{c}_no_overlap")
    m = on.merge(of, on="nodes", suffixes=("_on", "_off"))
    return m.nodes, 100 * (m.mean_off / m.mean_on - 1), 100 * (m.lo_off / m.mean_on - 1), 100 * (m.hi_off / m.mean_on - 1)


def value_box(ax, a, setup, b, loc="upper left"):
    n = a[a.setup == setup].nodes.max()
    rows = []
    for v in VERSIONS:
        s = sel(a, setup, b, v)
        s = s[s.nodes == n]
        if len(s):
            rows.append(f"{VERSION_LABEL[v]:<20s} {s['mean'].iloc[0]:7.1f}")
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.04, "bottom")
    ax.text(x, y, f"ms/cycle at {n} nodes\n" + "\n".join(rows), transform=ax.transAxes, ha=ha, va=va,
            fontsize=7.6, family="monospace", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc=SURFACE, ec="#cccccc", alpha=0.92), zorder=6)


def pct_row(ax, a, setup, b):
    for c in ("before", "opt_moment"):
        v = f"{c}_no_overlap"
        x, y, lo, hi = pct_off_vs_on(a, setup, b, c)
        line(ax, x.values, y.values, v, b, lo.values, hi.values)
    ax.axhline(0, color=TEXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f}%" if abs(v) < 10 else f"{v:+.0f}%"))


# ------------------------------------------------------------------ figures
def fig_scaling(d, kind, out):
    a = agg(d, "cycle_ms")
    setups = [s for s in SETUPS if s.startswith(kind)]
    cols = [(s, b) for s in setups for b in BUILDS]
    fig, axes = plt.subplots(3, len(cols), figsize=(4.6 * len(cols), 11.5), sharex="col",
                             gridspec_kw={"height_ratios": [1.5, 1, 1], "hspace": 0.12, "wspace": 0.28})
    for j, (setup, b) in enumerate(cols):
        at, ae, ap = axes[:, j]
        nodes = sorted(a[a.setup == setup].nodes.unique())
        for v in VERSIONS:
            s = sel(a, setup, b, v)
            if s.empty:
                continue
            line(at, s.nodes.values, s["mean"].values, v, b, s.lo.values, s.hi.values)
            if kind == "weak":
                eff = 100 * s["mean"].iloc[0] / s["mean"]
            else:
                eff = 100 * (s["mean"].iloc[0] * s.nodes.iloc[0]) / (s["mean"] * s.nodes)
            line(ae, s.nodes.values, eff.values, v, b)
        at.set_title(f"{SETUP_TITLE[setup]}  |  {BUILD_LABEL[b]}", loc="left")
        if kind == "strong":
            at.set_yscale("log", base=2)
            at.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            value_box(at, a, setup, b, "lower left")
        else:
            value_box(at, a, setup, b, "lower right")
            lo_all = a[a.setup == setup]["lo"].min()
            at.set_ylim(lo_all * 0.55, None)
        ae.axhline(100, color=TEXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        pct_row(ap, a, setup, b)
        nodes_axis(ap, nodes)
        if j == 0:
            at.set_ylabel("Time per cycle (ms" + (", log)" if kind == "strong" else ")"))
            ap.set_ylabel("Overlap OFF vs ON (%)\n(+ = OFF slower)")
            ae.set_ylabel(f"{'Weak' if kind == 'weak' else 'Parallel'} efficiency (%)\nvs {nodes[0]} node{'s' if nodes[0] > 1 else ''}")
    # same y-range on the % row across a setup's two builds so they compare
    for s_i in range(len(setups)):
        ys = [axes[2, 2 * s_i + k].get_ylim() for k in range(2)]
        lim = (min(y[0] for y in ys), max(y[1] for y in ys))
        for k in range(2):
            axes[2, 2 * s_i + k].set_ylim(lim)
            axes[1, 2 * s_i + k].set_ylim(min(axes[1, 2 * s_i + k].get_ylim()[0] for k in range(2)), 103 if kind == "weak" else None)
    note = ("Constant work per GPU (64³ cells per GPU); lower time is better"
            if kind == "weak" else "Fixed global problem (256³ cells; 2x: 256x512x256); lower time is better")
    fig.suptitle(f"{kind.capitalize()} scaling - {note}", y=0.995, fontsize=11, color=TEXT)
    legend(fig, y=0.925, title="line style: solid = before, dashed = opt_moment    marker: circle = overlap ON, triangle = overlap OFF")
    fig.subplots_adjust(top=0.895)
    save(fig, out, f"{kind}_scaling")


def fig_speedup(d, out):
    a = agg(d, "cycle_ms")
    others = ["before_no_overlap", "opt_moment_overlap", "opt_moment_no_overlap"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.14, "wspace": 0.22})
    for j, setup in enumerate(SETUPS):
        nodes = sorted(a[a.setup == setup].nodes.unique())
        for b in BUILDS:
            base = sel(a, setup, b, "before_overlap")
            for v in others:
                m = base.merge(sel(a, setup, b, v), on="nodes", suffixes=("_b", "_v"))
                r = m.mean_b / m.mean_v
                line(axes[0, j], m.nodes.values, r.values, v, b)
                if v != "before_no_overlap":
                    line(axes[1, j], m.nodes.values, r.values, v, b)
        axes[0, j].axhline(1, color=TEXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        axes[0, j].set_ylim(0.8, None)
        axes[0, j].set_title(SETUP_TITLE[setup], loc="left")
        axes[1, j].set_title("zoom: opt_moment only", loc="left", fontsize=9, color=TEXT2, fontweight="normal")
        axes[0, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
        axes[1, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}x"))
        nodes_axis(axes[1, j], nodes)
    axes[0, 0].set_ylabel("Speedup vs before, overlap ON\n(cycle time before_overlap / line)")
    axes[1, 0].set_ylabel("Speedup (zoomed)")
    fig.suptitle("Speedup over the baseline (before the changes, overlap ON, same build); higher is better",
                 y=1.0, fontsize=11)
    hs = [handle(v, b) for b in BUILDS for v in others]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=3, fontsize=9, handlelength=3.4,
               columnspacing=1.8)
    fig.subplots_adjust(top=0.86)
    save(fig, out, "speedup_vs_before_overlap")


def fig_total_time(d, out):
    ai, al = agg(d, "init_s"), agg(d, "loop_s")
    combos = [(v, b) for b in BUILDS for v in VERSIONS]
    fig, axes = plt.subplots(len(SETUPS), 1, figsize=(15, 3.4 * len(SETUPS)))
    w = 0.8 / len(combos)
    for ax, setup in zip(axes, SETUPS):
        nodes = sorted(al[al.setup == setup].nodes.unique())
        for i, (v, b) in enumerate(combos):
            sl, si = sel(al, setup, b, v), sel(ai, setup, b, v)
            xs = [nodes.index(n) - 0.4 + w * (i + 0.5) for n in sl.nodes]
            c = COLOR[(v, b)]
            ax.bar(xs, sl["mean"], w * 0.86, color=c, edgecolor=SURFACE if not off(v) else SURFACE,
                   hatch="////" if off(v) else None, lw=0.6, zorder=3)
            ax.bar(xs, si["mean"].values, w * 0.86, bottom=sl["mean"].values, color="#d0d0d0",
                   edgecolor=SURFACE, lw=0.6, zorder=3)
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels([f"{n} node{'s' if n > 1 else ''}" for n in nodes])
        ax.grid(axis="x", visible=False)
        ax.set_title(SETUP_TITLE[setup], loc="left")
        ax.set_ylabel("Wall time (s)")
    hs = [Patch(facecolor=COLOR[(v, b)], edgecolor=SURFACE, hatch="////" if off(v) else None,
                label=f"{VERSION_LABEL[v]}  ({BUILD_LABEL[b]})") for b in BUILDS for v in VERSIONS]
    hs.append(Patch(facecolor="#d0d0d0", label="initialisation (grey, on top)"))
    fig.tight_layout()
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9,
               title="Whole simulation wall time = cycle loop (coloured; hatched = overlap OFF) + initialisation",
               title_fontsize=10.5)
    save(fig, out, "total_time")


FUNCS = [
    ("fn:MaxwellImage:ms_per_cycle", "MaxwellImage, ms/cycle"),
    ("fn:MaxwellImage:ms_per_call", "MaxwellImage, ms/call"),
    ("fn:CalculateB:ms_per_call", "CalculateB, ms/call"),
    ("fn:Hat functions:ms_per_call", "Hat functions, ms/call"),
    ("phase:field", "Field solve, ms/cycle"),
]


def fig_functions(d, out):
    for setup in SETUPS:
        ds = d[d.setup == setup]
        keys = [(k, t) for k, t in FUNCS if k in ds and ds[k].notna().any()]
        nodes = sorted(ds.nodes.unique())
        fig, axes = plt.subplots(len(BUILDS), len(keys), figsize=(3.6 * len(keys), 7.4), sharex=True,
                                 squeeze=False, gridspec_kw={"hspace": 0.3, "wspace": 0.3})
        for j, (k, title) in enumerate(keys):
            a = agg(ds, k)
            for i, b in enumerate(BUILDS):
                ax = axes[i, j]
                for v in VERSIONS:
                    s = sel(a, setup, b, v)
                    line(ax, s.nodes.values, s["mean"].values, v, b, s.lo.values, s.hi.values)
                ax.set_title(f"{title}\n{BUILD_LABEL[b]}", loc="left", fontsize=9.5)
                ax.set_ylim(bottom=0)
                nodes_axis(ax, nodes, label=(i == len(BUILDS) - 1))
        for i in range(len(BUILDS)):
            axes[i, 0].set_ylabel("ms (mean over ranks)")
        fig.suptitle(f"Solver functions, {SETUP_TITLE[setup]} (first cycles excluded)", y=1.05, fontsize=11)
        legend(fig, y=0.88, title="solid = before, dashed = opt_moment    circle = overlap ON, triangle = overlap OFF")
        fig.subplots_adjust(top=0.80)
        save(fig, out, f"solver_functions_{setup}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.csv)
    print(f"{len(d)} runs -> {out}")
    fig_scaling(d, "weak", out)
    fig_scaling(d, "strong", out)
    fig_speedup(d, out)
    fig_total_time(d, out)
    fig_functions(d, out)


if __name__ == "__main__":
    main()
