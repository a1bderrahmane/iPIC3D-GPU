#!/usr/bin/env python3
"""Only the optimised code (opt_moment, data folders after_*): every build x halo-overlap setting side by side.

  python3 analysis/after_all.py results/after_only/detail/runs.csv --out results/after_only

runs.csv comes from plot_all.py run on results/after_only (version folders
after_overlap/ and after_no_overlap/). Five configurations:
Graphs+MPI ON/OFF, Graphs+RCCL ON (RCCL needs overlap), No graphs+MPI ON/OFF.

Writes:
  cycle_time.png    top: ms per cycle; bottom: % vs the reference configuration
  efficiency.png    weak efficiency (vs 1 node) / strong parallel efficiency (vs 8 nodes)
  smallest_largest.png   every configuration as bars, at the smallest and largest node count
  summary_opt_moment.md       tables, with % vs the reference
Colour = build, solid line + filled circle = overlap ON, dashed + hollow square/diamond = overlap OFF.
Shaded bands / whiskers span the fastest to the slowest repeat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

from compare_all import (BUILD_COLOR, BUILD_LABEL, BUILD_ORDER, GRID, SETUP_TITLE, SETUPS, SURFACE,
                         TEXT, TEXT2, load, nodes_axis, save)

REF = ("graph_no_nccl", "overlap")
OV_STYLE = {"overlap": ("-", "o", True, 9), "no_overlap": ("--", "s", False, 5.5)}
OV_LABEL = {"overlap": "overlap ON", "no_overlap": "overlap OFF"}


def configs(a):
    return [(b, o) for b in BUILD_ORDER for o in ("overlap", "no_overlap")
            if len(a[(a.build == b) & (a.overlap == o)])]


def cfg_label(b, o):
    return f"{BUILD_LABEL[b]}, {OV_LABEL[o]}"


def style(b, o):
    ls, mk, filled, ms = OV_STYLE[o]
    if b == "no_graph_no_nccl" and o == "no_overlap":
        mk, ms = "D", 6.5  # keep it apart from Graphs OFF when the two lines coincide
    return ls, mk, filled, ms


def draw(ax, xs, ys, b, o, lo=None, hi=None):
    ls, mk, filled, ms = style(b, o)
    c = BUILD_COLOR[b]
    ax.plot(xs, ys, ls=ls, color=c, lw=2, zorder=3)
    ax.plot(xs, ys, ls="none", marker=mk, ms=ms, color=c, mfc=c if filled else SURFACE,
            mec=c, mew=1.6, zorder=4 if o == "overlap" else 5)
    if lo is not None and (hi - lo).abs().max() > 0:
        ax.fill_between(xs, lo, hi, color=c, alpha=0.12, lw=0, zorder=2)


def legend(fig, cfgs, y):
    h = []
    for b, o in cfgs:
        ls, mk, filled, ms = style(b, o)
        c = BUILD_COLOR[b]
        h.append(Line2D([], [], color=c, ls=ls, lw=2, marker=mk, ms=ms, mfc=c if filled else SURFACE, mec=c))
    fig.legend(h, [cfg_label(*k) for k in cfgs], loc="upper center", ncol=len(cfgs),
               bbox_to_anchor=(0.5, y), fontsize=9.5)


def series(a, setup, b, o):
    return a[(a.setup == setup) & (a.build == b) & (a.overlap == o)].sort_values("nodes")


def plot_cycle_time(a, cfgs, out):
    fig, axes = plt.subplots(2, len(SETUPS), figsize=(5.0 * len(SETUPS), 7.6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 2]})
    for c, setup in enumerate(SETUPS):
        ax, dx = axes[0][c], axes[1][c]
        ref = series(a, setup, *REF).set_index("nodes")
        nodes = sorted(a[a.setup == setup].nodes.unique())
        for b, o in cfgs:
            s = series(a, setup, b, o)
            draw(ax, s.nodes, s["mean"], b, o, s.lo, s.hi)
            r = ref.loc[s.nodes]
            pct = 100 * (s["mean"].values / r["mean"].values - 1)
            lo = 100 * (s.lo.values / r.hi.values - 1)
            hi = 100 * (s.hi.values / r.lo.values - 1)
            draw(dx, s.nodes, pct, b, o, pd.Series(lo), pd.Series(hi))
        for x in (ax, dx):
            nodes_axis(x, nodes)
        if setup.startswith("strong"):
            ax.set_yscale("log", base=2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set_ylim(0, a[a.setup == setup].hi.max() * 1.08)
        # values at the largest node count
        rows = [f"ms per cycle at {nodes[-1]} nodes"]
        for b, o in cfgs:
            s = series(a, setup, b, o)
            s = s[s.nodes == nodes[-1]]
            if len(s):
                rows.append(f"{BUILD_LABEL[b].replace(' halo', '')}, {OV_LABEL[o].split()[1]}:  {s['mean'].iloc[0]:.1f}")
        ax.text(0.03, 0.04, "\n".join(rows), transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3,
                color=TEXT, linespacing=1.35, bbox=dict(boxstyle="round,pad=0.35", fc=SURFACE, ec=GRID))
        dx.axhline(0, color=TEXT2, lw=1, zorder=1)
        ax.set_title(SETUP_TITLE[setup])
        dx.set_xlabel("Nodes (8 GPUs each)")
    axes[0][0].set_ylabel("ms per cycle (log for strong)")
    axes[1][0].set_ylabel(f"% vs {BUILD_LABEL[REF[0]]}, ON\n(above 0 = slower)")
    fig.suptitle("opt_moment: every build and overlap setting", y=0.995, fontweight="bold")
    legend(fig, cfgs, 0.965)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    save(fig, out, "cycle_time")


def plot_efficiency(a, cfgs, out):
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(5.0 * len(SETUPS), 4.2), sharey=True)
    for ax, setup in zip(axes, SETUPS):
        nodes = sorted(a[a.setup == setup].nodes.unique())
        n0 = nodes[0]
        for b, o in cfgs:
            s = series(a, setup, b, o)
            t0 = s[s.nodes == n0]["mean"].iloc[0]
            eff = 100 * t0 / s["mean"] if setup.startswith("weak") else 100 * t0 * n0 / (s["mean"] * s.nodes)
            draw(ax, s.nodes, eff, b, o)
        ax.axhline(100, color=TEXT2, lw=1, ls=":", zorder=1)
        nodes_axis(ax, nodes)
        ax.set_ylim(60, 105)
        ax.set_title(SETUP_TITLE[setup])
        ax.set_xlabel("Nodes (8 GPUs each)")
        ax.text(0.03, 0.04, f"vs {n0} node{'s' if n0 > 1 else ''}; 100% = ideal", transform=ax.transAxes,
                color=TEXT2, fontsize=8.5)
    axes[0].set_ylabel("Scaling efficiency (%)")
    legend(fig, cfgs, 1.08)
    fig.tight_layout()
    save(fig, out, "efficiency")


def plot_bars(a, cfgs, out):
    fig, axes = plt.subplots(2, len(SETUPS), figsize=(5.0 * len(SETUPS), 0.5 * len(cfgs) * 2 + 2.6))
    for c, setup in enumerate(SETUPS):
        nodes = sorted(a[a.setup == setup].nodes.unique())
        for r, n in enumerate((nodes[0], nodes[-1])):
            ax = axes[r][c]
            sub = a[(a.setup == setup) & (a.nodes == n)]
            ref = sub[(sub.build == REF[0]) & (sub.overlap == REF[1])]["mean"].iloc[0]
            for i, (b, o) in enumerate(cfgs):
                s = sub[(sub.build == b) & (sub.overlap == o)]
                if not len(s):
                    continue
                s = s.iloc[0]
                y = len(cfgs) - 1 - i
                col = BUILD_COLOR[b]
                on = o == "overlap"
                ax.barh(y, s["mean"], height=0.7, color=col if on else SURFACE, edgecolor=col, lw=1.6,
                        hatch=None if on else "///", zorder=3)
                ax.errorbar(s["mean"], y, xerr=[[s["mean"] - s.lo], [s.hi - s["mean"]]], fmt="none",
                            ecolor=TEXT, elinewidth=1, capsize=2.5, zorder=4)
                tag = "ref" if (b, o) == REF else f"{100 * (s['mean'] / ref - 1):+.1f}%"
                ax.text(s.hi + sub.hi.max() * 0.015, y, f"{s['mean']:.1f}  ({tag})", va="center", fontsize=8.5)
            ax.set_xlim(0, sub.hi.max() * 1.32)
            ax.grid(axis="y", visible=False)
            ax.set_yticks(range(len(cfgs)))
            ax.set_yticklabels([cfg_label(*k) for k in reversed(cfgs)] if c == 0 else [])
            ax.set_title(f"{SETUP_TITLE[setup]}, {n} node{'s' if n > 1 else ''}", fontsize=10)
            if r == 1:
                ax.set_xlabel("ms per cycle (lower is better)")
    fig.text(0.5, -0.02, "filled = overlap ON, hatched = overlap OFF; whiskers = fastest/slowest repeat; "
             f"% vs {cfg_label(*REF)}", ha="center", color=TEXT2, fontsize=9)
    fig.tight_layout()
    save(fig, out, "smallest_largest")


def summary(a, cfgs, out):
    lines = ["# opt_moment: mean ms per cycle", "",
             f"In brackets: change vs `{cfg_label(*REF)}` at the same node count.", ""]
    for setup in SETUPS:
        sub = a[a.setup == setup]
        nodes = sorted(sub.nodes.unique())
        lines += [f"## {setup}", "", "| build | overlap | " + " | ".join(f"N{n}" for n in nodes) + " |",
                  "|---|---|" + "---:|" * len(nodes)]
        for b, o in cfgs:
            cells = []
            for n in nodes:
                v = sub[(sub.build == b) & (sub.overlap == o) & (sub.nodes == n)]["mean"]
                ref = sub[(sub.build == REF[0]) & (sub.overlap == REF[1]) & (sub.nodes == n)]["mean"]
                if not len(v):
                    cells.append("-")
                    continue
                t = f"{v.iloc[0]:.1f}"
                if (b, o) != REF:
                    t += f" ({100 * (v.iloc[0] / ref.iloc[0] - 1):+.1f}%)"
                cells.append(t)
            lines.append(f"| {BUILD_LABEL[b]} | {OV_LABEL[o]} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "summary_opt_moment.md").write_text("\n".join(lines))
    print("  summary_opt_moment.md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_csv", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = load(args.runs_csv)
    a = a[a.code == "opt_moment"]
    cfgs = configs(a)
    print(f"{len(a)} points, {len(cfgs)} configurations -> {args.out}")
    plot_cycle_time(a, cfgs, args.out)
    plot_efficiency(a, cfgs, args.out)
    plot_bars(a, cfgs, args.out)
    summary(a, cfgs, args.out)


if __name__ == "__main__":
    main()
