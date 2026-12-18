#!/usr/bin/env python3
"""Compare every configuration we ran: code version x halo overlap x build.

  python3 analysis/compare_all.py results/compare_all/plots/runs.csv --out results/compare_all/comparison

runs.csv comes from plot_all.py run on a root whose version folders are named
<version>_overlap / <version>_no_overlap (see results/compare_all/).

Writes:
  cycle_time_<setup>.png   per build: ms per cycle (colour = overlap ON/OFF, dashed+square =
                           before, solid+circle = opt_moment) and a zoomed row with OFF vs ON in %
  overlap_cost.png    % change of cycle time when overlap is turned off
  speedup_opt_moment.png   before / opt_moment cycle time, with and without overlap
  largest_run.png     every configuration at the largest node count, as bars
  summary_all.md           cycle-time tables for every configuration
The shaded bands (and whiskers) span the fastest to the slowest repeat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
OVERLAP_COLOR = {"overlap": BLUE, "no_overlap": ORANGE}
OVERLAP_LABEL = {"overlap": "overlap ON", "no_overlap": "overlap OFF"}
CODE_STYLE = {"before": ("--", "s", False), "opt_moment": ("-", "o", True)}
BUILD_ORDER = ["graph_no_nccl", "graph_nccl", "no_graph_no_nccl"]
BUILD_LABEL = {"graph_no_nccl": "Graphs, MPI halo", "graph_nccl": "Graphs, RCCL halo",
               "no_graph_no_nccl": "No graphs, MPI halo"}
BUILD_COLOR = {"graph_no_nccl": BLUE, "graph_nccl": ORANGE, "no_graph_no_nccl": GREEN}
SETUPS = ["weak_1x", "weak_2x", "strong_1x", "strong_2x"]
SETUP_TITLE = {"weak_1x": "Weak, 1x compute", "weak_2x": "Weak, 2x compute",
               "strong_1x": "Strong, 1x compute", "strong_2x": "Strong, 2x compute"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def load(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d = d[d.completed.astype(str).str.lower().isin(["true", "1"])] if "completed" in d else d
    d["overlap"] = d.version.str.extract(r"_((?:no_)?overlap)$")[0]
    d["code"] = d.version.str.replace(r"_(?:no_)?overlap$", "", regex=True)
    g = d.groupby(["setup", "build", "code", "overlap", "nodes"]).cycle_ms
    return g.agg(mean="mean", lo="min", hi="max", n="count").reset_index()


def nodes_axis(ax, nodes):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(nodes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def line(ax, s, color, code, label=None, ms=6):
    ls, mk, filled = CODE_STYLE[code]
    ax.plot(s.nodes, s["mean"], ls=ls, color=color, lw=2, zorder=3, label=label)
    ax.plot(s.nodes, s["mean"], ls="none", marker=mk, ms=ms, color=color,
            mfc=color if filled else SURFACE, mec=color, mew=1.6, zorder=4)
    if (s.hi - s.lo).abs().max() > 0:
        ax.fill_between(s.nodes, s.lo, s.hi, color=color, alpha=0.12, lw=0, zorder=2)


def save(fig, out: Path, name: str):
    for ext in ("png",):
        fig.savefig(out / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(" ", f"{name}.png")


def config_legend(fig, y=1.0):
    h = [Line2D([], [], color=OVERLAP_COLOR[o], ls=CODE_STYLE[c][0], lw=2, marker="o", ms=6,
                mfc=OVERLAP_COLOR[o] if CODE_STYLE[c][2] else SURFACE, mec=OVERLAP_COLOR[o])
         for c in ("before", "opt_moment") for o in ("overlap", "no_overlap")]
    lab = [f"{c}, {OVERLAP_LABEL[o]}" for c in ("before", "opt_moment") for o in ("overlap", "no_overlap")]
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, y))


def plot_cycle_time(a, out):
    """One figure per setup. Top row: ms per cycle (4 lines per build).
    Bottom row: the same data zoomed in, as % change of overlap OFF vs overlap ON,
    so configurations whose lines lie on top of each other above can be told apart."""
    builds = [b for b in BUILD_ORDER if b in set(a.build)]
    key = ["setup", "build", "code", "nodes"]
    for setup in SETUPS:
        sa = a[a.setup == setup]
        if not len(sa):
            continue
        nodes = sorted(sa.nodes.unique())
        fig, axes = plt.subplots(2, len(builds), figsize=(5.0 * len(builds), 7.4), sharex=True,
                                 sharey="row", squeeze=False, gridspec_kw={"height_ratios": [3, 2]})
        for c, b in enumerate(builds):
            ax, dx = axes[0][c], axes[1][c]
            sub = sa[sa.build == b]
            # overlap ON drawn first with bigger markers, OFF on top with smaller ones,
            # so a point hidden behind another still shows as a ring
            for ov, ms in (("overlap", 10), ("no_overlap", 5.5)):
                for code in ("before", "opt_moment"):
                    s = sub[(sub.code == code) & (sub.overlap == ov)].sort_values("nodes")
                    if len(s):
                        line(ax, s, OVERLAP_COLOR[ov], code, ms=ms)
            nodes_axis(ax, nodes)
            if setup.startswith("strong"):
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.set_ylim(0, sa.hi.max() * 1.08)
            # values at the largest node count, in the empty lower-left corner
            last = sub[sub.nodes == nodes[-1]]
            rows = [f"ms per cycle at {nodes[-1]} nodes"]
            for code in ("before", "opt_moment"):
                r = last[last.code == code]
                parts = [f"{OVERLAP_LABEL[o].split()[1]} {r[r.overlap == o]['mean'].iloc[0]:.1f}"
                         for o in ("overlap", "no_overlap") if len(r[r.overlap == o])]
                if parts:
                    rows.append(f"{code}:  " + "  /  ".join(parts))
            ax.text(0.03, 0.04, "\n".join(rows), transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.5, color=TEXT, linespacing=1.4,
                    bbox=dict(boxstyle="round,pad=0.35", fc=SURFACE, ec=GRID))
            ax.set_title(BUILD_LABEL[b], fontsize=10.5)
            if c == 0:
                ax.set_ylabel("ms per cycle" + (" (log)" if setup.startswith("strong") else ""))
            # zoomed row
            dx.axhline(0, color=TEXT2, lw=1, zorder=1)
            any_off = False
            for code in ("before", "opt_moment"):
                s = sub[sub.code == code]
                on, off = s[s.overlap == "overlap"], s[s.overlap == "no_overlap"]
                if len(off) and len(on):
                    any_off = True
                    line(dx, ratio_frame(off, on, key), TEXT if code == "opt_moment" else TEXT2, code, ms=6)
            if not any_off:
                dx.text(0.5, 0.75, "RCCL halo needs overlap:\nno overlap-OFF build exists",
                        transform=dx.transAxes, ha="center", va="center", color=TEXT2)
            nodes_axis(dx, nodes)
            dx.set_xlabel("Nodes (8 GPUs each)")
            if c == 0:
                dx.set_ylabel("overlap OFF vs ON (%)\nabove 0 = OFF slower")
        h = [Line2D([], [], color=OVERLAP_COLOR[o], ls=CODE_STYLE[c][0], lw=2, marker=CODE_STYLE[c][1],
                    ms=9 if o == "overlap" else 5.5,
                    mfc=OVERLAP_COLOR[o] if CODE_STYLE[c][2] else SURFACE, mec=OVERLAP_COLOR[o])
             for c in ("before", "opt_moment") for o in ("overlap", "no_overlap")]
        lab = [f"{c}, {OVERLAP_LABEL[o]}" for c in ("before", "opt_moment") for o in ("overlap", "no_overlap")]
        h += [Line2D([], [], color=TEXT2, ls="--", lw=2, marker="s", mfc=SURFACE, mec=TEXT2),
              Line2D([], [], color=TEXT, ls="-", lw=2, marker="o")]
        lab += ["zoom: before, OFF vs ON", "zoom: opt_moment, OFF vs ON"]
        fig.suptitle(SETUP_TITLE[setup] + " - shaded = fastest to slowest repeat", y=0.995, fontweight="bold")
        fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.965))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, out, f"cycle_time_{setup}")


def ratio_frame(num, den, key):
    """mean/lo/hi of 100*(num/den - 1); lo/hi pair the extreme repeats."""
    m = num.merge(den, on=key, suffixes=("_n", "_d"))
    m["mean"] = 100 * (m.mean_n / m.mean_d - 1)
    m["lo"] = 100 * (m.lo_n / m.hi_d - 1)
    m["hi"] = 100 * (m.hi_n / m.lo_d - 1)
    return m.sort_values("nodes")


def plot_overlap_cost(a, out):
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(4.4 * len(SETUPS), 3.8), sharey=True)
    key = ["setup", "build", "code", "nodes"]
    for ax, setup in zip(axes, SETUPS):
        sub = a[a.setup == setup]
        for b in BUILD_ORDER:
            for code in ("before", "opt_moment"):
                s = sub[(sub.build == b) & (sub.code == code)]
                on, off = s[s.overlap == "overlap"], s[s.overlap == "no_overlap"]
                if not len(off):
                    continue
                m = ratio_frame(off, on, key)
                line(ax, m, BUILD_COLOR[b], code)
        ax.axhline(0, color=TEXT2, lw=1, zorder=1)
        nodes_axis(ax, sorted(sub.nodes.unique()))
        ax.set_title(SETUP_TITLE[setup])
        ax.set_xlabel("Nodes (8 GPUs each)")
    axes[0].set_ylabel("Cycle time change with overlap OFF (%)\n(above 0 = slower without overlap)")
    h = [Line2D([], [], color=BUILD_COLOR[b], ls=CODE_STYLE[c][0], lw=2, marker="o", ms=6,
                mfc=BUILD_COLOR[b] if CODE_STYLE[c][2] else SURFACE, mec=BUILD_COLOR[b])
         for c in ("before", "opt_moment") for b in ("graph_no_nccl", "no_graph_no_nccl")]
    lab = [f"{c}, {BUILD_LABEL[b]}" for c in ("before", "opt_moment") for b in ("graph_no_nccl", "no_graph_no_nccl")]
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    save(fig, out, "overlap_cost")


def plot_speedup(a, out):
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(4.4 * len(SETUPS), 3.8), sharey=True)
    key = ["setup", "build", "overlap", "nodes"]
    for ax, setup in zip(axes, SETUPS):
        sub = a[a.setup == setup]
        for b in BUILD_ORDER:
            for ov in ("overlap", "no_overlap"):
                s = sub[(sub.build == b) & (sub.overlap == ov)]
                bef, aft = s[s.code == "before"], s[s.code == "opt_moment"]
                if not len(aft):
                    continue
                m = bef.merge(aft, on=key, suffixes=("_b", "_a")).sort_values("nodes")
                m["mean"], m["lo"], m["hi"] = m.mean_b / m.mean_a, m.lo_b / m.hi_a, m.hi_b / m.lo_a
                ls = "-" if ov == "overlap" else "--"
                c = BUILD_COLOR[b]
                ax.plot(m.nodes, m["mean"], ls=ls, color=c, lw=2, zorder=3)
                ax.plot(m.nodes, m["mean"], ls="none", marker="o", ms=6, color=c,
                        mfc=c if ov == "overlap" else SURFACE, mec=c, mew=1.6, zorder=4)
        ax.axhline(1, color=TEXT2, lw=1, zorder=1)
        nodes_axis(ax, sorted(sub.nodes.unique()))
        ax.set_ylim(0.9, None)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
        ax.set_title(SETUP_TITLE[setup])
        ax.set_xlabel("Nodes (8 GPUs each)")
    axes[0].set_ylabel("Speed-up of opt_moment over before\n(before ms / opt_moment ms)")
    h, lab = [], []
    for b in BUILD_ORDER:
        for ov in ("overlap", "no_overlap"):
            if b == "graph_nccl" and ov == "no_overlap":
                continue
            c = BUILD_COLOR[b]
            h.append(Line2D([], [], color=c, ls="-" if ov == "overlap" else "--", lw=2, marker="o", ms=6,
                            mfc=c if ov == "overlap" else SURFACE, mec=c))
            lab.append(f"{BUILD_LABEL[b]}, {OVERLAP_LABEL[ov]}")
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    save(fig, out, "speedup_opt_moment")


def configs(a):
    rows = []
    for code in ("before", "opt_moment"):
        for b in BUILD_ORDER:
            for ov in ("overlap", "no_overlap"):
                if len(a[(a.code == code) & (a.build == b) & (a.overlap == ov)]):
                    rows.append((code, b, ov))
    return rows


def plot_largest(a, out):
    cfgs = configs(a)
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(4.6 * len(SETUPS), 0.42 * len(cfgs) + 1.6), sharey=True)
    for ax, setup in zip(axes, SETUPS):
        sub = a[a.setup == setup]
        n = sub.nodes.max()
        sub = sub[sub.nodes == n]
        ys, vals = [], []
        for i, (code, b, ov) in enumerate(cfgs):
            r = sub[(sub.code == code) & (sub.build == b) & (sub.overlap == ov)]
            if not len(r):
                continue
            r = r.iloc[0]
            y = len(cfgs) - 1 - i
            c = BUILD_COLOR[b]
            solid = code == "opt_moment"
            hatch = None if ov == "overlap" else "///"
            # hatch lines take the edge colour: white on filled bars, then redraw the outline
            ax.barh(y, r["mean"], height=0.72, color=c if solid else SURFACE,
                    edgecolor=SURFACE if solid else c, lw=0, hatch=hatch, zorder=3)
            ax.barh(y, r["mean"], height=0.72, color="none", edgecolor=c, lw=1.6, zorder=3.5)
            ax.errorbar(r["mean"], y, xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt="none",
                        ecolor=TEXT, elinewidth=1, capsize=2.5, zorder=4)
            ax.text(r.hi + sub.hi.max() * 0.015, y, f"{r['mean']:.1f}", va="center", fontsize=8.5, color=TEXT)
            ys.append(y), vals.append(r["mean"])
        ax.set_xlim(0, sub.hi.max() * 1.18)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{SETUP_TITLE[setup]}, {n} nodes")
        ax.set_xlabel("ms per cycle (lower is better)")
    axes[0].set_yticks(range(len(cfgs)))
    axes[0].set_yticklabels([f"{c}  {BUILD_LABEL[b]}  {OVERLAP_LABEL[o]}" for c, b, o in reversed(cfgs)])
    fig.text(0.5, -0.03, "filled = opt_moment, outlined = before; hatched = overlap OFF; whiskers = fastest/slowest repeat",
             ha="center", color=TEXT2, fontsize=9)
    fig.tight_layout()
    save(fig, out, "largest_run")


def summary(a, out):
    cfgs = configs(a)
    lines = ["# Every configuration: mean ms per cycle", "",
             "In brackets: change vs `before, overlap ON` for the same build and node count.", ""]
    for setup in SETUPS:
        sub = a[a.setup == setup]
        nodes = sorted(sub.nodes.unique())
        lines += [f"## {setup}", "", "| code | build | overlap | " + " | ".join(f"N{n}" for n in nodes) + " |",
                  "|---|---|---|" + "---:|" * len(nodes)]
        for code, b, ov in cfgs:
            cells = []
            for n in nodes:
                r = sub[(sub.code == code) & (sub.build == b) & (sub.overlap == ov) & (sub.nodes == n)]
                base = sub[(sub.code == "before") & (sub.build == b) & (sub.overlap == "overlap") & (sub.nodes == n)]
                if not len(r):
                    cells.append("-")
                    continue
                v = r["mean"].iloc[0]
                txt = f"{v:.1f}"
                if len(base) and not (code == "before" and ov == "overlap"):
                    txt += f" ({100 * (v / base['mean'].iloc[0] - 1):+.1f}%)"
                cells.append(txt)
            lines.append(f"| {code} | {BUILD_LABEL[b]} | {OVERLAP_LABEL[ov]} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "summary_all.md").write_text("\n".join(lines))
    print("  summary_all.md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs_csv", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a = load(args.runs_csv)
    print(f"{len(a)} points -> {args.out}")
    plot_cycle_time(a, args.out)
    plot_overlap_cost(a, args.out)
    plot_speedup(a, args.out)
    plot_largest(a, args.out)
    summary(a, args.out)


if __name__ == "__main__":
    main()
