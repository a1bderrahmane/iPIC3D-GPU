#!/usr/bin/env python3
"""Plots and tables for the iPIC3D scaling campaigns.

  python3 analysis/plot_all.py results/main
  python3 analysis/plot_all.py results/main --add previous=/path/to/share/scaling/weak
  python3 analysis/plot_all.py results/main --versions after --builds graph_no_nccl

<root> holds one folder per code version (before/, after/, ...), each with the
campaign folders written by scaling.sh. --add LABEL=DIR adds any folder that
holds campaign folders (for example the earlier share/scaling/weak campaigns)
as one more "version" called LABEL.

Writes to <root>/plots (or --out):
  weak_scaling.png       time per cycle + weak efficiency, 1x | 2x
  strong_scaling.png     time per cycle + speedup + efficiency, 1x | 2x
  speedup_vs_<base>.png  per build: cycle time of <base> / each version
  total_time.png         whole-run wall time (init + cycle loop)
  solver_functions_<setup>.png   MaxwellImage, CalculateB, Hat functions, field solve
  phases_<setup>.png     where a cycle goes (stacked phases) per version x build
  runs.csv                    one row per run (everything parsed)
  summary.md                  tables: cycle time per N, version vs base
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ipic3d_runs  # noqa: E402

# ----------------------------------------------------------------- style
# Categorical palette (validated colour order; first three slots are safe for
# colour-blind readers even when every pair of lines can meet). Identity is
# never colour alone: versions also differ by line style and marker fill.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BUILD_LABEL = {
    "graph_no_nccl": "Graphs, MPI halo",
    "graph_nccl": "Graphs, RCCL halo",
    "no_graph_no_nccl": "No graphs, MPI halo",
}
BUILD_ORDER = ["graph_no_nccl", "graph_nccl", "no_graph_no_nccl"]
VERSION_STYLE = [  # by position in the version list: (linestyle, marker, filled)
    ("-", "o", True), ("--", "o", False), (":", "s", False), ("-.", "^", False),
]
SETUP_TITLE = {"1x": "1x compute", "2x": "2x compute (2x field cells, same particles)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round", "savefig.dpi": 170, "savefig.bbox": "tight",
})


def color_of(build: str, builds: list[str]) -> str:
    order = [b for b in BUILD_ORDER if b in builds] + [b for b in builds if b not in BUILD_ORDER]
    return PALETTE[order.index(build) % len(PALETTE)]


NAMED_STYLE = {"opt_moment": ("-", "o", True), "before": ("--", "o", False)}

# Display name of a version folder. The data stays in after/ (scaling.sh and profile.sh
# write there); the plots call that code opt_moment (commit 22c9ca8). after_overlap etc.
# become opt_moment_overlap etc.
VERSION_RENAME = {"after": "opt_moment"}


def display_version(v: str) -> str:
    for old, new in VERSION_RENAME.items():
        if v == old or v.startswith(old + "_"):
            return new + v[len(old):]
    return v


def style_of(version: str, versions: list[str]):
    """opt_moment: solid, filled markers; before: dashed, hollow; any other version: next free style."""
    if version in NAMED_STYLE:
        return NAMED_STYLE[version]
    others = [v for v in versions if v not in NAMED_STYLE]
    return VERSION_STYLE[2 + others.index(version) % (len(VERSION_STYLE) - 2)]


def plot_series(ax, xs, ys, version, build, versions, builds, lo=None, hi=None):
    ls, mk, filled = style_of(version, versions)
    c = color_of(build, builds)
    ax.plot(xs, ys, ls=ls, color=c, lw=2, zorder=3)
    ax.plot(xs, ys, ls="none", marker=mk, ms=7, color=c, mfc=c if filled else SURFACE,
            mec=c, mew=1.8, zorder=4)
    if lo is not None and any(l != h for l, h in zip(lo, hi)):
        ax.fill_between(xs, lo, hi, color=c, alpha=0.10, lw=0, zorder=2)


def nodes_axis(ax, nodes):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(nodes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlim(nodes[0] / 1.25, nodes[-1] * 1.25)
    ax.set_xlabel("Nodes (8 GPUs each)")


def legend_handles(versions, builds):
    h = []
    for b in [b for b in BUILD_ORDER if b in builds] + [b for b in builds if b not in BUILD_ORDER]:
        h.append(Line2D([], [], color=color_of(b, builds), lw=2.5, label=BUILD_LABEL.get(b, b)))
    for v in versions:
        ls, mk, filled = style_of(v, versions)
        h.append(Line2D([], [], color=TEXT2, ls=ls, marker=mk, ms=7, mfc=TEXT2 if filled else SURFACE,
                        mec=TEXT2, mew=1.8, lw=2, label=f"version: {v}"))
    return h


def fig_legend(fig, versions, builds, y=1.0):
    fig.legend(handles=legend_handles(versions, builds), loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=len(builds) + len(versions), fontsize=9.5, handlelength=3.2, columnspacing=1.6)


def titled_legend(fig, handles, title, ncol=None):
    """Legend above the plots whose title is the figure caption (cannot overlap)."""
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                     ncol=ncol or len(handles), fontsize=9.5, handlelength=3.2, columnspacing=1.6,
                     title=title, title_fontsize=10.5)
    leg.get_title().set_color(TEXT2)
    leg._legend_box.sep = 8


def save(fig, out: Path, name: str):
    for ext in ("png",):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.png")


# ----------------------------------------------------------------- data helpers
def ok(r):
    return r["completed"] and not math.isnan(r.get("cycle_ms", float("nan")))


def agg(rows, key):
    """(version, build, setup, nodes) -> list of values of `key` over repeats"""
    d = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if ok(r) and v is not None and not (isinstance(v, float) and math.isnan(v)):
            d[(r["version"], r["build"], r["setup"], r["nodes"])].append(v)
    return d


def series(d, version, build, setup):
    pts = sorted((n, vals) for (v, b, s, n), vals in d.items() if (v, b, s) == (version, build, setup))
    xs = [n for n, _ in pts]
    mean = [statistics.fmean(v) for _, v in pts]
    lo = [min(v) for _, v in pts]
    hi = [max(v) for _, v in pts]
    return xs, mean, lo, hi


def present(rows, kind):
    vs, bs, ns = [], [], set()
    for r in rows:
        if r["kind"] == kind and ok(r):
            vs.append(r["version"]) if r["version"] not in vs else None
            bs.append(r["build"]) if r["build"] not in bs else None
            ns.add(r["nodes"])
    return vs, bs, sorted(ns)


# ----------------------------------------------------------------- figures
def fig_weak(rows, versions, builds, out):
    vs, bs, nodes = present(rows, "weak")
    if not nodes:
        return
    vs = [v for v in versions if v in vs]
    bs = [b for b in builds if b in bs]
    d = agg(rows, "cycle_ms")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.12, "wspace": 0.16})
    for col, factor in enumerate(("1x", "2x")):
        setup = f"weak_{factor}"
        a_t, a_e = axes[0, col], axes[1, col]
        for v in vs:
            for b in bs:
                xs, m, lo, hi = series(d, v, b, setup)
                if not xs:
                    continue
                plot_series(a_t, xs, m, v, b, vs, bs, lo, hi)
                plot_series(a_e, xs, [100 * m[0] / y for y in m], v, b, vs, bs)
        a_t.set_title(f"Weak scaling, {SETUP_TITLE[factor]}", loc="left")
        a_t.set_ylabel("Time per cycle (ms)")
        a_t.set_ylim(bottom=0)
        a_e.axhline(100, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        a_e.set_ylabel(f"Weak efficiency (%)\nvs {nodes[0]} node{'s' if nodes[0] > 1 else ''}")
        a_e.set_ylim(0, 115)
        nodes_axis(a_e, nodes)
    fig_legend(fig, vs, bs, y=0.92)
    fig.suptitle("Constant work per GPU (64³ cells, 4 species x 448 particles/cell); lower time is better",
                 y=0.985, fontsize=10, color=TEXT2)
    save(fig, out, "weak_scaling")


def fig_strong(rows, versions, builds, out):
    vs, bs, nodes = present(rows, "strong")
    if not nodes:
        return
    vs = [v for v in versions if v in vs]
    bs = [b for b in builds if b in bs]
    d = agg(rows, "cycle_ms")
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1], "hspace": 0.12, "wspace": 0.16})
    for col, factor in enumerate(("1x", "2x")):
        setup = f"strong_{factor}"
        a_t, a_s, a_e = axes[:, col]
        n0 = None
        for v in vs:
            for b in bs:
                xs, m, lo, hi = series(d, v, b, setup)
                if not xs:
                    continue
                n0 = xs[0] if n0 is None else min(n0, xs[0])
                plot_series(a_t, xs, m, v, b, vs, bs, lo, hi)
                sp = [m[0] / y for y in m]
                plot_series(a_s, xs, sp, v, b, vs, bs)
                plot_series(a_e, xs, [100 * s * xs[0] / x for s, x in zip(sp, xs)], v, b, vs, bs)
        a_t.set_title(f"Strong scaling, {SETUP_TITLE[factor]}", loc="left")
        a_t.set_yscale("log", base=2)
        a_t.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a_t.set_ylabel("Time per cycle (ms, log)")
        if n0:
            ideal_x = [n for n in nodes if n >= n0]
            a_s.plot(ideal_x, [n / n0 for n in ideal_x], color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
            a_s.annotate("ideal", (ideal_x[-1], ideal_x[-1] / n0), xytext=(-4, 4),
                         textcoords="offset points", ha="right", color=TEXT2, fontsize=9)
        a_s.set_yscale("log", base=2)
        a_s.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        a_s.set_ylabel(f"Speedup vs {n0} nodes")
        a_e.axhline(100, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        a_e.set_ylabel("Parallel efficiency (%)")
        a_e.set_ylim(0, 115)
        nodes_axis(a_e, nodes)
    fig_legend(fig, vs, bs, y=0.925)
    fig.suptitle("Fixed global problem (256³ cells; 2x: 256x512x256)", y=0.975, fontsize=10, color=TEXT2)
    save(fig, out, "strong_scaling")


def fig_speedup(rows, versions, builds, base, out):
    others = [v for v in versions if v != base]
    if base not in versions or not others:
        return
    d = agg(rows, "cycle_ms")
    setups = [s for s in ipic3d_setups() if any(r["setup"] == s for r in rows)]
    fig, axes = plt.subplots(1, len(setups), figsize=(4.0 * len(setups), 4.2), sharey=True, squeeze=False)
    allnodes = sorted({r["nodes"] for r in rows if ok(r)})
    ymax = 1.0
    for ax, setup in zip(axes[0], setups):
        ends = []   # (node, ratio) at the largest node count, labelled once per panel
        for v in others:
            for b in builds:
                xb, mb, _, _ = series(d, base, b, setup)
                xv, mv, _, _ = series(d, v, b, setup)
                common = sorted(set(xb) & set(xv))
                if not common:
                    continue
                ratio = [mb[xb.index(n)] / mv[xv.index(n)] for n in common]
                ymax = max(ymax, *ratio)
                plot_series(ax, common, ratio, v, b, versions, builds)
                ends.append((common[-1], ratio[-1]))
        if ends:
            n_last = max(n for n, _ in ends)
            vals = [r for n, r in ends if n == n_last]
            txt = f"{min(vals):.2f}x" if max(vals) - min(vals) < 0.005 else f"{min(vals):.2f}-{max(vals):.2f}x"
            ax.annotate(txt, (n_last, max(vals)), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
        ax.axhline(1, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_title(setup.replace("_", " "), loc="left")
        nodes_axis(ax, [n for n in allnodes if any(r["setup"] == setup and r["nodes"] == n for r in rows)])
    axes[0, 0].set_ylabel(f"Speedup: cycle time {base} / version")
    axes[0, 0].set_ylim(0, ymax * 1.15)
    fig.legend(handles=legend_handles(others, builds), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(builds) + len(others), fontsize=9.5, handlelength=3.2)
    save(fig, out, f"speedup_vs_{base}")


def fig_total_time(rows, versions, builds, out):
    """Whole run: initialisation + cycle loop, stacked, per node count."""
    setups = [s for s in ipic3d_setups() if any(r["setup"] == s and ok(r) for r in rows)]
    if not setups:
        return
    di, dl = agg(rows, "init_s"), agg(rows, "loop_s")
    combos = [(v, b) for v in versions for b in builds]
    fig, axes = plt.subplots(len(setups), 1, figsize=(13, 3.3 * len(setups)), squeeze=False)
    for ax, setup in zip(axes[:, 0], setups):
        nodes = sorted({n for (v, b, s, n) in dl if s == setup})
        width = 0.8 / max(len(combos), 1)
        for i, (v, b) in enumerate(combos):
            xs, ys_i, ys_l = [], [], []
            for j, n in enumerate(nodes):
                if (v, b, setup, n) in dl:
                    xs.append(j - 0.4 + width * (i + 0.5))
                    ys_i.append(statistics.fmean(di.get((v, b, setup, n), [0.0])))
                    ys_l.append(statistics.fmean(dl[(v, b, setup, n)]))
            if not xs:
                continue
            c = color_of(b, builds)
            ls, mk, filled = style_of(v, versions)
            bw = width * 0.86
            ax.bar(xs, ys_l, bw, color=c if filled else SURFACE, edgecolor=c, lw=1.4, zorder=3,
                   hatch=None if filled else "////")
            ax.bar(xs, ys_i, bw, bottom=ys_l, color="#d9d9d9", edgecolor=SURFACE, lw=0.8, zorder=3)
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels([f"{n} node{'s' if n > 1 else ''}" for n in nodes])
        ax.grid(axis="x", visible=False)
        ax.set_title(setup.replace("_", " "), loc="left")
        ax.set_ylabel("Wall time (s)")
    handles = []
    for b in builds:
        c = color_of(b, builds)
        for v in versions:
            filled = style_of(v, versions)[2]
            handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=c if filled else SURFACE, edgecolor=c,
                                         hatch=None if filled else "////", label=f"{v}: {BUILD_LABEL.get(b, b)}"))
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#d9d9d9", label="initialisation (on top)"))
    fig.tight_layout()
    titled_legend(fig, handles, "Whole simulation wall time: cycle loop (coloured; hatched = before) + initialisation (grey)", ncol=4)
    save(fig, out, "total_time")


FUNCS = [
    ("fn:MaxwellImage:ms_per_cycle", "MaxwellImage (GMRES operator)\nms per cycle"),
    ("fn:MaxwellImage:ms_per_call", "MaxwellImage\nms per call"),
    ("fn:CalculateB:ms_per_call", "CalculateB\nms per call"),
    ("fn:Hat functions:ms_per_call", "Hat functions\nms per call"),
    ("phase:field", "Field solve (stdout 'field')\nms per cycle"),
]


def fig_functions(rows, versions, builds, out):
    for setup in ipic3d_setups():
        rs = [r for r in rows if r["setup"] == setup and ok(r)]
        if not rs:
            continue
        keys = [(k, t) for k, t in FUNCS if any(k in r for r in rs)]
        if not keys:
            continue
        nodes = sorted({r["nodes"] for r in rs})
        fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.9), squeeze=False)
        for ax, (k, title) in zip(axes[0], keys):
            d = agg(rs, k)
            for v in versions:
                for b in builds:
                    xs, m, lo, hi = series(d, v, b, setup)
                    if xs:
                        plot_series(ax, xs, m, v, b, versions, builds, lo, hi)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_ylim(bottom=0)
            nodes_axis(ax, nodes)
        axes[0, 0].set_ylabel("ms (mean over ranks)")
        fig.tight_layout()
        titled_legend(fig, legend_handles(versions, builds),
                      f"Solver functions, {setup.replace('_', ' ')} (mean over ranks, first cycles excluded)")
        save(fig, out, f"solver_functions_{setup}")


PHASE_LABEL = {
    "exchange+sort+moments": "particle exchange + sort + moments",
    "mover+out": "particle mover",
    "B": "B update (incl. waiting for moments)",
    "field": "field solve (E, GMRES)",
    "momentsAwait": "waiting for moments",
}


def fig_phases(rows, versions, builds, out):
    for setup in ipic3d_setups():
        rs = [r for r in rows if r["setup"] == setup and ok(r)]
        if not rs:
            continue
        phase_keys = defaultdict(float)
        for r in rs:
            for k, v in r.items():
                if k.startswith("phase:"):
                    phase_keys[k] += v
        # keep phases that matter (> 1% of the total), largest first
        total = sum(phase_keys.values()) or 1
        keys = [k for k, v in sorted(phase_keys.items(), key=lambda kv: -kv[1]) if v / total > 0.01][:7]
        combos = [(v, b) for b in builds for v in versions if any(r["version"] == v and r["build"] == b for r in rs)]
        nodes = sorted({r["nodes"] for r in rs})
        fig, axes = plt.subplots(1, len(combos), figsize=(2.9 * len(combos) + 1, 4.4), sharey=True, squeeze=False)
        dd = {k: agg(rs, k) for k in keys}
        for ax, (v, b) in zip(axes[0], combos):
            bottom = [0.0] * len(nodes)
            for i, k in enumerate(keys):
                vals = [statistics.fmean(dd[k].get((v, b, setup, n), [0.0])) for n in nodes]
                ax.bar(range(len(nodes)), vals, 0.62, bottom=bottom, color=PALETTE[i % len(PALETTE)],
                       edgecolor=SURFACE, linewidth=1.2, zorder=3)
                bottom = [x + y for x, y in zip(bottom, vals)]
            for j, t in enumerate(bottom):
                if t > 0:
                    ax.annotate(f"{t:.0f}", (j, t), xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=8, color=TEXT2)
            ax.set_xticks(range(len(nodes)))
            ax.set_xticklabels([str(n) for n in nodes])
            ax.set_xlabel("Nodes")
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{v}\n{BUILD_LABEL.get(b, b)}", loc="left", fontsize=9.5)
        axes[0, 0].set_ylabel("ms per cycle")
        handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[i % len(PALETTE)],
                                 label=PHASE_LABEL.get(k[6:], k[6:])) for i, k in enumerate(keys)]
        fig.tight_layout()
        titled_legend(fig, handles, f"Where a cycle goes, {setup.replace('_', ' ')}: phases from stdout, ms per cycle (total on top)",
                      ncol=min(4, len(handles)))
        save(fig, out, f"phases_{setup}")


def ipic3d_setups():
    return ["weak_1x", "weak_2x", "strong_1x", "strong_2x"]


# ----------------------------------------------------------------- tables
def write_tables(rows, versions, builds, base, out):
    cols = sorted({k for r in rows for k in r})
    first = ["version", "build", "setup", "nodes", "repeat", "job", "completed", "cycle_ms", "cycle_ms_std",
             "total_s", "init_s", "loop_s"]
    cols = first + [c for c in cols if c not in first]
    with open(out / "runs.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in sorted(rows, key=lambda r: (r["setup"], r["version"], r["build"], r["nodes"], r["repeat"])):
            f.write(",".join(_csv(r.get(c, "")) for c in cols) + "\n")
    d = agg(rows, "cycle_ms")
    lines = ["# iPIC3D scaling summary", "",
             "Mean time per cycle in ms (first cycles excluded); in brackets: change vs "
             f"`{base}` for the same build and node count.", ""]
    for setup in ipic3d_setups():
        nodes = sorted({n for (v, b, s, n) in d if s == setup})
        if not nodes:
            continue
        lines += [f"## {setup}", "", "| version | build | " + " | ".join(f"N{n}" for n in nodes) + " |",
                  "|---|---|" + "---:|" * len(nodes)]
        for b in builds:
            for v in versions:
                cells = []
                for n in nodes:
                    vals = d.get((v, b, setup, n))
                    if not vals:
                        cells.append("")
                        continue
                    m = statistics.fmean(vals)
                    cell = f"{m:.1f}"
                    bv = d.get((base, b, setup, n))
                    if v != base and bv:
                        cell += f" ({100 * (m / statistics.fmean(bv) - 1):+.1f}%)"
                    cells.append(cell)
                if any(cells):
                    lines.append(f"| {v} | {BUILD_LABEL.get(b, b)} | " + " | ".join(cells) + " |")
        lines.append("")
    failed = [r for r in rows if not ok(r)]
    if failed:
        lines += ["## Runs without a complete result", ""]
        lines += [f"- {r['version']} {r['build']} {r['setup']} N{r['nodes']}: {r['stdout']}" for r in failed]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("  runs.csv, summary.md")


def _csv(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    s = str(v)
    return f'"{s}"' if "," in s else s


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="results/<tag> (contains one folder per version)")
    ap.add_argument("--add", action="append", default=[], metavar="LABEL=DIR",
                    help="extra folder of campaign folders, shown as version LABEL")
    ap.add_argument("--out", help="output folder (default <root>/plots)")
    ap.add_argument("--versions", help="comma list, sets order (default: all found; 'before' and 'opt_moment' first; folder names or display names)")
    ap.add_argument("--builds", help="comma list (default: all found)")
    ap.add_argument("--base", default="before", help="version the others are compared to (default before)")
    ap.add_argument("--warmup", type=int, default=5, help="cycles skipped at the start of each run (default 5)")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    sources = {p.name: p for p in sorted(root.iterdir()) if p.is_dir() and p.name not in ("jobs", "plots")}
    for item in a.add:
        label, _, path = item.partition("=")
        sources[label] = Path(path).resolve()
    rows = ipic3d_runs.collect(sources, warmup=a.warmup, cache_file=root / ".runs_cache.json")
    if not rows:
        sys.exit(f"no runs found under {root}")
    for r in rows:
        r["version"] = display_version(r["version"])
    a.base = display_version(a.base)
    found_v = list(dict.fromkeys(r["version"] for r in rows))
    versions = [display_version(v) for v in a.versions.split(",")] if a.versions else (
        [v for v in ("before", "opt_moment") if v in found_v] + [v for v in found_v if v not in ("before", "opt_moment")])
    found_b = list(dict.fromkeys(r["build"] for r in rows))
    builds = a.builds.split(",") if a.builds else [b for b in BUILD_ORDER if b in found_b] + [
        b for b in found_b if b not in BUILD_ORDER]
    rows = [r for r in rows if r["version"] in versions and r["build"] in builds]
    out = Path(a.out) if a.out else root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} runs ({sum(ok(r) for r in rows)} complete); versions {versions}; builds {builds}")
    print(f"writing to {out}")
    fig_weak(rows, versions, builds, out)
    fig_strong(rows, versions, builds, out)
    fig_speedup(rows, versions, builds, a.base, out)
    fig_total_time(rows, versions, builds, out)
    fig_functions(rows, versions, builds, out)
    fig_phases(rows, versions, builds, out)
    write_tables(rows, versions, builds, a.base, out)


if __name__ == "__main__":
    main()
