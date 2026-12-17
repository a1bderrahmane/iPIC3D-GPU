#!/usr/bin/env python3
"""List every profile (Perfetto .pftrace, nsys report) with the run it belongs to.

  python3 tools/list_profiles.py                      # profiles/ + earlier traces
  python3 tools/list_profiles.py --extra /path/to/other/traces
  python3 tools/list_profiles.py --top 8              # more kernels per profile

Writes profiles/INDEX.md (readable list, top kernels per profile) and
profiles/index.csv (one row per trace file). Run details come from the
run_info.txt that profile.sh writes next to each trace; profiles from
elsewhere (--extra) are listed with what can be read from their folder.
"""
import argparse
import csv
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACE_EXT = (".pftrace", ".nsys-rep", ".otf2", ".rpd")
DEFAULT_EXTRA = ["/pfs/lustrep4/users/bouziane/iPIC3D-GPU/rocprof_traces"]


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def run_info(trace: Path) -> dict:
    for d in (trace.parent, trace.parent.parent):
        p = d / "run_info.txt"
        if p.exists():
            info = {}
            text = p.read_text()
            if "profiler=" in text:
                info["level"] = "full" if "hip-runtime-trace" in text else "kernels"
            for line in text.splitlines():
                for k, v in re.findall(r"(\w+)=(\S+)", line):
                    info.setdefault(k, v)
            inp = info.get("input")
            if inp and Path(inp).exists():
                m = re.search(r"^\s*ncycles\s*=\s*(\d+)", Path(inp).read_text(), re.M)
                if m:
                    info["cycles"] = m.group(1)
            return info
    return {}


def top_kernels(trace: Path, n: int):
    stem = trace.name.replace("_results.pftrace", "")
    for cand in [trace.parent / f"{stem}_kernel_stats.csv"] + sorted(trace.parent.glob("*kernel_stats.csv")):
        if cand.exists():
            with open(cand) as f:
                rows = list(csv.DictReader(f))
            rows.sort(key=lambda r: -float(r.get("TotalDurationNs", 0) or 0))
            total = sum(float(r.get("TotalDurationNs", 0) or 0) for r in rows) or 1
            out = []
            for r in rows[:n]:
                name = re.sub(r"^void ", "", r["Name"]).split("(")[0]
                out.append((name[:60], float(r["TotalDurationNs"]) / total * 100,
                            float(r.get("AverageNs", 0) or 0) / 1e3, int(r.get("Calls", 0) or 0)))
            return out
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default=str(ROOT / "profiles"))
    ap.add_argument("--extra", action="append", default=None, help="more folders to scan (repeatable)")
    ap.add_argument("--top", type=int, default=5, help="kernels listed per profile")
    a = ap.parse_args()
    extra = a.extra if a.extra is not None else [p for p in DEFAULT_EXTRA if Path(p).exists()]

    entries = []
    for base, origin in [(Path(a.profiles), "Experiments")] + [(Path(p), "earlier") for p in extra]:
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or not f.name.endswith(TRACE_EXT):
                continue
            info = run_info(f)
            m = re.search(r"rank(\d+)", f.name)
            st = f.stat()
            entries.append({
                "origin": origin,
                "setup": info.get("setup", "?"), "nodes": info.get("nodes", "?"),
                "version": info.get("version", "?"), "build": info.get("build", "?"),
                "rank": m.group(1) if m else "?", "level": info.get("level", "?"), "cycles": info.get("cycles", "?"),
                "jobid": info.get("jobid", "?"),
                "size": st.st_size, "date": dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "path": str(f), "_top": top_kernels(f, a.top),
            })

    out = Path(a.profiles)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["origin", "setup", "nodes", "version", "build", "rank", "level", "cycles", "jobid", "size", "date", "path"]
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(entries)

    lines = ["# Profiles", "",
             "Open a `.pftrace` at <https://ui.perfetto.dev> (Open trace file). The page runs in your",
             "browser; the trace is not uploaded. Copy the file to your laptop first, for example",
             "`rsync -av lumi:<path> .`. For traces over about 1 GB, see the README.", "",
             f"{len(entries)} trace file(s). Generated {dt.datetime.now():%Y-%m-%d %H:%M} by tools/list_profiles.py.", "",
             "| # | from | setup | nodes | version | build | rank | trace level | cycles | size | date | file |",
             "|---:|---|---|---:|---|---|---:|---|---:|---:|---|---|"]
    for i, e in enumerate(entries, 1):
        lines.append(f"| {i} | {e['origin']} | {e['setup']} | {e['nodes']} | {e['version']} | {e['build']} | "
                     f"{e['rank']} | {e['level']} | {e['cycles']} | {human(e['size'])} | {e['date']} | `{e['path']}` |")
    lines.append("")
    tops = [(i, e) for i, e in enumerate(entries, 1) if e["_top"]]
    if tops:
        lines += ["## Top kernels per profile (share of GPU kernel time)", ""]
        for i, e in tops:
            lines += [f"**#{i}** {e['setup']} N{e['nodes']} {e['version']} {e['build']} rank {e['rank']}", "",
                      "| kernel | share | avg per call | calls |", "|---|---:|---:|---:|"]
            for name, share, avg, calls in e["_top"]:
                lines.append(f"| `{name}` | {share:.1f}% | {avg:,.1f} us | {calls} |")
            lines.append("")
    (out / "INDEX.md").write_text("\n".join(lines) + "\n")
    print(f"{len(entries)} trace(s) -> {out / 'INDEX.md'}, {out / 'index.csv'}")


if __name__ == "__main__":
    main()
