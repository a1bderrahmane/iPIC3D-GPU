"""Collect iPIC3D run results into one table (one row per run).

Understands two layouts, so new and old campaigns can be compared:

  Experiments layout   <root>/<version>/<kind>_scaling_<build>[_2xCompute]/
                           stdout_N<n>_<jobid>_r<k>      (+ N<n>/<jobid>_r<k>/*_timing_rank*.csv)
  earlier campaigns    <dir>/<kind>_scaling_<build>[_2xCompute]/
                           stdout_N<n>_<jobid>           (+ N<n>/*_timing_rank*.csv)

Parsed per run
  - stdout: "Execution time cycle: X ms [phase=..]" (per cycle), the end-of-run
    summary (Total execution, Initialization, Cycle loop)
  - solver function timers: <func>_timing_rank<r>.csv (call,ms) for every rank
Results are cached in <root>/.runs_cache.json keyed by file mtime.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CAMPAIGN_RE = re.compile(r"^(weak|strong)_scaling_(.+?)(_2[xX]Compute\d*)?$")
STDOUT_RE = re.compile(r"^stdout_N(\d+)_(\d+)(?:_r(\d+))?$")
CYCLE_RE = re.compile(r"Execution time cycle:\s*([\d.]+)\s*ms\s*(?:\[(.*)\])?")
PHASE_RE = re.compile(r"([\w+]+)=([\d.eE+-]+)")
SUMMARY_RES = {
    "total_s": re.compile(r"Total execution\s*:\s*([\d.]+)\s*sec"),
    "init_s": re.compile(r"Initialization\s*:\s*([\d.]+)\s*sec"),
    "loop_s": re.compile(r"Cycle loop\s*:\s*([\d.]+)\s*sec"),
}
TIMING_RE = re.compile(r"^(.+)_timing_rank(\d+)\.csv$")

# solver timer files -> display name
FUNC_NAMES = {
    "maxwell_image": "MaxwellImage",
    "calculate_b": "CalculateB",
    "hat_functions": "Hat functions",
}


def _mean(v):
    return statistics.fmean(v) if v else float("nan")


def parse_stdout(path: Path, warmup: int) -> dict:
    cycles, phases = [], []
    summary = {}
    with open(path, errors="ignore") as f:
        for line in f:
            m = CYCLE_RE.search(line)
            if m:
                cycles.append(float(m.group(1)))
                phases.append({k: float(v) for k, v in PHASE_RE.findall(m.group(2) or "")})
                continue
            for key, rx in SUMMARY_RES.items():
                mm = rx.search(line)
                if mm:
                    summary[key] = float(mm.group(1))
    used = cycles[warmup:] if len(cycles) > warmup else cycles
    used_ph = phases[warmup:] if len(phases) > warmup else phases
    keys = sorted({k for p in used_ph for k in p})
    out = {
        "ncycles": len(cycles),
        "cycle_ms": _mean(used),
        "cycle_ms_std": statistics.pstdev(used) if len(used) > 1 else 0.0,
        "completed": "total_s" in summary,
        **summary,
    }
    for k in keys:
        out[f"phase:{k}"] = _mean([p.get(k, 0.0) for p in used_ph])
    return out


def _read_timer(path: Path) -> list[float]:
    vals = []
    with open(path) as f:
        for r in csv.reader(f):
            try:
                vals.append(float(r[1]))
            except (IndexError, ValueError):
                pass   # header or partial line
    return vals


def parse_timers(run_dir: Path, ncycles: int, warmup: int) -> dict:
    """Per function: mean ms/call (mean over ranks), calls/cycle, ms/cycle
    (mean and max over ranks). The first `warmup` cycles' calls are dropped."""
    per_func: dict[str, list[list[float]]] = {}
    if not run_dir.is_dir():
        return {}
    files = [(p, TIMING_RE.match(p.name)) for p in run_dir.glob("*_timing_rank*.csv")]
    files = [(p, m.group(1)) for p, m in files if m]
    # thousands of small files on a parallel file system: read them concurrently
    with ThreadPoolExecutor(max_workers=32) as ex:
        for func, vals in zip((f for _, f in files), ex.map(_read_timer, (p for p, _ in files))):
            per_func.setdefault(func, []).append(vals)
    out = {}
    for func, ranks in per_func.items():
        name = FUNC_NAMES.get(func, func)
        if not ncycles:
            continue
        calls = statistics.median(len(v) for v in ranks)
        cpc = calls / ncycles
        skip = int(round(cpc * warmup))
        used_cycles = max(ncycles - warmup, 1)
        per_call = [_mean(v[skip:]) for v in ranks if len(v) > skip]
        per_cycle = [sum(v[skip:]) / used_cycles for v in ranks if len(v) > skip]
        out[f"fn:{name}:ms_per_call"] = _mean(per_call)
        out[f"fn:{name}:calls_per_cycle"] = cpc
        out[f"fn:{name}:ms_per_cycle"] = _mean(per_cycle)
        out[f"fn:{name}:ms_per_cycle_max"] = max(per_cycle) if per_cycle else float("nan")
    return out


def _runs_in_campaign(cdir: Path):
    for so in sorted(cdir.glob("stdout_N*")):
        m = STDOUT_RE.match(so.name)
        if not m:
            continue
        nodes, job, rep = int(m.group(1)), m.group(2), m.group(3)
        if rep is not None:   # Experiments layout
            rdir = cdir / f"N{nodes}" / f"{job}_r{rep}"
        else:                 # earlier campaigns: one run per N folder
            rdir = cdir / f"N{nodes}"
        yield so, rdir, nodes, job, int(rep or 1)


def collect(sources: dict[str, Path], warmup: int = 5, cache_file: Path | None = None) -> list[dict]:
    """sources: label -> folder that contains campaign folders
    (<root>/<version> for Experiments results, or an earlier results folder)."""
    cache = {}
    if cache_file and cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text())
        except json.JSONDecodeError:
            cache = {}
    rows, new_cache = [], {}
    for label, base in sources.items():
        for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
            m = CAMPAIGN_RE.match(cdir.name)
            if not m:
                continue
            kind, build, two = m.group(1), m.group(2), m.group(3)
            factor = "2x" if two else "1x"
            for so, rdir, nodes, job, rep in _runs_in_campaign(cdir):
                key = f"{so}|{so.stat().st_mtime}|{warmup}"
                if key in cache:
                    rec = cache[key]
                else:
                    rec = parse_stdout(so, warmup)
                    rec.update(parse_timers(rdir, rec["ncycles"], warmup))
                new_cache[key] = rec
                rows.append({
                    "version": label, "build": build, "kind": kind, "factor": factor,
                    "setup": f"{kind}_{factor}", "nodes": nodes, "job": job, "repeat": rep,
                    "stdout": str(so), **rec,
                })
    if cache_file:
        try:
            cache_file.write_text(json.dumps(new_cache))
        except OSError:
            pass
    return rows
