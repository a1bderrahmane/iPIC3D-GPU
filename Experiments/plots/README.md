# Story plots: Baseline → Graphs → NCCL → Optimized Moments

Regenerate (about 30 s, reads `data/runs.csv`):

```bash
/opt/cray/pe/python/3.11.7/bin/python3 analysis/plot_story.py
```

`data/runs.csv` is the per-run table that `plot_all.py` parsed from `results/compare_all`
(2 repeats per point, 100 cycles, first 5 skipped). To refresh it after new runs:
`plot_all.py results/compare_all --versions before_overlap,before_no_overlap,after_overlap,after_no_overlap --base before_overlap --out /tmp/x`, then copy `/tmp/x/runs.csv` here.

| Version | Code | Build | Overlap |
|---|---|---|---|
| **Baseline** (gray) | `before` (4f027bf) | no graphs, MPI halo | ON / OFF |
| **Graphs** (blue) | `before` | HIP graphs, MPI halo | ON / OFF |
| **Graphs + NCCL** (orange) | `before` | HIP graphs, RCCL halo | ON only (OFF build does not compile) |
| **Optimized Moments** (aqua) | `after` = 22c9ca8 | HIP graphs, MPI halo | ON / OFF |

Solid line + filled marker = overlap ON; dashed + hollow = overlap OFF. Bands = min-max of repeats.

| Folder | Story step | Files |
|---|---|---|
| `01_baseline` | the starting point | `weak_scaling` (time + weak efficiency, 1x/2x), `strong_scaling` (time, speedup, efficiency), `cycle_breakdown` (where the cycle goes) |
| `02_graphs` | graphs on the 3 solver functions (+ `characterization/`: profiling metrics, setup for the report) | `solver_functions_{weak,strong}` (MaxwellImage, CalculateB, Hat functions, ms/cycle), `solver_functions_speedup` (vs Baseline with the same overlap) |
| `03_nccl` | RCCL halo exchange on top of graphs | same 3 files; speedup is vs Graphs ON and vs Graphs OFF |
| `04_optimized_moments` | the moment kernel vs all earlier versions | `weak_scaling`, `strong_scaling`, `moment_phases` (B bucket = moment wait, exchange+sort+moments), `cycle_breakdown` |
| `05_all_versions` | everything at once, large | `all_<setup>`: cycle + the 3 functions, one figure per setup |
| `06_cycle_time` | whole-cycle comparison | `cycle_time_all` (lines), `speedup_vs_baseline` (lines), `cycle_time_bars` (bars with speedup labels) |
| `summary.md` | tables | cycle time + speedup vs Baseline ON, the 3 functions vs same-overlap Baseline, efficiency |

Reading notes:
- The "B update" bucket of the stdout cycle line is mostly the host waiting for the moment kernels
  (B GPU work is ~9 ms). That is why the moment kernel, not the solver, moves the cycle.
- Optimized Moments also contains the earlier solver changes of branch `solver-opt`, so its CalculateB and
  Hat functions are lower for reasons other than graphs. Compare the 3 functions for graphs/NCCL in steps 2 and 3 only.
