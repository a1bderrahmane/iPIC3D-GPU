# Handoff: iPIC3D-GPU before/after campaign on LUMI-G (state on 2026-12-17, updated 2026-12-18)

> 2026-12-18: story plots in `plots/` (`analysis/plot_story.py`), graph characterization in
> `plots/02_graphs/characterization/` (`analysis/graph_vs_baseline.py`, version `beforemk`, profiles
> `profiles/graph_analysis*`), one-command analysis `tools/analyze_all.sh`. To repeat everything on Dardel: `HANDOFF_DARDEL.md`.
> Pushed: `solver-opt` (22c9ca8) and `solver-opt-experiments` (this folder).

## What this is
A scaling and profiling campaign that compares two versions of iPIC3D-GPU on LUMI-G (MI250X, gfx90a,
8 GCDs per node). The campaign covers weak 1x/2x and strong 1x/2x, 1–64 nodes, 3 builds and halo overlap ON/OFF.
- **before** = `4f027bf` (8587373 + Dardel patch), the baseline of the earlier campaigns.
- **opt_moment** = `22c9ca8`, branch `solver-opt`, worktree `/pfs/lustrep4/users/bouziane/iPIC3D-GPU-graphopt`.
  It is 83f371e (the combined solver and particle-kernel optimisations) + 05d0071 (NVIDIA 32-lane fix)
  + `__launch_bounds__(256)` on `cellAwareMomentKernel`.
  - **On disk the version is still called `after`** (`common.sh` `EXP_COMMIT[after]`, `sources/after`,
    `builds/after_*`, `results/*/after`, `profiles/.../after_*`). The plots show it as `opt_moment`
    through `VERSION_RENAME` in `analysis/plot_all.py` (and the hard-coded names in the other 3 plot scripts).
  - **22c9ca8 is committed locally and NOT pushed** (`solver-opt` is 1 ahead of origin). There is an untracked
    `bench/` folder in that worktree that is not ours; leave it alone.

## Headline results (2 repeats per point, all 264 + profile jobs completed)
- Cycle time, before → opt_moment:
  - weak 1x: 565 → 280 ms (−50%);
  - weak 2x: 582 → 312 ms (−46%);
  - strong 1x at 64 nodes: 82.0 → 44.6 ms.
  - Weak efficiency at 64 nodes is ~98% in both versions. Strong efficiency 8→64 nodes is 87% → 79%
    (Amdahl: the fixed costs now weigh more).
  - The three builds (graph_no_nccl, graph_nccl, no_graph_no_nccl) are within 1–2%. Overlap ON/OFF differs by about 1%.
- The gain is almost all in the moment deposition:
  - the host "B" bucket (in `Execution time cycle:`) is mostly the host waiting for the moment kernels,
    because the solver stream shares a HW queue with the species streams;
  - "B" went 322 → 83 ms; GPU moment time went 302 → 75 ms per cycle.
  - Sort `sorted_indices` went 55 → 13 ms. The sort's scatter kernel (~63 ms) and the mover (~97 ms GPU) are unchanged
    and are now the largest GPU items.
- `cellAwareMomentKernel` went 297 → 72 ms per call (4.1×); the 4 species kernels run fully concurrently.
  - Launch config unchanged: one wave per cell, 66³ waves including ghosts, 256-thread blocks.
  - Atomics per cell: 560 serial lane-0 CAS loops → 2 forty-lane `global_atomic_add_f64` instructions.
  - LDS shuffles per cell 6720 → 960; VALU per cell 8466 → 2400.
  - Particles are now read twice (2 passes of 5 moments), giving ~720 GB/s effective, about 45% of HBM peak.
    That figure is estimated from byte counts, not measured with TCC counters.
  - VGPRs 80 → 189, occupancy 6 → 2 waves per SIMD.
  - The counters match the model exactly (LDS 875.35 per wave, VMEM_WR 1.82 per wave).
- Spill episode:
  - 83f371e without the launch bound: VGPRs capped at 128, 62 spilled (252 B scratch per lane), 158 ms per call.
  - The fix alone gives −24% cycle at 1x and −31% at 2x. Results are bitwise identical to 83f371e.

## Layout (all under `/pfs/lustrep4/users/bouziane/Experiments`)
- **Run scripts:** `scaling.sh`, `profile.sh`, `build.sh`, `common.sh`, `tools/`, `machines/lumi.sh`. See `README.md`.
  - `profile.sh` has an extra level, `--level pmc`. It runs `rocprofv3 --pmc` on `cellAwareMoment` by default;
    override with `EXP_PMC_KERNEL` and `EXP_PMC_COUNTERS`.
- **Scaling results:** `results/main/{before,after}` (overlap ON) and `results/main_no_overlap/{before,after}`.
  - `results/compare_all/` and `results/after_only/` hold symlinked version folders (`*_overlap`, `*_no_overlap`)
    plus their plots.
- **Plots: `plots/` (story plots, from `analysis/plot_story.py` + `plots/data/runs.csv`; see `plots/README.md`).**
  On 2026-12-17 all older plot folders were deleted at the user's request (listed below for history only, they no longer exist):
  - `results/main/plots`, `results/main_no_overlap/plots`, `results/main_no_overlap/plots_overlap_vs_no_overlap`;
  - `results/compare_all/{plots,comparison}`, `results/after_only/{detail,*.png}`.
  - Each folder has a `summary.md` and a `runs.csv`.
- **Profiles:** `profiles/<campaign>/<setup>/N<n>/<version>_<build>/trace/rank0_*`. Campaigns:
  - `main`, `main_no_overlap`: kernel traces and `.pftrace` for weak_1x N1, weak_2x N1 and strong_1x N8;
    weak_1x N4 also has HIP API traces for ranks 0 and 1;
  - `pmc_moments`: counters for before and after;
  - `lb_test`: the spill A/B test, `after_` = spill and `afterlb_` = fixed.
  - `profiles/INDEX.md` lists them all (`tools/list_profiles.py`).
- **Synthesis page:** `analysis/synthesis/index.html` + `img/`. All numbers are hard-coded and are current for
  opt_moment; update them by hand whenever the data changes.
- **Analysis scripts in `analysis/`:**
  - `plot_all.py` (`--versions`, `--builds`, `--base`, `--out`, `--add`), `compare_all.py`, `after_all.py`,
    `plot_overlap_vs_no_overlap.py`;
  - `gpu_breakdown.py` (wall-clock GPU ms per cycle per category from `kernel_trace.csv`);
  - `compare_pmc.py` (counters per dispatch, per wave and per particle).
  - `share/scaling/weak/analyze_trace.py` in the iPIC3D-GPU repo is an older pftrace analyzer; its per-cycle split is unreliable.
- **Archive of the spill version:** `results/_superseded_83f371e/main{,_no_overlap}/after` (raw runs, 1.2 GB),
  `profiles/_superseded_83f371e/` (451 MB), `sources/after_83f371e.tar.gz`. Its plots were deleted on request.
  Nothing current reads from it. Deleting it (and `profiles/lb_test`) was offered to the user; no decision yet.

## How to regenerate everything
Use `/opt/cray/pe/python/3.11.7/bin/python3`. The system `python3` is 3.6, has no matplotlib and fails on `plot_all.py`.
```bash
cd /pfs/lustrep4/users/bouziane/Experiments; PY=/opt/cray/pe/python/3.11.7/bin/python3
V4=before_overlap,before_no_overlap,after_overlap,after_no_overlap
$PY analysis/plot_all.py results/main
$PY analysis/plot_all.py results/main_no_overlap
$PY analysis/plot_all.py results/compare_all --versions $V4 --builds graph_no_nccl,no_graph_no_nccl --base before_overlap --out results/main_no_overlap/plots_overlap_vs_no_overlap
$PY analysis/plot_overlap_vs_no_overlap.py results/main_no_overlap/plots_overlap_vs_no_overlap/runs.csv --out results/main_no_overlap/plots_overlap_vs_no_overlap
$PY analysis/plot_all.py results/compare_all --versions $V4 --base before_overlap --out results/compare_all/plots
$PY analysis/compare_all.py results/compare_all/plots/runs.csv --out results/compare_all/comparison
$PY analysis/plot_all.py results/after_only --versions after_overlap,after_no_overlap --base after_overlap --out results/after_only/detail
$PY analysis/after_all.py results/after_only/detail/runs.csv --out results/after_only
$PY tools/list_profiles.py
# NOTE: the plot folders above were deleted on 2026-12-17; the current plots come from:
$PY analysis/plot_story.py
# (old step) then copy results/main/plots/{phases_weak_1x,phases_weak_2x,solver_functions_weak_1x,speedup_vs_before,strong_scaling,total_time,weak_scaling}.png to analysis/synthesis/img/
```
- `--versions` and `--base` accept folder names (`after_*`); the plots show `opt_moment_*`.
- The plot run takes about 10 minutes because it parses all the stdout files. Its parse cache is `results/*/.runs_cache.json`.

Inspecting the ISA of the moment kernel:
```bash
export PATH=/opt/rocm/llvm/bin:$PATH
roc-obj -t gfx90a -o out builds/after_graph_no_nccl/libiPIC3Dlib.so
llvm-readelf --notes out/*gfx90a | grep -A40 cellAwareMomentKernel      # vgpr/spill/scratch/max_flat
llvm-objdump -d out/*gfx90a | awk '/^[0-9a-f]+ <.*cellAwareMomentKernel.*>:$/{p=1;next} p&&/^[0-9a-f]+ <.*>:$/{exit} p'
```

## Known issues and caveats
- `after_graph_nccl_no_overlap` doesn't compile (`gpuDivC2N_interior` undeclared in `EMfields3DGraph.cpp`).
  The before version has the same error, it is older than this campaign, and that build is not used.
- `kernel_stats.csv` sums concurrent species kernels. Use wall-clock unions (`gpu_breakdown.py`) instead.
  Some `__amd_rocclr_fillBufferAligned` slices in the `.pftrace` have bogus multi-second durations;
  `kernel_trace.csv` is correct.
- The overlap-OFF speed-up at weak 2x, 32/64 nodes (~1.93× vs ~1.86× elsewhere) is probably slow "before" OFF runs. Not investigated.
- `GpuStageTimer` is sync-based (uncommitted change in the iPIC3D-GPU repo, branch `cuda-graph-solver-fallback`);
  in the old `share/scaling/weak` campaign it was event-based.
- The user prefers to be shown *how* to analyse (methods, metrics, where to look) rather than handed a finished analysis.
  Confirm before deleting data. Commit only when asked, and never push without asking.

## Open next steps (none in progress)
1. Decide whether to delete `_superseded_83f371e` and `profiles/lb_test` (about 1.65 GB).
2. Push `22c9ca8` to `origin/solver-opt` if the user wants that.
3. Optional counter run with more counters (L2/HBM `TCC_*`, `SQ_WAVE_CYCLES`, `SQ_WAIT_INST_ANY`) to confirm that the
   moment kernel is now close to bandwidth-bound. Example:
   `EXP_PMC_COUNTERS="..." ./profile.sh --versions before,after --setups weak_1x --nodes 1 --builds graph_no_nccl --level pmc --cycles 10 --tag pmc_moments_ext`
   (check the names with `rocprofv3 -L`).
4. Kernel ideas:
   - a single-pass moment kernel (80 accumulators; avoids the second particle read);
   - 2 cells per wave for the 224 particles/cell (2x) case;
   - the mover (~97 ms) and `cell_sort_scatter_partial` (~63 ms) are the largest remaining GPU costs.
