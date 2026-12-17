# iPIC3D GPU experiments: scaling, solver timers, profiles

Everything needed to build the code versions, run weak and strong scaling,
profile runs for Perfetto, and plot the results. The folder is self-contained:
copy it to another machine, add a machine file, and run the same commands.

```
Experiments/
  common.sh            what is compared: versions (commits), build configurations
  machines/            one file per system (Slurm account, ranks per node, CPU binding, modules)
  sources/             before.tar.gz, after.tar.gz: source snapshots of the two versions
  build.sh             builds every version x build configuration into builds/
  inputs/              GEM inputs; make_inputs.py regenerates them for any ranks/node
  scaling.sh           submits the scaling runs        -> results/<tag>/
  profile.sh           submits profiled runs (rocprofv3 -> Perfetto .pftrace) -> profiles/<tag>/
  analysis/plot_all.py plots + tables from results/<tag>/
  tools/               job body, GPU/profiler wrapper, list_profiles.py, make_sources.sh
```

## What is compared

| | values |
|---|---|
| **versions** | `before` = commit `4f027bf` (8587373 + the Dardel source patch: the code of the earlier campaigns); `after` = branch `solver-opt` (the combined optimisations) |
| **builds** | `graph_nccl` (HIP graphs + RCCL halo exchange), `graph_no_nccl` (graphs + MPI), `no_graph_no_nccl` (no graphs, MPI). RCCL needs graphs (CMake enforces it), so there is no no-graph RCCL build |
| **setups** | `weak_1x`: 64³ cells and 4 species x 448 particles per cell per GPU. `weak_2x`: 2x field cells (nyc x2), same particles. `strong_1x`: 256³ global mesh. `strong_2x`: 256x512x256 |
| **node counts** | weak 1, 2, 4, 8, 16, 32, 64; strong 8, 16, 32, 64. With 64 GB per GPU, the 256³ strong problem needs at least 64 GPUs |

All runs: 100 cycles, no field/particle/restart output (same inputs as the earlier
`share/scaling` campaigns; `make_inputs.py` reproduces them exactly).

## 1. Build

```bash
cd Experiments
EXP_PARALLEL=3 ./build.sh            # 6 binaries -> builds/<version>_<build>/iPIC3D
./build.sh after graph_no_nccl       # just one
```

Logs: `builds/<version>_<build>.log`.

## 2. Scaling runs

```bash
./scaling.sh --dry-run               # show the sbatch commands
./scaling.sh                         # everything: 22 jobs (one per setup and node count)
./scaling.sh --setups weak_1x,weak_2x --nodes 1-8
./scaling.sh --versions after --builds graph_no_nccl --repeats 3 --tag after-only
```

Each job runs all selected binaries, one after another, on the same nodes, so
the variants are compared on identical hardware. With `--repeats` the order
rotates. Each run is capped at 2x `--minutes-per-run` (default 8), so a hang
cannot use up the whole job.

Output, in the same layout as the earlier campaigns:

```
results/<tag>/<version>/weak_scaling_graph_no_nccl_2xCompute/
    stdout_N8_<jobid>_r1  stderr_N8_<jobid>_r1
    N8/<jobid>_r1/   run_info.txt  maxwell_image_timing_rank*.csv  calculate_b_timing_rank*.csv  hat_functions_timing_rank*.csv
results/<tag>/jobs/  one log per Slurm job, submitted.txt
```

## 3. Plots and tables

```bash
python3 analysis/plot_all.py results/main
# also show the earlier campaigns as a third "version":
python3 analysis/plot_all.py results/main --add earlier=/path/to/iPIC3D-GPU/share/scaling/weak
```

Written to `results/main/plots/`:

| file | shows |
|---|---|
| `weak_scaling.png` | time per cycle and weak efficiency vs nodes, 1x and 2x side by side |
| `strong_scaling.png` | time per cycle, speedup (with ideal line), parallel efficiency |
| `speedup_vs_before.png` | cycle time `before` / `after` per build and node count, all setups |
| `total_time.png` | whole-run wall time: cycle loop + initialisation |
| `solver_functions_<setup>.png` | MaxwellImage (per cycle and per call), CalculateB, hat functions, field solve |
| `phases_<setup>.png` | where a cycle goes (particle exchange/sort/moments, mover, B, field solve) |
| `summary.md`, `runs.csv` | cycle-time tables with % vs `before`; every parsed number, one row per run |

Colour = build configuration; line style and marker = version (solid with
filled markers = `after`, dashed with hollow markers = `before`). Shaded bands
show the min-max range when there are repeats. The first 5 cycles of each run are
skipped (`--warmup`). Parsing is cached in `results/<tag>/.runs_cache.json`.
Needs Python 3 with matplotlib (pandas is not needed).

## 4. Profiles (Perfetto)

```bash
./profile.sh                                   # weak_1x, 1 node, all 6 binaries, rank 0, 20 cycles
./profile.sh --setups weak_1x,strong_1x --nodes 8 --ranks 0,7
./profile.sh --versions after --builds graph_nccl --nodes 2 --level full
python3 tools/list_profiles.py                 # -> profiles/INDEX.md, profiles/index.csv
```

`--level kernels` (default) traces kernels, memory copies and the ROCTx ranges
in the code (`gpuMaxwellImage`, `CalculateB`, and others). `--level full` adds every HIP
runtime call (plus RCCL calls in the `*_nccl` builds). Traces are much larger at this level.

Traces: `profiles/<tag>/<setup>/N<n>/<version>_<build>/trace/rank<r>_results.pftrace`,
next to `rank<r>_kernel_stats.csv` (time per kernel) and the run's stdout.

**Viewing:** copy the `.pftrace` to your laptop and open it at
<https://ui.perfetto.dev> (Open trace file). The UI runs in your browser and does not
upload the trace. For traces over about 1 GB, run the trace processor locally
and the UI connects to it:

```bash
curl -LO https://get.perfetto.dev/trace_processor && chmod +x trace_processor
./trace_processor --httpd rank0_results.pftrace     # then open ui.perfetto.dev, choose "use native accelerator"
```

## 5. On another machine

### From git (branch `solver-opt-experiments`)

```bash
git clone -b solver-opt-experiments https://github.com/a1bderrahmane/iPIC3D-GPU.git
cd iPIC3D-GPU
git fetch origin solver-opt solver-opt-base    # the two code versions compared
cd Experiments
tools/make_sources.sh ..                       # sources/before.tar.gz, sources/after.tar.gz
```

The code versions are the commits in `common.sh` (`before` = branch
`solver-opt-base`, `after` = branch `solver-opt`), not the checked-out tree.
Then follow steps 2-5 below.

### NVIDIA machine

In `machines/<name>.sh`:

```bash
EXP_CMAKE_ARGS="-DHIP_ON=OFF -DCMAKE_CUDA_ARCHITECTURES=80"   # 80 = A100, 90 = H100
EXP_GPU_VISIBLE_VAR=CUDA_VISIBLE_DEVICES
EXP_PROFILER=nsys
```

and load CUDA, an MPI (CUDA-aware) and NCCL in `machines/<name>.env.sh`. The
`graph_nccl` build then uses NCCL instead of RCCL. The `after` commit
`05d0071` includes a fix that makes the moment kernel correct with 32-lane
NVIDIA warps; it changes nothing on AMD (64-lane wavefronts).

### By copying the folder

1. Copy the folder (no git access needed: the code comes from `sources/*.tar.gz`).
   Leave out `builds/`, `results/` and `profiles/`.
2. `cp machines/template.sh machines/<name>.sh` and `cp machines/template.env.sh machines/<name>.env.sh`,
   then fill in the account, partition, ranks/GPUs per node, CPU binding, GPU
   architecture and modules.
3. `export EXP_MACHINE=<name>` (LUMI is detected automatically).
4. If the node has a different number of GPUs, regenerate the inputs for it:
   `python3 inputs/make_inputs.py --ranks-per-node 4`.
5. `./build.sh`, `./scaling.sh --dry-run`, `./scaling.sh`.

Results can live on a scratch file system: replace `results/` and `profiles/` with
symlinks (on LUMI they point to `/scratch/project_465002552/bouziane/Experiments`,
because the home quota is 22 GB).

To compare other code versions, edit `EXP_VERSIONS` and `EXP_COMMIT` in
`common.sh`, then run `tools/make_sources.sh /path/to/git/clone`.
