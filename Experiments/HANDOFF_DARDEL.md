# Handoff: reproduce the LUMI campaign on Dardel

The goal is to repeat the scaling and graph-profiling experiments of `HANDOFF.md` (LUMI-G, 2026-12-15 to 18)
on Dardel's GPU nodes, with the same code, inputs, rank layout and analysis, so the two machines can be
compared point by point. Dardel's GPU nodes are the same HPE EX235a as LUMI-G (4× MI250X = 8 GCDs,
64-core Trento), so the inputs and the 8 ranks/node layout carry over unchanged.

What changes on Dardel:
- **Node counts:** at most 32. The GPU partition has about 60 nodes, so `EXP_MAX_NODES=32` skips N64.
  Weak runs use 1–32 nodes, strong runs 8–32.
- **No RCCL build.** Only `graph_no_nccl` and `no_graph_no_nccl` are built (`EXP_MACHINE_BUILDS`). Step 3 of the
  story (NCCL) stays LUMI-only, and `plot_story.py` skips it when there is no NCCL data.
- **Software versions** (ROCm, cray-mpich) will differ: record them (section 7).

## 0. Code versions (all on GitHub, `a1bderrahmane/iPIC3D-GPU`)
| name in Experiments | commit | branch | what it is |
|---|---|---|---|
| `before` | `4f027bf` | `solver-opt-base` | 8587373 + Dardel patch: Baseline (no graph) and Graphs builds |
| `after` (shown as "Optimized Moments") | `22c9ca8` | `solver-opt` | combined solver + particle-kernel optimizations, `__launch_bounds__(256)` moment kernel |
| `beforemk` | `4f027bf` + `sources/beforemk.patch` | (patch in Experiments) | `before` + one ROCTx range per solver timer, for trace analysis only |

The Experiments framework itself is on branch `solver-opt-experiments`, in the `Experiments/` folder.

## 1. Get everything onto Dardel
Work on Klemming scratch: compute nodes must see it, and the home quota is small.
```bash
cd /cfs/klemming/scratch/<u>/<user>
git clone https://github.com/a1bderrahmane/iPIC3D-GPU.git
cd iPIC3D-GPU && git fetch origin solver-opt solver-opt-base solver-opt-experiments
git checkout solver-opt-experiments
cd Experiments
tools/make_sources.sh ..        # -> sources/{before,after,beforemk}.tar.gz from the commits above (+ patch)
cat sources/*.commit            # must print 4f027bf..., 22c9ca8..., 4f027bf...
```
Offline alternative: copy `sources/*.tar.gz` and `sources/*.commit` from LUMI
(`/pfs/lustrep4/users/bouziane/Experiments/sources/`). `tools/make_sources.sh` rebuilds exactly the same trees;
this was checked on LUMI.

## 2. Configure the machine (once)
`common.sh` picks `machines/dardel.sh` automatically when `/cfs/klemming` exists (otherwise `export EXP_MACHINE=dardel`).
```bash
export EXP_ACCOUNT=naissYYYY-X-NN            # your Dardel allocation (required to submit)
module avail PDC rocm cray-mpich             # choose versions, then pin them:
export EXP_DARDEL_PDC=<ver> EXP_DARDEL_ROCM=<ver>   # ROCm closest to LUMI's 6.4.4; rocprofv3 needs >= 6.2
```
Put these in your `~/.bashrc` or a small file you source: every job re-reads them through `--export=ALL`.

Check the CPU binding once. The masks are LUMI's: rank i gets 6 cores on the CCD nearest GCD i.
```bash
source machines/dardel.sh
srun -A $EXP_ACCOUNT -p gpu -N1 -n8 -c6 --gpus-per-node=8 -t 5 --cpu-bind=verbose,$EXP_CPU_BIND true
```
If Dardel rejects a mask (reserved cores), set `EXP_CPU_BIND` accordingly in `machines/dardel.sh`, and note it in the report.

## 3. Build (8 binaries, on the login node)
```bash
EXP_PARALLEL=2 ./build.sh before,after                   # graph_no_nccl + no_graph_no_nccl, overlap ON
EXP_OVERLAP=OFF EXP_PARALLEL=2 ./build.sh before,after   # same, overlap OFF  (-> builds/*_no_overlap)
EXP_PARALLEL=2 ./build.sh beforemk
EXP_OVERLAP=OFF EXP_PARALLEL=2 ./build.sh beforemk
grep -l "error:" builds/*.log ; ls builds/*/iPIC3D          # 8 executables, no error logs
```

## 4. Scaling runs (as on LUMI: 2 repeats = 2 submissions, each job runs all variants on the same nodes)
```bash
./scaling.sh --versions before,after --dry-run           # 18 jobs: weak 1x/2x N1..32, strong 1x/2x N8..32
for rep in 1 2; do
	./scaling.sh --versions before,after                                 # -> results/main/
	EXP_OVERLAP=OFF ./scaling.sh --versions before,after                 # -> results/main_no_overlap/
done
```
72 jobs. Estimated cost, from the LUMI job times: about 120 node-hours. Submit the second repeat after the
first has started, so the two land on different nodes.

## 5. Profiling for the graph characterization (6 jobs, about 5 node-hours on LUMI)
Same as LUMI, except the strong point is 32 nodes instead of 64:
```bash
for ov in ON OFF; do
	tag=graph_analysis; [[ $ov == OFF ]] && tag=graph_analysis_no_overlap
	EXP_OVERLAP=$ov ./profile.sh --versions beforemk --builds no_graph_no_nccl,graph_no_nccl \
		--setups weak_1x,weak_2x --nodes 4 --ranks 0,1 --level full --tag $tag
	EXP_OVERLAP=$ov ./profile.sh --versions beforemk --builds no_graph_no_nccl,graph_no_nccl \
		--setups strong_1x --nodes 32 --ranks 0,1 --level full --tag $tag
done
```
Each run writes rocprofv3 CSVs and a `.pftrace` per traced rank to `profiles/<tag>/<setup>/N<n>/beforemk_<build>/trace/`.

## 6. Check the runs
```bash
grep -h "^exit=" results/*/jobs/*.log profiles/*/jobs/*.log | sort | uniq -c   # all exit=0
find results profiles -name 'stderr_N*' -size +0c                             # GPU/MPI errors, if any
grep -h "Cycle loop" results/main/before/weak_scaling_graph_no_nccl/stdout_N1_*  # compare with the table below
```
LUMI reference, ms per cycle (mean of 2 repeats, first 5 cycles skipped). With the same hardware, Dardel
should be within a few %:

| version | weak 1x N1 | weak 1x N8 | weak 1x N32 | weak 2x N1 | weak 2x N32 | strong 1x N8 | strong 1x N32 | strong 2x N8 | strong 2x N32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline ON | 563 | 575 | 578 | 584 | 594 | 573 | 153 | 591 | 162 |
| Baseline OFF | 564 | 575 | 579 | 583 | 618 | 572 | 153 | 590 | 161 |
| Graphs ON | 565 | 573 | 578 | 582 | 590 | 572 | 152 | 587 | 160 |
| Graphs OFF | 565 | 575 | 579 | 583 | 619 | 572 | 153 | 590 | 161 |
| Opt. Moments ON | 280 | 282 | 283 | 312 | 316 | 282 | 79 | 314 | 88 |
| Opt. Moments OFF | 280 | 283 | 286 | 314 | 320 | 284 | 83 | 315 | 92 |

## 7. Analysis (one command)
```bash
EXP_PYTHON=$(which python3) tools/analyze_all.sh --out plots_dardel --machine Dardel
```
It makes the same figures and tables as `plots/` on LUMI, each stamped "Dardel":
- `01_baseline`, `02_graphs`, `04_optimized_moments`, `05_all_versions`, `06_cycle_time`, `summary.md`
- `02_graphs/characterization/` (`metrics.md` + 6 figures)

It parses every per-rank timer file, so it takes 20–30 minutes. Steps:
1. Link `results/main*/<version>` into `results/compare_all`.
2. `plot_all.py`, which writes `runs.csv`.
3. `plot_story.py`.
4. `graph_vs_baseline.py`.

To analyse on LUMI instead, copy `results/` and `profiles/` (rsync, without `builds/`) into a **separate**
copy of Experiments, e.g. `/scratch/project_465002552/bouziane/Experiments_dardel/`, never into the LUMI
`results/`, and run the same command there with `EXP_PYTHON=/opt/cray/pe/python/3.11.7/bin/python3`.

For the report, copy `plots/02_graphs/characterization/SETUP.md` to `SETUP_dardel.md` and fill in what differs:
- the output of `module list` (inside a job: add it to `machines/dardel.env.sh` or run it once with the same modules);
- `hipcc --version` and `rocprofv3 --version`;
- the node counts (max 32);
- the Slurm job IDs (`results/*/jobs/submitted.txt`);
- any change to `EXP_CPU_BIND`.

Every run also writes `run_info.txt` (commit, flags, node list, date).

## 8. Comparing LUMI and Dardel
- Compare only points both machines have (N ≤ 32) and the same version × build × overlap.
- First look: `plots/06_cycle_time/cycle_time_bars.png` next to `plots_dardel/06_cycle_time/cycle_time_bars.png`,
  then `summary.md` (cycle time and speedup tables) and `02_graphs/characterization/metrics.md`
  (busy fraction, launch counts, MPI wait).
- What should match if the nodes are the same: kernel times (`kernel_stats.csv`), kernels and launch calls per
  solver call, and the speedups. What may differ: anything with MPI in it. That covers CalculateB, which is mostly
  waiting in MPI, and the weak efficiency at 16–32 nodes. Also ROCm-version-dependent launch latency.

## 9. Known issues (same as LUMI)
- `graph_nccl` without overlap does not compile (`gpuDivC2N_interior` undeclared); not used here.
- The solver timers are sync-based (`hipStreamSynchronize` at both ends of each call) in all versions: both builds
  pay it, so the comparison is fair, but absolute function times include those 2 syncs.
- Scaling output is named by Slurm job ID (`stdout_N<n>_<jobid>_r1`), so the second submission adds files next
  to the first, and the analysis averages every run it finds. A failed job can be resubmitted alone
  (`./scaling.sh --versions before,after --setups weak_1x --nodes 16`).
- Profile output is **not** named by job ID: rerunning `profile.sh` with the same `--tag` overwrites that
  setup's traces. Use a new tag for a second try, and pass it to `graph_vs_baseline.py --profiles`.
