# Experimental setup: Baseline vs Graphs

Use the same settings for any later run you want to compare with these results.

## System: LUMI-G (CSC, Finland)
| | |
|---|---|
| Node | HPE Cray EX235a: 1× AMD EPYC 7A53 "Trento" (64 cores, 512 GB DDR4), 4× AMD Instinct MI250X = **8 GCDs** (each GCD: gfx90a, 110 CUs, 64 GB HBM2e) |
| Interconnect | HPE Slingshot-11, 4 × 200 Gb/s NICs per node |
| Partition | `standard-g`, full nodes (`--mem=0`) |

## Software
| | |
|---|---|
| Stack | `LUMI/25.09 partition/G`, `PrgEnv-cray/8.6.0`, `craype-accel-amd-gfx90a`, `rocm/6.4.4`, `cray-mpich/9.0.1` (GPU-aware: `MPICH_GPU_SUPPORT_ENABLED=1`), `cray-python/3.11.7` |
| Compiler | `hipcc` (ROCm 6.4.4, AMD clang 19), `--offload-arch=gfx90a` |
| Code | iPIC3D-GPU commit `4f027bf` (8587373 + Dardel patch), the "before" version |
| CMake (common) | `-DCMAKE_BUILD_TYPE=Release -DHIP_ON=ON -DAMDGPU_TARGETS=gfx90a -DHIP_ARCH=gfx90a -DGPU_SOLVER=ON -DUSE_ADIOS2=OFF -DUSE_HDF5=OFF -DUSE_NCCL=OFF` |
| Baseline | `-DCUDA_GRAPH=OFF` |
| Graphs | `-DCUDA_GRAPH=ON` (HIP graphs for MaxwellImage, CalculateB, hat functions; halo exchange still over MPI) |
| Overlap | `-DHALO_OVERLAP=ON` or `OFF` (halo exchange overlapped with interior stencil work) |

## Run configuration
| | |
|---|---|
| Ranks | 8 MPI ranks per node, 1 per GCD (`ROCR_VISIBLE_DEVICES` = local rank) |
| Threads | 6 OpenMP threads per rank (`--cpus-per-task=6`), bound to the CCD closest to the rank's GCD (`--cpu-bind=mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000`) |
| Problem | GEM reconnection, 3D. 4 species (qom −64, 1, −64, 1; ρ 1, 1, 0.1, 0.1), B0x = 0.0195, δ = 0.5, dt = 0.01, c = 1, θ = 1, smoothing 0.2, GMRES tol 1e-5, mover 10 iterations, sort every cycle. Periodic in x and z. Perfect-conductor fields and mirror particles at the y walls |
| Output | none (field, particle and restart output off), 100 cycles |

| Setup | Cells per GPU | Particles per cell (per species) | Particles per GPU | Global grid / nodes |
|---|---|---|---|---|
| weak 1x | 64 × 64 × 64 | 7 × 8 × 8 = 448 | 4.7 × 10⁸ | 128³ (1 node) … 512³ (64 nodes) |
| weak 2x | 64 × 128 × 64 (2× field cells) | 7 × 4 × 8 = 224 | 4.7 × 10⁸ (same) | y doubled |
| strong 1x | 64³ (8 nodes) → 32³ (64 nodes) | 448 | 4.7 × 10⁸ → 5.9 × 10⁷ | 256³, 8 / 16 / 32 / 64 nodes |
| strong 2x | 64×128×64 → 32×64×32 | 224 | same as strong 1x | 256 × 512 × 256 |

Weak scaling: 1, 2, 4, 8, 16, 32, 64 nodes (8 to 512 GPUs). Strong: 8, 16, 32, 64 nodes. The 256³ problem
needs at least 64 GPUs (64 GB each).

## Measurement method
- **Same hardware for both builds.** Each Slurm job runs every variant one after another on the same nodes.
  The order rotates between repeats.
- **Repeats.** 2 repeats per point, as 2 separate jobs on different node sets. Plots show the mean and
  the min–max of the 2.
- **Cycle time.** The mean of the per-cycle "Execution time cycle" values in stdout, skipping the first 5 cycles.
- **Function times.** `GpuStageTimer` brackets each call of MaxwellImage, CalculateB and the hat functions with
  `hipStreamSynchronize(solverStream)` plus a host clock at both ends, and writes one CSV per rank.
  Both builds pay these 2 extra syncs per call. Calls from the first 5 cycles are dropped.
- **Calls per cycle** (weak 1x): MaxwellImage 6 (GMRES), CalculateB 1, hat functions 1.
- **Correctness check.** The GMRES residual in stdout, every cycle, both builds in the same job.

## Profiling (Part B of metrics.md)
- `rocprofv3` (ROCm 6.4.4): `--kernel-trace --memory-copy-trace --marker-trace --hip-runtime-trace --stats`.
- 20 cycles, ranks 0 and 1 (same node), first 2 cycles skipped (graph capture happens in the first calls).
- Setups: weak 1x and 2x at 4 nodes (32 GPUs), strong 1x at 64 nodes (512 GPUs, 32³ cells per GPU), overlap ON and OFF.
- Profiled builds: `beforemk`, the same code plus one ROCTx range `T:<timer label>` pushed and popped inside
  `GpuStageTimer.begin()/end()` after their syncs (`sources/beforemk.patch`, 16 added lines). The range is the
  exact interval the timer measures, in both builds, and adds no synchronisation.
- Profiling overhead: profiled cycle times (weak 1x N4: 567 / 564 ms) are within 1% of the unprofiled ones.
- How a call is defined: GPU work belongs to a call if its correlation ID comes from a HIP API call made on the
  main thread inside the range. Graph kernels carry the `hipGraphLaunch` correlation ID. Particle kernels that
  were launched earlier and run at the same time on the shared HW queue are excluded.

Jobs: scaling overlap ON 24527486–24529765 (2026-12-15), overlap OFF 24566161–24566206 (2026-12-16);
profiles 24602774–24602780 (2026-12-18).
