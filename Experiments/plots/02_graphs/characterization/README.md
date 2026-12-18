# Graphs vs Baseline: characterization (2026-12-18)

- `SETUP.md`: system, software, build flags, inputs and measurement method, ready for the report.
- `metrics.md`: every metric as tables. Part A comes from the scaling runs, Part B from the traces.
- Figures:
  - `call_time_distribution.png`: median and p01–p99 per call, every setup.
  - `rank_imbalance.png`: slowest rank vs mean over ranks.
  - `saving_per_call_1x_vs_2x.png`: is the saving fixed or size-dependent?
  - `expected_vs_measured_cycle.png`: the 3 functions' saving against the measured cycle difference.
  - `inside_a_call.png`: GPU busy/idle and the host-time split per call.
  - `gpu_idle_gaps.png`: idle gaps between GPU operations.

Regenerate: `/opt/cray/pe/python/3.11.7/bin/python3 analysis/graph_vs_baseline.py`. Add `--refresh` to
re-read the scaling runs (about 18 min); otherwise they come from `.scaling_cache.json`.

## What the numbers say
1. **MaxwellImage is the only function graphs speed up, and only with overlap ON.**
   - The saving is 0.23 ms per call at 1x, the same at every node count from 1 to 64 (weak) and 8 to 64 (strong).
     At weak 2x it is 0.29 ms. With overlap OFF it is about −0.01 ms (no gain).
   - With overlap OFF both builds run the same 109 kernels per call. With overlap ON the Graphs build runs
     82 kernels instead of 113, because the face and corner pack/unpack kernels are halved (26 → 13 and 4 → 2).
     The launch API calls drop from 104 to 35.
   - So the gain comes from removing launches and halo kernels, not from making kernels faster: GPU busy time is
     about the same (0.83 → 0.78 ms), but GPU idle time inside the call halves (0.73 → 0.33 ms).
     Busy fraction: 53% → 71% at weak 1x N4, and 28% → 55% at strong 1x N64.
   - The saving is mostly fixed: it grows only 1.24× when the field cells double. A pure launch-overhead saving
     would stay flat; the small growth comes from the halved halo kernels, whose cost grows with face size.
2. **CalculateB can't benefit.** The GPU is busy only 4–12% of the call. The rest is the host waiting in MPI
   (the node-BC exchange): 13–14 ms of a 14 ms call at weak 1x. Rank imbalance on it is 15–55%. Its
   Baseline−Graphs differences change sign from point to point: that is noise from the waiting, not graphs.
3. **Hat functions barely change.** Most of their 446 kernels are still launched directly (404 launch calls with
   graphs vs 443). The Graphs build also has a very expensive first call: 120–1200 ms of capture and instantiation,
   against 30–110 ms in the Baseline, so break-even takes hundreds to thousands of calls (1 call per cycle).
4. **Setup cost.** 14 graph instantiations without overlap and 17 with it, 24–30 ms in total, all in cycles 0–1.
   No re-instantiation later. For MaxwellImage (overlap ON) the extra 5–6 ms of the first call is paid back after 10–14 calls, about 2 cycles.
5. **Cycle effect.** The 3 functions together save at most about 1.5 ms per cycle (6 MaxwellImage calls × 0.23 ms),
   which is 0.3% of a 565 ms cycle and below the repeat noise (±1–4 ms). That is why the cycle plots don't move.
6. **Correctness.** 88 paired runs. Initial residuals and GMRES iteration counts are identical. The final GMRES
   error differs by at most 7.8e-6 relative (repeats of the same build are bit-identical). The difference is
   floating-point reordering, not a change in the physics.
