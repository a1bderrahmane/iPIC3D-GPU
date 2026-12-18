# Graphs vs Baseline: characterization beyond execution time

Both builds are the `before` code (4f027bf) with the MPI halo exchange. Baseline = `no_graph_no_nccl`, Graphs = `graph_no_nccl`. Part A uses the scaling runs (100 cycles, first 5 skipped, 2 repeats, every rank). Part B uses rocprofv3 full traces of the `beforemk` builds (same code + one ROCTx range per timer interval), 20 cycles, ranks 0 and 1, first 2 cycles skipped.

## A1. Time per call (all ranks, all steady calls): median / p99 / CV


### weak_1x

| function | overlap | build | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MaxwellImage | ON | Baseline | 1.15 / 1.18 / 1% | 1.17 / 1.21 / 1% | 1.19 / 1.23 / 2% | 1.22 / 1.27 / 2% | 1.22 / 1.27 / 2% | 1.23 / 1.30 / 2% | 1.25 / 1.33 / 166% |
| MaxwellImage | ON | Graphs | 0.93 / 0.96 / 1% | 0.92 / 0.96 / 1% | 0.95 / 1.00 / 1% | 0.98 / 1.02 / 1% | 0.98 / 1.03 / 1% | 0.99 / 1.03 / 2% | 1.02 / 1.06 / 2% |
| MaxwellImage | OFF | Baseline | 1.14 / 1.17 / 1% | 1.14 / 1.17 / 1% | 1.17 / 1.21 / 2% | 1.20 / 1.24 / 2% | 1.20 / 1.24 / 2% | 1.21 / 1.26 / 5% | 1.23 / 1.29 / 33% |
| MaxwellImage | OFF | Graphs | 1.16 / 1.21 / 1% | 1.16 / 1.19 / 1% | 1.19 / 1.23 / 2% | 1.21 / 1.24 / 1% | 1.21 / 1.25 / 6% | 1.22 / 1.28 / 52% | 1.24 / 1.31 / 31% |
| CalculateB | ON | Baseline | 8.09 / 22.01 / 63% | 10.45 / 27.70 / 55% | 13.33 / 27.67 / 45% | 16.22 / 30.42 / 37% | 18.12 / 31.43 / 33% | 18.73 / 31.74 / 31% | 19.58 / 32.83 / 30% |
| CalculateB | ON | Graphs | 9.12 / 26.59 / 67% | 11.63 / 26.96 / 52% | 15.83 / 28.64 / 42% | 16.88 / 30.95 / 38% | 18.51 / 33.84 / 34% | 20.08 / 32.24 / 30% | 19.69 / 32.57 / 30% |
| CalculateB | OFF | Baseline | 7.77 / 24.24 / 66% | 10.50 / 23.76 / 51% | 13.65 / 27.72 / 44% | 17.62 / 33.10 / 38% | 19.57 / 35.68 / 34% | 20.29 / 35.60 / 32% | 20.19 / 32.41 / 29% |
| CalculateB | OFF | Graphs | 8.55 / 25.03 / 64% | 10.18 / 25.12 / 54% | 13.00 / 27.59 / 46% | 17.17 / 34.43 / 40% | 19.14 / 33.49 / 33% | 19.90 / 33.82 / 31% | 20.42 / 33.47 / 29% |
| Hat functions | ON | Baseline | 4.64 / 4.71 / 1% | 4.64 / 4.86 / 1% | 4.79 / 5.02 / 1% | 4.78 / 5.02 / 2% | 4.84 / 5.32 / 2% | 5.01 / 6.15 / 9% | 5.13 / 11.49 / 20% |
| Hat functions | ON | Graphs | 4.73 / 4.79 / 0% | 4.67 / 4.73 / 1% | 4.85 / 5.09 / 1% | 4.80 / 5.02 / 1% | 4.86 / 5.22 / 2% | 5.03 / 6.05 / 7% | 5.12 / 9.55 / 17% |
| Hat functions | OFF | Baseline | 4.44 / 4.49 / 0% | 4.38 / 4.45 / 1% | 4.53 / 4.66 / 1% | 4.51 / 4.63 / 1% | 4.54 / 4.81 / 2% | 4.67 / 5.70 / 8% | 4.80 / 8.69 / 15% |
| Hat functions | OFF | Graphs | 4.51 / 4.68 / 1% | 4.45 / 4.55 / 1% | 4.60 / 4.75 / 1% | 4.55 / 5.02 / 1% | 4.59 / 4.84 / 2% | 4.69 / 5.66 / 8% | 4.85 / 8.78 / 17% |

### weak_2x

| function | overlap | build | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MaxwellImage | ON | Baseline | 1.95 / 2.00 / 1% | 1.92 / 1.97 / 1% | 2.03 / 2.10 / 1% | 2.04 / 2.10 / 1% | 2.03 / 2.10 / 10% | 2.04 / 2.11 / 9% | 2.06 / 2.12 / 7% |
| MaxwellImage | ON | Graphs | 1.67 / 1.70 / 1% | 1.65 / 1.69 / 1% | 1.73 / 1.78 / 1% | 1.75 / 1.79 / 1% | 1.74 / 1.79 / 1% | 1.74 / 1.78 / 8% | 1.77 / 1.81 / 42% |
| MaxwellImage | OFF | Baseline | 1.92 / 1.95 / 1% | 1.92 / 1.95 / 1% | 1.98 / 2.03 / 1% | 2.01 / 2.06 / 1% | 2.01 / 2.27 / 11% | 2.02 / 2.07 / 1% | 2.04 / 2.10 / 30% |
| MaxwellImage | OFF | Graphs | 1.95 / 1.98 / 1% | 1.94 / 1.97 / 1% | 2.00 / 2.05 / 1% | 2.03 / 2.08 / 1% | 2.02 / 2.30 / 3% | 2.03 / 2.08 / 38% | 2.05 / 2.12 / 40% |
| CalculateB | ON | Baseline | 5.56 / 18.27 / 63% | 8.05 / 17.73 / 50% | 8.63 / 21.17 / 46% | 8.78 / 21.33 / 44% | 10.12 / 24.12 / 42% | 11.08 / 24.90 / 38% | 11.48 / 26.23 / 36% |
| CalculateB | ON | Graphs | 5.94 / 18.86 / 63% | 7.36 / 18.74 / 52% | 7.46 / 21.21 / 50% | 8.28 / 23.20 / 46% | 9.65 / 22.09 / 39% | 10.62 / 25.71 / 39% | 10.91 / 26.66 / 40% |
| CalculateB | OFF | Baseline | 6.01 / 15.22 / 61% | 7.22 / 17.78 / 53% | 8.83 / 21.62 / 45% | 10.13 / 23.03 / 41% | 11.13 / 23.00 / 36% | 29.17 / 39.26 / 44% | 26.26 / 39.88 / 58% |
| CalculateB | OFF | Graphs | 5.83 / 14.04 / 61% | 7.29 / 16.85 / 50% | 8.81 / 20.74 / 46% | 10.15 / 22.37 / 40% | 11.07 / 26.93 / 39% | 29.38 / 39.99 / 45% | 26.14 / 39.51 / 59% |
| Hat functions | ON | Baseline | 7.64 / 7.81 / 1% | 7.50 / 7.64 / 1% | 7.83 / 8.35 / 2% | 7.85 / 8.31 / 2% | 7.88 / 8.20 / 1% | 7.99 / 9.31 / 5% | 8.20 / 11.70 / 9% |
| Hat functions | ON | Graphs | 7.58 / 7.65 / 0% | 7.52 / 7.58 / 0% | 7.74 / 8.05 / 1% | 7.79 / 8.10 / 1% | 7.81 / 8.11 / 1% | 7.92 / 9.25 / 5% | 8.12 / 10.94 / 15% |
| Hat functions | OFF | Baseline | 7.38 / 7.53 / 1% | 7.31 / 7.49 / 1% | 7.55 / 7.91 / 1% | 7.59 / 7.91 / 1% | 7.67 / 8.14 / 2% | 7.74 / 8.34 / 2% | 7.93 / 8.96 / 4% |
| Hat functions | OFF | Graphs | 7.44 / 7.50 / 0% | 7.28 / 7.36 / 0% | 7.49 / 7.80 / 1% | 7.54 / 7.91 / 1% | 7.57 / 8.14 / 2% | 7.66 / 8.39 / 2% | 7.85 / 9.32 / 8% |

### strong_1x

| function | overlap | build | N8 | N16 | N32 | N64 |
|---|---|---|---:|---:|---:|---:|
| MaxwellImage | ON | Baseline | 1.21 / 1.25 / 2% | 0.93 / 0.97 / 2% | 0.75 / 0.84 / 3% | 0.67 / 0.75 / 4% |
| MaxwellImage | ON | Graphs | 0.98 / 1.02 / 1% | 0.70 / 0.73 / 11% | 0.52 / 0.58 / 4% | 0.44 / 0.52 / 5% |
| MaxwellImage | OFF | Baseline | 1.19 / 1.23 / 1% | 0.90 / 0.96 / 2% | 0.73 / 0.82 / 4% | 0.64 / 0.75 / 5% |
| MaxwellImage | OFF | Graphs | 1.21 / 1.25 / 1% | 0.91 / 0.95 / 13% | 0.74 / 0.82 / 3% | 0.65 / 0.73 / 5% |
| CalculateB | ON | Baseline | 15.50 / 30.24 / 39% | 9.57 / 17.68 / 35% | 3.94 / 7.81 / 35% | 3.14 / 6.38 / 31% |
| CalculateB | ON | Graphs | 15.85 / 28.86 / 37% | 9.15 / 18.34 / 36% | 4.15 / 12.70 / 42% | 2.92 / 6.25 / 32% |
| CalculateB | OFF | Baseline | 15.26 / 28.08 / 38% | 18.56 / 24.95 / 37% | 4.00 / 12.02 / 44% | 3.82 / 7.75 / 50% |
| CalculateB | OFF | Graphs | 15.38 / 29.78 / 39% | 18.38 / 24.95 / 37% | 3.96 / 7.45 / 43% | 3.75 / 7.65 / 49% |
| Hat functions | ON | Baseline | 4.76 / 5.12 / 1% | 3.66 / 3.96 / 2% | 3.27 / 3.62 / 3% | 3.04 / 3.46 / 4% |
| Hat functions | ON | Graphs | 4.80 / 4.98 / 1% | 3.71 / 4.05 / 2% | 3.44 / 3.80 / 3% | 3.29 / 4.05 / 5% |
| Hat functions | OFF | Baseline | 4.48 / 4.61 / 1% | 3.39 / 3.74 / 3% | 3.02 / 3.30 / 3% | 2.77 / 3.29 / 5% |
| Hat functions | OFF | Graphs | 4.54 / 4.66 / 1% | 3.45 / 3.71 / 2% | 2.98 / 3.57 / 4% | 2.87 / 3.41 / 4% |

### strong_2x

| function | overlap | build | N8 | N16 | N32 | N64 |
|---|---|---|---:|---:|---:|---:|
| MaxwellImage | ON | Baseline | 2.04 / 2.10 / 1% | 1.26 / 1.31 / 2% | 0.93 / 1.02 / 3% | 0.76 / 0.87 / 5% |
| MaxwellImage | ON | Graphs | 1.75 / 1.81 / 1% | 1.03 / 1.07 / 83% | 0.70 / 0.73 / 2% | 0.53 / 0.59 / 4% |
| MaxwellImage | OFF | Baseline | 2.01 / 2.05 / 1% | 1.25 / 1.30 / 12% | 0.90 / 0.96 / 2% | 0.73 / 0.80 / 3% |
| MaxwellImage | OFF | Graphs | 2.04 / 2.09 / 1% | 1.27 / 1.33 / 5% | 0.92 / 0.99 / 20% | 0.75 / 0.84 / 4% |
| CalculateB | ON | Baseline | 9.57 / 23.96 / 43% | 5.75 / 11.46 / 40% | 3.40 / 6.68 / 40% | 2.51 / 5.34 / 30% |
| CalculateB | ON | Graphs | 8.81 / 20.89 / 42% | 6.04 / 10.73 / 34% | 3.49 / 7.49 / 40% | 2.33 / 5.48 / 32% |
| CalculateB | OFF | Baseline | 10.58 / 22.74 / 40% | 5.88 / 10.86 / 40% | 3.25 / 6.77 / 41% | 2.63 / 6.02 / 57% |
| CalculateB | OFF | Graphs | 10.26 / 23.19 / 41% | 5.65 / 9.96 / 35% | 3.31 / 6.57 / 42% | 2.60 / 6.05 / 58% |
| Hat functions | ON | Baseline | 7.87 / 8.25 / 1% | 5.04 / 5.23 / 1% | 3.89 / 4.32 / 4% | 3.50 / 4.09 / 3% |
| Hat functions | ON | Graphs | 7.81 / 8.18 / 1% | 5.09 / 5.42 / 2% | 3.77 / 4.28 / 4% | 3.54 / 4.16 / 3% |
| Hat functions | OFF | Baseline | 7.59 / 7.87 / 1% | 4.84 / 5.09 / 2% | 3.44 / 3.83 / 3% | 2.89 / 4.97 / 15% |
| Hat functions | OFF | Graphs | 7.61 / 7.80 / 1% | 4.90 / 5.14 / 2% | 3.56 / 3.96 / 3% | 3.12 / 5.03 / 13% |

## A2. Rank imbalance: slowest rank mean / mean over ranks − 1 (%)

| setup | N | function | Baseline ON | Graphs ON | Baseline OFF | Graphs OFF |
|---|---:|---|---:|---:|---:|---:|
| weak_1x | 1 | MaxwellImage | 0.6 | 0.8 | 0.7 | 0.8 |
| weak_1x | 1 | CalculateB | 40.7 | 26.1 | 15.8 | 23.9 |
| weak_1x | 1 | Hat functions | 0.1 | 0.1 | 0.1 | 0.1 |
| weak_1x | 2 | MaxwellImage | 1.2 | 0.8 | 1.4 | 1.1 |
| weak_1x | 2 | CalculateB | 29.8 | 32.2 | 30.1 | 32.0 |
| weak_1x | 2 | Hat functions | 0.2 | 0.2 | 0.3 | 0.2 |
| weak_1x | 4 | MaxwellImage | 2.0 | 1.0 | 1.7 | 2.5 |
| weak_1x | 4 | CalculateB | 32.7 | 23.7 | 29.2 | 35.0 |
| weak_1x | 4 | Hat functions | 0.8 | 0.8 | 0.5 | 0.5 |
| weak_1x | 8 | MaxwellImage | 1.8 | 1.3 | 2.0 | 1.8 |
| weak_1x | 8 | CalculateB | 24.8 | 28.1 | 23.4 | 25.3 |
| weak_1x | 8 | Hat functions | 0.9 | 0.9 | 1.0 | 1.3 |
| weak_1x | 16 | MaxwellImage | 2.3 | 1.3 | 2.1 | 2.2 |
| weak_1x | 16 | CalculateB | 29.1 | 24.6 | 21.0 | 25.8 |
| weak_1x | 16 | Hat functions | 1.1 | 1.3 | 1.2 | 1.8 |
| weak_1x | 32 | MaxwellImage | 3.7 | 2.5 | 2.2 | 4.2 |
| weak_1x | 32 | CalculateB | 26.2 | 28.2 | 24.7 | 28.4 |
| weak_1x | 32 | Hat functions | 7.6 | 4.5 | 5.3 | 5.6 |
| weak_1x | 64 | MaxwellImage | 8.7 | 2.0 | 3.4 | 3.3 |
| weak_1x | 64 | CalculateB | 24.7 | 25.2 | 29.4 | 30.8 |
| weak_1x | 64 | Hat functions | 17.6 | 11.3 | 12.2 | 17.0 |
| weak_2x | 1 | MaxwellImage | 0.5 | 0.5 | 0.6 | 0.6 |
| weak_2x | 1 | CalculateB | 35.0 | 43.8 | 37.9 | 22.1 |
| weak_2x | 1 | Hat functions | 0.1 | 0.1 | 0.1 | 0.1 |
| weak_2x | 2 | MaxwellImage | 0.8 | 0.5 | 0.7 | 0.8 |
| weak_2x | 2 | CalculateB | 48.9 | 37.8 | 43.1 | 40.4 |
| weak_2x | 2 | Hat functions | 0.1 | 0.1 | 0.1 | 0.1 |
| weak_2x | 4 | MaxwellImage | 1.6 | 0.7 | 1.2 | 1.3 |
| weak_2x | 4 | CalculateB | 56.5 | 56.7 | 42.4 | 43.9 |
| weak_2x | 4 | Hat functions | 1.1 | 0.8 | 1.4 | 1.3 |
| weak_2x | 8 | MaxwellImage | 1.6 | 0.7 | 1.1 | 1.4 |
| weak_2x | 8 | CalculateB | 45.8 | 44.3 | 53.5 | 57.2 |
| weak_2x | 8 | Hat functions | 2.0 | 2.0 | 1.7 | 2.1 |
| weak_2x | 16 | MaxwellImage | 2.2 | 1.7 | 4.9 | 1.5 |
| weak_2x | 16 | CalculateB | 44.6 | 52.7 | 41.0 | 36.4 |
| weak_2x | 16 | Hat functions | 1.4 | 1.4 | 1.3 | 1.4 |
| weak_2x | 32 | MaxwellImage | 2.1 | 1.6 | 1.9 | 2.2 |
| weak_2x | 32 | CalculateB | 40.0 | 42.3 | 42.6 | 44.0 |
| weak_2x | 32 | Hat functions | 5.3 | 4.6 | 3.3 | 3.2 |
| weak_2x | 64 | MaxwellImage | 2.3 | 3.4 | 2.9 | 4.0 |
| weak_2x | 64 | CalculateB | 49.2 | 45.2 | 73.2 | 72.4 |
| weak_2x | 64 | Hat functions | 9.8 | 8.0 | 4.2 | 7.1 |
| strong_1x | 8 | MaxwellImage | 2.0 | 1.2 | 1.7 | 1.9 |
| strong_1x | 8 | CalculateB | 26.9 | 29.4 | 26.9 | 24.5 |
| strong_1x | 8 | Hat functions | 0.9 | 0.8 | 0.6 | 0.7 |
| strong_1x | 16 | MaxwellImage | 3.1 | 2.9 | 3.1 | 3.8 |
| strong_1x | 16 | CalculateB | 25.3 | 23.3 | 30.7 | 28.2 |
| strong_1x | 16 | Hat functions | 1.3 | 1.3 | 3.5 | 3.6 |
| strong_1x | 32 | MaxwellImage | 5.3 | 4.5 | 5.7 | 3.6 |
| strong_1x | 32 | CalculateB | 39.2 | 35.3 | 36.0 | 31.9 |
| strong_1x | 32 | Hat functions | 2.8 | 2.0 | 3.2 | 2.3 |
| strong_1x | 64 | MaxwellImage | 4.3 | 6.1 | 6.7 | 7.4 |
| strong_1x | 64 | CalculateB | 36.0 | 41.1 | 53.6 | 53.4 |
| strong_1x | 64 | Hat functions | 2.8 | 3.3 | 4.8 | 3.3 |
| strong_2x | 8 | MaxwellImage | 1.3 | 1.0 | 1.2 | 1.7 |
| strong_2x | 8 | CalculateB | 36.7 | 40.1 | 38.6 | 44.7 |
| strong_2x | 8 | Hat functions | 1.4 | 1.6 | 1.0 | 0.8 |
| strong_2x | 16 | MaxwellImage | 3.2 | 7.5 | 2.6 | 3.1 |
| strong_2x | 16 | CalculateB | 51.1 | 52.0 | 40.5 | 33.9 |
| strong_2x | 16 | Hat functions | 1.2 | 1.4 | 2.9 | 2.7 |
| strong_2x | 32 | MaxwellImage | 6.0 | 2.6 | 3.0 | 5.3 |
| strong_2x | 32 | CalculateB | 44.1 | 45.3 | 41.4 | 38.0 |
| strong_2x | 32 | Hat functions | 3.8 | 5.7 | 3.4 | 3.4 |
| strong_2x | 64 | MaxwellImage | 10.5 | 6.7 | 3.3 | 9.3 |
| strong_2x | 64 | CalculateB | 45.5 | 49.1 | 76.8 | 76.4 |
| strong_2x | 64 | Hat functions | 3.2 | 3.6 | 49.2 | 47.1 |

## A3. Saving per call, Baseline − Graphs median (ms): fixed or size-dependent?

| kind | N | function | overlap | 1x | 2x | 2x / 1x |
|---|---:|---|---|---:|---:|---:|
| weak | 1 | MaxwellImage | ON | 0.216 | 0.280 | 1.30 |
| weak | 1 | MaxwellImage | OFF | -0.019 | -0.028 | – |
| weak | 1 | CalculateB | ON | -1.037 | -0.383 | 0.37 |
| weak | 1 | CalculateB | OFF | -0.774 | 0.178 | -0.23 |
| weak | 1 | Hat functions | ON | -0.093 | 0.063 | -0.68 |
| weak | 1 | Hat functions | OFF | -0.072 | -0.062 | 0.86 |
| weak | 2 | MaxwellImage | ON | 0.243 | 0.268 | 1.10 |
| weak | 2 | MaxwellImage | OFF | -0.016 | -0.021 | – |
| weak | 2 | CalculateB | ON | -1.176 | 0.689 | -0.59 |
| weak | 2 | CalculateB | OFF | 0.322 | -0.066 | -0.20 |
| weak | 2 | Hat functions | ON | -0.031 | -0.023 | 0.76 |
| weak | 2 | Hat functions | OFF | -0.070 | 0.037 | -0.53 |
| weak | 4 | MaxwellImage | ON | 0.234 | 0.298 | 1.27 |
| weak | 4 | MaxwellImage | OFF | -0.019 | -0.017 | – |
| weak | 4 | CalculateB | ON | -2.499 | 1.177 | -0.47 |
| weak | 4 | CalculateB | OFF | 0.647 | 0.023 | 0.04 |
| weak | 4 | Hat functions | ON | -0.059 | 0.093 | -1.58 |
| weak | 4 | Hat functions | OFF | -0.069 | 0.055 | -0.81 |
| weak | 8 | MaxwellImage | ON | 0.238 | 0.295 | 1.24 |
| weak | 8 | MaxwellImage | OFF | -0.010 | -0.023 | – |
| weak | 8 | CalculateB | ON | -0.659 | 0.501 | -0.76 |
| weak | 8 | CalculateB | OFF | 0.445 | -0.016 | -0.04 |
| weak | 8 | Hat functions | ON | -0.016 | 0.057 | – |
| weak | 8 | Hat functions | OFF | -0.039 | 0.045 | -1.18 |
| weak | 16 | MaxwellImage | ON | 0.238 | 0.294 | 1.24 |
| weak | 16 | MaxwellImage | OFF | -0.013 | -0.009 | – |
| weak | 16 | CalculateB | ON | -0.388 | 0.465 | -1.20 |
| weak | 16 | CalculateB | OFF | 0.431 | 0.065 | 0.15 |
| weak | 16 | Hat functions | ON | -0.024 | 0.062 | -2.56 |
| weak | 16 | Hat functions | OFF | -0.055 | 0.099 | -1.80 |
| weak | 32 | MaxwellImage | ON | 0.242 | 0.300 | 1.24 |
| weak | 32 | MaxwellImage | OFF | -0.010 | -0.015 | – |
| weak | 32 | CalculateB | ON | -1.345 | 0.461 | -0.34 |
| weak | 32 | CalculateB | OFF | 0.388 | -0.206 | -0.53 |
| weak | 32 | Hat functions | ON | -0.016 | 0.075 | – |
| weak | 32 | Hat functions | OFF | -0.021 | 0.080 | -3.76 |
| weak | 64 | MaxwellImage | ON | 0.238 | 0.291 | 1.22 |
| weak | 64 | MaxwellImage | OFF | -0.010 | -0.013 | – |
| weak | 64 | CalculateB | ON | -0.104 | 0.566 | -5.43 |
| weak | 64 | CalculateB | OFF | -0.220 | 0.122 | -0.55 |
| weak | 64 | Hat functions | ON | 0.005 | 0.077 | – |
| weak | 64 | Hat functions | OFF | -0.049 | 0.073 | -1.50 |
| strong | 8 | MaxwellImage | ON | 0.232 | 0.295 | 1.27 |
| strong | 8 | MaxwellImage | OFF | -0.015 | -0.030 | – |
| strong | 8 | CalculateB | ON | -0.350 | 0.761 | -2.17 |
| strong | 8 | CalculateB | OFF | -0.119 | 0.319 | -2.67 |
| strong | 8 | Hat functions | ON | -0.042 | 0.063 | -1.51 |
| strong | 8 | Hat functions | OFF | -0.059 | -0.020 | 0.34 |
| strong | 16 | MaxwellImage | ON | 0.227 | 0.226 | 1.00 |
| strong | 16 | MaxwellImage | OFF | -0.014 | -0.020 | – |
| strong | 16 | CalculateB | ON | 0.423 | -0.295 | -0.70 |
| strong | 16 | CalculateB | OFF | 0.177 | 0.237 | 1.34 |
| strong | 16 | Hat functions | ON | -0.050 | -0.051 | 1.01 |
| strong | 16 | Hat functions | OFF | -0.058 | -0.062 | 1.08 |
| strong | 32 | MaxwellImage | ON | 0.231 | 0.234 | 1.01 |
| strong | 32 | MaxwellImage | OFF | -0.009 | -0.013 | – |
| strong | 32 | CalculateB | ON | -0.205 | -0.086 | 0.42 |
| strong | 32 | CalculateB | OFF | 0.040 | -0.063 | -1.54 |
| strong | 32 | Hat functions | ON | -0.171 | 0.124 | -0.73 |
| strong | 32 | Hat functions | OFF | 0.043 | -0.122 | -2.84 |
| strong | 64 | MaxwellImage | ON | 0.233 | 0.232 | 0.99 |
| strong | 64 | MaxwellImage | OFF | -0.007 | -0.016 | – |
| strong | 64 | CalculateB | ON | 0.221 | 0.177 | 0.80 |
| strong | 64 | CalculateB | OFF | 0.063 | 0.028 | 0.44 |
| strong | 64 | Hat functions | ON | -0.246 | -0.043 | 0.18 |
| strong | 64 | Hat functions | OFF | -0.098 | -0.234 | 2.39 |

## A4. Expected vs measured cycle saving (ms per cycle, Baseline − Graphs)

Expected = sum over the 3 functions of the ms/cycle difference. Noise = largest repeat-to-repeat cycle difference of either build.

| setup | N | overlap | MaxwellImage | CalculateB | Hat | expected | measured | noise | cycle (Baseline) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| weak_1x | 1 | OFF | -0.12 | -0.68 | -0.08 | -0.88 | -1.09 | ±0.85 | 563.9 |
| weak_1x | 1 | ON | 1.30 | -1.62 | -0.09 | -0.41 | -1.49 | ±4.15 | 563.2 |
| weak_1x | 2 | OFF | -0.10 | -0.04 | -0.07 | -0.22 | 0.06 | ±0.71 | 566.1 |
| weak_1x | 2 | ON | 1.46 | -0.95 | -0.03 | 0.47 | 0.21 | ±4.22 | 567.6 |
| weak_1x | 4 | OFF | -0.12 | 0.53 | -0.07 | 0.34 | 0.43 | ±1.08 | 569.9 |
| weak_1x | 4 | ON | 1.39 | -2.14 | -0.06 | -0.81 | -0.64 | ±0.94 | 569.9 |
| weak_1x | 8 | OFF | -0.06 | 0.36 | -0.05 | 0.25 | -0.03 | ±0.56 | 574.6 |
| weak_1x | 8 | ON | 1.42 | -0.50 | -0.02 | 0.91 | 1.61 | ±2.59 | 574.9 |
| weak_1x | 16 | OFF | -0.09 | 0.41 | -0.06 | 0.27 | -0.25 | ±0.07 | 577.0 |
| weak_1x | 16 | ON | 1.45 | -0.45 | -0.04 | 0.96 | 0.93 | ±0.69 | 576.3 |
| weak_1x | 32 | OFF | -0.16 | 0.53 | -0.02 | 0.35 | -0.13 | ±2.66 | 579.2 |
| weak_1x | 32 | ON | 1.49 | -1.16 | -0.01 | 0.33 | 0.68 | ±0.64 | 578.4 |
| weak_1x | 64 | OFF | -0.07 | -0.28 | -0.05 | -0.40 | -1.06 | ±0.85 | 580.6 |
| weak_1x | 64 | ON | 1.93 | 0.01 | 0.03 | 1.97 | 3.17 | ±1.42 | 582.5 |
| weak_2x | 1 | OFF | -0.22 | 0.26 | -0.05 | -0.01 | -0.10 | ±1.52 | 583.1 |
| weak_2x | 1 | ON | 2.17 | -0.46 | 0.08 | 1.80 | 1.93 | ±1.04 | 583.8 |
| weak_2x | 2 | OFF | -0.16 | -0.01 | 0.04 | -0.13 | -0.12 | ±0.32 | 584.6 |
| weak_2x | 2 | ON | 2.12 | 0.60 | -0.01 | 2.72 | 2.40 | ±4.15 | 585.0 |
| weak_2x | 4 | OFF | -0.13 | -0.04 | 0.04 | -0.13 | -0.27 | ±0.56 | 587.4 |
| weak_2x | 4 | ON | 2.36 | 1.02 | 0.09 | 3.47 | 3.71 | ±0.45 | 588.0 |
| weak_2x | 8 | OFF | -0.18 | 0.09 | 0.03 | -0.05 | -0.12 | ±1.44 | 589.9 |
| weak_2x | 8 | ON | 2.34 | 0.43 | 0.05 | 2.82 | 2.66 | ±1.46 | 589.1 |
| weak_2x | 16 | OFF | -0.07 | -0.06 | 0.06 | -0.07 | 0.47 | ±2.21 | 592.6 |
| weak_2x | 16 | ON | 2.43 | 0.61 | 0.05 | 3.09 | 3.74 | ±3.98 | 592.0 |
| weak_2x | 32 | OFF | -0.29 | -0.04 | 0.07 | -0.26 | -0.46 | ±49.95 | 618.4 |
| weak_2x | 32 | ON | 2.47 | 0.50 | 0.06 | 3.03 | 3.23 | ±1.09 | 593.6 |
| weak_2x | 64 | OFF | -0.20 | 0.46 | 0.03 | 0.30 | 0.51 | ±49.13 | 622.5 |
| weak_2x | 64 | ON | 2.53 | 0.45 | 0.06 | 3.03 | 2.55 | ±2.00 | 597.8 |
| strong_1x | 8 | OFF | -0.09 | -0.34 | -0.06 | -0.49 | -0.59 | ±1.02 | 571.6 |
| strong_1x | 8 | ON | 1.38 | -0.14 | -0.04 | 1.20 | 0.70 | ±5.23 | 572.8 |
| strong_1x | 16 | OFF | -0.09 | 0.07 | -0.04 | -0.06 | -0.12 | ±25.86 | 306.5 |
| strong_1x | 16 | ON | 1.35 | 0.46 | -0.05 | 1.76 | 1.72 | ±1.37 | 296.1 |
| strong_1x | 32 | OFF | -0.04 | 0.07 | 0.02 | 0.05 | 0.30 | ±0.40 | 152.9 |
| strong_1x | 32 | ON | 1.39 | -0.27 | -0.15 | 0.96 | 0.71 | ±0.97 | 153.2 |
| strong_1x | 64 | OFF | -0.04 | 0.05 | -0.09 | -0.09 | -0.03 | ±7.59 | 85.3 |
| strong_1x | 64 | ON | 1.38 | 0.21 | -0.24 | 1.35 | 1.22 | ±0.40 | 83.3 |
| strong_2x | 8 | OFF | -0.24 | 0.26 | -0.02 | -0.00 | -0.17 | ±0.89 | 590.2 |
| strong_2x | 8 | ON | 2.34 | 0.78 | 0.05 | 3.17 | 4.14 | ±2.35 | 591.0 |
| strong_2x | 16 | OFF | -0.15 | 0.31 | -0.07 | 0.09 | 0.08 | ±0.18 | 306.2 |
| strong_2x | 16 | ON | 1.70 | -0.23 | -0.06 | 1.41 | 0.80 | ±1.44 | 306.6 |
| strong_2x | 32 | OFF | -0.17 | -0.07 | -0.12 | -0.35 | -0.56 | ±0.50 | 160.8 |
| strong_2x | 32 | ON | 1.89 | -0.10 | 0.08 | 1.87 | 2.08 | ±0.50 | 162.0 |
| strong_2x | 64 | OFF | -0.17 | -0.02 | -0.21 | -0.40 | -0.73 | ±0.60 | 93.8 |
| strong_2x | 64 | ON | 1.89 | 0.16 | -0.04 | 2.00 | 2.31 | ±0.62 | 89.9 |

## A5. Correctness: GMRES residuals, Baseline vs Graphs in the same job

- Runs compared: 88 (every setup, node count, overlap and repeat).
- Initial residuals identical in every run: **True**. GMRES iteration/restart counts identical: **True**.
- Final GMRES error: largest relative difference between builds = **7.8e-06**; between two repeats of the same build = **0.0e+00** (the runs are bit-reproducible).
- So graphs do not change the physics or convergence; they change the floating-point order of a few reductions (differences at the 6th significant digit of the printed error).


## B. Inside one call (traces, mean of ranks 0 and 1, steady-state calls)

Use these for structure (counts, busy fraction, where the host time goes). For absolute savings use Part A: tracing every HIP call adds a few µs per call, so the build with more API calls (Baseline) is slowed more (MaxwellImage saving weak 1x N4: 0.46 ms/call traced vs 0.23 ms/call untraced). First-call times are single samples.


### strong_1x, N64, overlap OFF

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 1.116 | 1.082 | 2.335 | 3.162 | 4.557 | 4.786 |
| GPU busy (ms) | 0.309 | 0.336 | 0.217 | 0.236 | 1.114 | 1.196 |
| GPU busy fraction | 28% | 31% | 11% | 9% | 24% | 25% |
| GPU idle inside the call (ms) | 0.807 | 0.746 | 2.117 | 2.926 | 3.443 | 3.590 |
| idle gap median (µs) | 4.1 | 4.3 | 4.1 | 4.0 | 4.2 | 4.2 |
| idle gap p99 (µs) | 97.3 | 112.8 | 680.7 | 1153.2 | 94.4 | 120.0 |
| gaps > 20 µs per call | 6.6 | 6.4 | 7.1 | 7.4 | 29.0 | 27.5 |
| time in gaps > 20 µs (ms) | 0.444 | 0.425 | 1.838 | 2.667 | 2.048 | 2.226 |
| start → first GPU op (ms) | 0.012 | 0.012 | 0.019 | 0.026 | 0.011 | 0.014 |
| last GPU op → end (ms) | 0.010 | 0.015 | 0.008 | 0.010 | 0.007 | 0.007 |
| kernels per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| GPU ops (kernels+copies) per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| launch API calls per call | 100.0 | 76.0 | 75.0 | 74.0 | 407.0 | 388.0 |
| sync/wait API calls per call | 7.0 | 7.0 | 9.0 | 9.0 | 28.0 | 28.0 |
| event-record calls per call | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| host ms in launch calls | 0.593 | 0.600 | 0.438 | 0.461 | 2.282 | 2.387 |
| host ms in sync/wait calls | 0.077 | 0.104 | 0.097 | 0.106 | 0.293 | 0.361 |
| host ms outside HIP (MPI, CPU) | 0.442 | 0.378 | 1.797 | 2.594 | 1.969 | 2.030 |
| launch latency hipLaunchKernel p50 (µs) | 7.3 | 7.9 | 7.3 | 8.0 | 7.2 | 7.9 |
| launch latency hipGraphLaunch p50 (µs) | – | 8.1 | – | 17.2 | – | 10.0 |
| first call (incl. capture+instantiate) (ms) | 5.09 | 9.89 | 2.06 | 3.24 | 107.85 | 1170.29 |

Graph instantiations (rank 0): **14**, total **24.1 ms**, by cycle index: {0: 13, 1: 1}.
- MaxwellImage: saving per steady call 0.034 ms; extra cost of the first (capture) call 4.81 ms (first Graphs call − first Baseline call) → break-even after **142 calls**
- CalculateB: saving per steady call -0.828 ms (no break-even: graphs not faster here)
- Hat functions: saving per steady call -0.228 ms (no break-even: graphs not faster here)

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| (none: both builds run the same kernels) | | |

### weak_1x, N4, overlap OFF

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 1.602 | 1.587 | 14.081 | 13.808 | 6.312 | 6.280 |
| GPU busy (ms) | 0.820 | 0.843 | 0.414 | 0.430 | 2.948 | 3.015 |
| GPU busy fraction | 51% | 53% | 4% | 5% | 47% | 48% |
| GPU idle inside the call (ms) | 0.782 | 0.744 | 13.667 | 13.378 | 3.364 | 3.265 |
| idle gap median (µs) | 4.3 | 3.9 | 4.3 | 4.0 | 4.6 | 4.1 |
| idle gap p99 (µs) | 120.7 | 135.2 | 6921.1 | 9979.6 | 123.2 | 128.4 |
| gaps > 20 µs per call | 6.3 | 6.1 | 7.8 | 7.5 | 28.6 | 27.4 |
| time in gaps > 20 µs (ms) | 0.480 | 0.497 | 13.427 | 13.183 | 2.357 | 2.411 |
| start → first GPU op (ms) | 0.014 | 0.012 | 0.022 | 0.021 | 0.014 | 0.013 |
| last GPU op → end (ms) | 0.010 | 0.015 | 0.009 | 0.008 | 0.008 | 0.007 |
| kernels per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| GPU ops (kernels+copies) per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| launch API calls per call | 100.0 | 76.0 | 75.0 | 74.0 | 407.0 | 388.0 |
| sync/wait API calls per call | 7.0 | 7.0 | 9.0 | 9.0 | 28.0 | 28.0 |
| event-record calls per call | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| host ms in launch calls | 0.644 | 0.549 | 0.500 | 0.454 | 2.491 | 2.238 |
| host ms in sync/wait calls | 0.490 | 0.597 | 0.230 | 0.259 | 1.621 | 1.871 |
| host ms outside HIP (MPI, CPU) | 0.465 | 0.440 | 13.349 | 13.094 | 2.189 | 2.165 |
| launch latency hipLaunchKernel p50 (µs) | 8.5 | 7.8 | 8.5 | 8.3 | 8.4 | 8.1 |
| launch latency hipGraphLaunch p50 (µs) | – | 18.4 | – | 17.0 | – | 45.6 |
| first call (incl. capture+instantiate) (ms) | 1.97 | 8.24 | 16.15 | 18.55 | 32.33 | 149.54 |

Graph instantiations (rank 0): **14**, total **23.7 ms**, by cycle index: {0: 13, 1: 1}.
- MaxwellImage: saving per steady call 0.015 ms; extra cost of the first (capture) call 6.26 ms (first Graphs call − first Baseline call) → break-even after **420 calls**
- CalculateB: saving per steady call 0.272 ms; extra cost of the first (capture) call 2.39 ms (first Graphs call − first Baseline call) → break-even after **9 calls**
- Hat functions: saving per steady call 0.032 ms; extra cost of the first (capture) call 117.21 ms (first Graphs call − first Baseline call) → break-even after **3714 calls**

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| (none: both builds run the same kernels) | | |

### weak_2x, N4, overlap OFF

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 2.268 | 2.337 | 8.207 | 8.143 | 8.897 | 8.876 |
| GPU busy (ms) | 1.553 | 1.566 | 0.579 | 0.526 | 5.704 | 5.671 |
| GPU busy fraction | 69% | 67% | 10% | 9% | 64% | 64% |
| GPU idle inside the call (ms) | 0.716 | 0.771 | 7.627 | 7.617 | 3.193 | 3.204 |
| idle gap median (µs) | 4.0 | 4.7 | 4.0 | 4.6 | 4.1 | 4.7 |
| idle gap p99 (µs) | 140.1 | 148.0 | 5426.6 | 4014.4 | 142.0 | 110.8 |
| gaps > 20 µs per call | 5.8 | 6.3 | 7.0 | 8.1 | 26.2 | 28.2 |
| time in gaps > 20 µs (ms) | 0.502 | 0.486 | 7.418 | 7.348 | 2.461 | 2.158 |
| start → first GPU op (ms) | 0.013 | 0.013 | 0.023 | 0.027 | 0.013 | 0.015 |
| last GPU op → end (ms) | 0.009 | 0.015 | 0.006 | 0.006 | 0.007 | 0.007 |
| kernels per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| GPU ops (kernels+copies) per call | 109.0 | 109.0 | 75.0 | 75.0 | 410.0 | 410.0 |
| launch API calls per call | 100.0 | 76.0 | 75.0 | 74.0 | 407.0 | 388.0 |
| sync/wait API calls per call | 7.0 | 7.0 | 9.0 | 9.0 | 28.0 | 28.0 |
| event-record calls per call | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| host ms in launch calls | 0.575 | 0.647 | 0.455 | 0.527 | 2.190 | 2.525 |
| host ms in sync/wait calls | 1.208 | 1.260 | 0.410 | 0.377 | 4.387 | 4.414 |
| host ms outside HIP (MPI, CPU) | 0.483 | 0.429 | 7.340 | 7.237 | 2.312 | 1.930 |
| launch latency hipLaunchKernel p50 (µs) | 8.8 | 8.5 | 8.4 | 8.8 | 8.7 | 8.9 |
| launch latency hipGraphLaunch p50 (µs) | – | 35.8 | – | 20.5 | – | 88.2 |
| first call (incl. capture+instantiate) (ms) | 3.04 | 7.16 | 5.33 | 8.99 | 31.12 | 122.58 |

Graph instantiations (rank 0): **14**, total **24.8 ms**, by cycle index: {0: 13, 1: 1}.
- MaxwellImage: saving per steady call -0.069 ms (no break-even: graphs not faster here)
- CalculateB: saving per steady call 0.064 ms; extra cost of the first (capture) call 3.65 ms (first Graphs call − first Baseline call) → break-even after **57 calls**
- Hat functions: saving per steady call 0.022 ms; extra cost of the first (capture) call 91.47 ms (first Graphs call − first Baseline call) → break-even after **4240 calls**

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| (none: both builds run the same kernels) | | |

### strong_1x, N64, overlap ON

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 1.179 | 0.550 | 2.174 | 2.845 | 5.105 | 3.933 |
| GPU busy (ms) | 0.326 | 0.303 | 0.226 | 0.276 | 1.297 | 1.456 |
| GPU busy fraction | 28% | 55% | 12% | 11% | 25% | 37% |
| GPU idle inside the call (ms) | 0.853 | 0.247 | 1.948 | 2.568 | 3.808 | 2.477 |
| idle gap median (µs) | 4.2 | 3.0 | 4.1 | 3.0 | 4.2 | 3.1 |
| idle gap p99 (µs) | 83.2 | 80.1 | 612.8 | 1194.0 | 87.1 | 73.2 |
| gaps > 20 µs per call | 6.6 | 3.1 | 7.3 | 6.5 | 29.3 | 25.3 |
| time in gaps > 20 µs (ms) | 0.414 | 0.163 | 1.644 | 2.391 | 1.883 | 1.361 |
| start → first GPU op (ms) | 0.012 | 0.009 | 0.018 | 0.019 | 0.025 | 0.018 |
| last GPU op → end (ms) | 0.011 | 0.014 | 0.006 | 0.005 | 0.007 | 0.006 |
| kernels per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| GPU ops (kernels+copies) per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| launch API calls per call | 104.0 | 35.0 | 78.0 | 69.0 | 443.0 | 404.0 |
| sync/wait API calls per call | 13.0 | 7.0 | 13.0 | 13.0 | 77.0 | 77.0 |
| event-record calls per call | 6.0 | 3.0 | 4.0 | 4.0 | 49.0 | 49.0 |
| host ms in launch calls | 0.622 | 0.281 | 0.434 | 0.352 | 2.505 | 1.929 |
| host ms in sync/wait calls | 0.074 | 0.112 | 0.101 | 0.119 | 0.284 | 0.358 |
| host ms outside HIP (MPI, CPU) | 0.461 | 0.150 | 1.625 | 2.363 | 2.150 | 1.530 |
| launch latency hipLaunchKernel p50 (µs) | 7.5 | 7.4 | 7.3 | 7.3 | 7.5 | 7.6 |
| launch latency hipGraphLaunch p50 (µs) | – | 6.9 | – | 8.1 | – | 10.9 |
| first call (incl. capture+instantiate) (ms) | 4.37 | 10.42 | 2.06 | 7.50 | 95.91 | 256.37 |

Graph instantiations (rank 0): **17**, total **30.0 ms**, by cycle index: {0: 14, 1: 3}.
- MaxwellImage: saving per steady call 0.629 ms; extra cost of the first (capture) call 6.05 ms (first Graphs call − first Baseline call) → break-even after **10 calls**
- CalculateB: saving per steady call -0.670 ms (no break-even: graphs not faster here)
- Hat functions: saving per steady call 1.172 ms; extra cost of the first (capture) call 160.46 ms (first Graphs call − first Baseline call) → break-even after **137 calls**

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| `k_batchPack2D` | 26.0 | 13.0 |
| `k_batchUnpack2D` | 26.0 | 13.0 |
| `k_batchPackCorners4` | 4.0 | 2.0 |
| `k_batchUnpackCorners4` | 4.0 | 2.0 |
| `__amd_rocclr_copyBuffer` | 2.0 | 1.0 |

### weak_1x, N4, overlap ON

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 1.563 | 1.108 | 15.016 | 13.763 | 6.530 | 6.340 |
| GPU busy (ms) | 0.831 | 0.782 | 0.448 | 0.413 | 3.084 | 3.055 |
| GPU busy fraction | 53% | 71% | 5% | 4% | 47% | 48% |
| GPU idle inside the call (ms) | 0.733 | 0.326 | 14.568 | 13.350 | 3.446 | 3.285 |
| idle gap median (µs) | 3.7 | 3.4 | 3.8 | 3.4 | 3.9 | 3.4 |
| idle gap p99 (µs) | 121.5 | 111.9 | 9540.4 | 9115.5 | 116.2 | 108.0 |
| gaps > 20 µs per call | 6.0 | 3.2 | 7.2 | 6.9 | 27.4 | 27.9 |
| time in gaps > 20 µs (ms) | 0.462 | 0.227 | 14.356 | 13.165 | 2.056 | 2.029 |
| start → first GPU op (ms) | 0.013 | 0.010 | 0.024 | 0.017 | 0.023 | 0.021 |
| last GPU op → end (ms) | 0.009 | 0.016 | 0.006 | 0.006 | 0.008 | 0.007 |
| kernels per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| GPU ops (kernels+copies) per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| launch API calls per call | 104.0 | 35.0 | 78.0 | 69.0 | 443.0 | 404.0 |
| sync/wait API calls per call | 13.0 | 7.0 | 13.0 | 13.0 | 77.0 | 77.0 |
| event-record calls per call | 6.0 | 3.0 | 4.0 | 4.0 | 49.0 | 49.0 |
| host ms in launch calls | 0.595 | 0.371 | 0.482 | 0.418 | 2.446 | 2.225 |
| host ms in sync/wait calls | 0.496 | 0.488 | 0.222 | 0.219 | 1.568 | 1.609 |
| host ms outside HIP (MPI, CPU) | 0.452 | 0.241 | 14.298 | 13.114 | 2.357 | 2.362 |
| launch latency hipLaunchKernel p50 (µs) | 8.6 | 7.8 | 8.5 | 7.5 | 8.7 | 7.7 |
| launch latency hipGraphLaunch p50 (µs) | – | 17.8 | – | 13.2 | – | 12.6 |
| first call (incl. capture+instantiate) (ms) | 1.59 | 8.06 | 21.81 | 10.01 | 33.57 | 202.07 |

Graph instantiations (rank 0): **17**, total **28.9 ms**, by cycle index: {0: 14, 1: 3}.
- MaxwellImage: saving per steady call 0.455 ms; extra cost of the first (capture) call 6.46 ms (first Graphs call − first Baseline call) → break-even after **14 calls**
- CalculateB: saving per steady call 1.253 ms (no break-even: graphs not faster here)
- Hat functions: saving per steady call 0.190 ms; extra cost of the first (capture) call 168.50 ms (first Graphs call − first Baseline call) → break-even after **888 calls**

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| `k_batchPack2D` | 26.0 | 13.0 |
| `k_batchUnpack2D` | 26.0 | 13.0 |
| `k_batchPackCorners4` | 4.0 | 2.0 |
| `k_batchUnpackCorners4` | 4.0 | 2.0 |
| `__amd_rocclr_copyBuffer` | 2.0 | 1.0 |

### weak_2x, N4, overlap ON

| metric | MaxwellImage Baseline | MaxwellImage Graphs | CalculateB Baseline | CalculateB Graphs | Hat functions Baseline | Hat functions Graphs |
|---|---:|---:|---:|---:|---:|---:|
| wall time per call (ms) | 2.330 | 1.812 | 9.860 | 9.983 | 9.126 | 8.900 |
| GPU busy (ms) | 1.523 | 1.491 | 0.525 | 0.536 | 5.652 | 5.615 |
| GPU busy fraction | 65% | 82% | 7% | 7% | 62% | 63% |
| GPU idle inside the call (ms) | 0.807 | 0.321 | 9.334 | 9.447 | 3.474 | 3.284 |
| idle gap median (µs) | 4.7 | 3.9 | 4.6 | 4.2 | 4.8 | 4.3 |
| idle gap p99 (µs) | 118.7 | 113.1 | 4333.9 | 5015.4 | 103.7 | 110.3 |
| gaps > 20 µs per call | 6.5 | 3.1 | 8.1 | 7.5 | 28.0 | 28.4 |
| time in gaps > 20 µs (ms) | 0.481 | 0.210 | 9.037 | 9.208 | 1.737 | 1.882 |
| start → first GPU op (ms) | 0.014 | 0.012 | 0.029 | 0.023 | 0.029 | 0.024 |
| last GPU op → end (ms) | 0.010 | 0.015 | 0.006 | 0.009 | 0.008 | 0.008 |
| kernels per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| GPU ops (kernels+copies) per call | 113.0 | 82.0 | 78.0 | 78.0 | 446.0 | 446.0 |
| launch API calls per call | 104.0 | 35.0 | 78.0 | 69.0 | 443.0 | 404.0 |
| sync/wait API calls per call | 13.0 | 7.0 | 13.0 | 13.0 | 77.0 | 77.0 |
| event-record calls per call | 6.0 | 3.0 | 4.0 | 4.0 | 49.0 | 49.0 |
| host ms in launch calls | 0.731 | 0.535 | 0.575 | 0.486 | 3.000 | 2.617 |
| host ms in sync/wait calls | 1.095 | 0.952 | 0.319 | 0.356 | 3.620 | 3.741 |
| host ms outside HIP (MPI, CPU) | 0.480 | 0.314 | 8.949 | 9.128 | 2.306 | 2.365 |
| launch latency hipLaunchKernel p50 (µs) | 10.1 | 10.4 | 9.0 | 8.1 | 9.6 | 8.6 |
| launch latency hipGraphLaunch p50 (µs) | – | 34.7 | – | 17.3 | – | 15.6 |
| first call (incl. capture+instantiate) (ms) | 2.36 | 7.80 | 8.53 | 13.14 | 51.50 | 53.15 |

Graph instantiations (rank 0): **17**, total **30.3 ms**, by cycle index: {0: 14, 1: 3}.
- MaxwellImage: saving per steady call 0.518 ms; extra cost of the first (capture) call 5.44 ms (first Graphs call − first Baseline call) → break-even after **10 calls**
- CalculateB: saving per steady call -0.123 ms (no break-even: graphs not faster here)
- Hat functions: saving per steady call 0.226 ms; extra cost of the first (capture) call 1.65 ms (first Graphs call − first Baseline call) → break-even after **7 calls**

Kernels per call that differ between the builds (MaxwellImage):

| kernel | Baseline | Graphs |
|---|---:|---:|
| `k_batchPack2D` | 26.0 | 13.0 |
| `k_batchUnpack2D` | 26.0 | 13.0 |
| `k_batchPackCorners4` | 4.0 | 2.0 |
| `k_batchUnpackCorners4` | 4.0 | 2.0 |
| `__amd_rocclr_copyBuffer` | 2.0 | 1.0 |
