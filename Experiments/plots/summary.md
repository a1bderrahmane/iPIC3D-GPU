# Cycle time and speedups

Mean of the repeats (ms per cycle). Speedup = Baseline overlap ON / version, same setup and node count.
Solver-function columns: ms per cycle, speedup vs Baseline with the **same** overlap setting.

Versions: **Baseline** = no graphs, MPI halo; **Graphs** = HIP graphs, MPI halo; **Graphs + NCCL** = HIP graphs, RCCL halo; **Optimized Moments** = graphs + MPI + new moment kernel.


## Weak scaling, 1x (64³ cells/GPU)

### Whole cycle: ms (speedup vs Baseline ON)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 563.2 (1.00×) | 567.6 (1.00×) | 569.9 (1.00×) | 574.9 (1.00×) | 576.3 (1.00×) | 578.4 (1.00×) | 582.5 (1.00×) |
| Baseline, overlap OFF | 563.9 (1.00×) | 566.1 (1.00×) | 569.9 (1.00×) | 574.6 (1.00×) | 577.0 (1.00×) | 579.2 (1.00×) | 580.6 (1.00×) |
| Graphs, overlap ON | 564.7 (1.00×) | 567.4 (1.00×) | 570.6 (1.00×) | 573.3 (1.00×) | 575.4 (1.00×) | 577.7 (1.00×) | 579.3 (1.01×) |
| Graphs, overlap OFF | 565.0 (1.00×) | 566.0 (1.00×) | 569.5 (1.00×) | 574.6 (1.00×) | 577.3 (1.00×) | 579.3 (1.00×) | 581.7 (1.00×) |
| Graphs + NCCL, overlap ON | 569.4 (0.99×) | 570.9 (0.99×) | 570.0 (1.00×) | 575.2 (1.00×) | 577.5 (1.00×) | 580.3 (1.00×) | 583.9 (1.00×) |
| Optimized Moments, overlap ON | 279.7 (2.01×) | 280.2 (2.03×) | 279.6 (2.04×) | 282.5 (2.04×) | 282.5 (2.04×) | 283.0 (2.04×) | 284.5 (2.05×) |
| Optimized Moments, overlap OFF | 280.0 (2.01×) | 280.3 (2.02×) | 281.6 (2.02×) | 283.3 (2.03×) | 284.6 (2.03×) | 285.6 (2.02×) | 287.3 (2.03×) |

### MaxwellImage: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 6.89 (1.00×) | 7.01 (1.00×) | 7.12 (1.00×) | 7.32 (1.00×) | 7.50 (1.00×) | 7.56 (1.00×) | 8.45 (1.00×) |
| Baseline, overlap OFF | 6.85 (1.00×) | 6.85 (1.00×) | 7.04 (1.00×) | 7.17 (1.00×) | 7.35 (1.00×) | 7.41 (1.00×) | 7.95 (1.00×) |
| Graphs, overlap ON | 5.59 (1.23×) | 5.55 (1.26×) | 5.73 (1.24×) | 5.89 (1.24×) | 6.05 (1.24×) | 6.07 (1.25×) | 6.52 (1.30×) |
| Graphs, overlap OFF | 6.97 (0.98×) | 6.95 (0.99×) | 7.16 (0.98×) | 7.24 (0.99×) | 7.44 (0.99×) | 7.57 (0.98×) | 8.02 (0.99×) |
| Graphs + NCCL, overlap ON | 10.36 (0.67×) | 6.62 (1.06×) | 6.96 (1.02×) | 7.00 (1.05×) | 7.21 (1.04×) | 7.43 (1.02×) | 8.40 (1.01×) |
| Optimized Moments, overlap ON | 5.02 (1.37×) | 5.00 (1.40×) | 5.09 (1.40×) | 5.31 (1.38×) | 5.41 (1.39×) | 5.43 (1.39×) | 5.87 (1.44×) |
| Optimized Moments, overlap OFF | 6.08 (1.13×) | 6.15 (1.11×) | 6.33 (1.11×) | 6.44 (1.11×) | 6.63 (1.11×) | 6.72 (1.10×) | 7.26 (1.10×) |

### CalculateB: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 8.22 (1.00×) | 10.77 (1.00×) | 13.27 (1.00×) | 16.16 (1.00×) | 17.95 (1.00×) | 18.54 (1.00×) | 19.40 (1.00×) |
| Baseline, overlap OFF | 8.26 (1.00×) | 10.44 (1.00×) | 13.59 (1.00×) | 17.62 (1.00×) | 19.44 (1.00×) | 20.17 (1.00×) | 19.85 (1.00×) |
| Graphs, overlap ON | 9.84 (0.84×) | 11.73 (0.92×) | 15.42 (0.86×) | 16.66 (0.97×) | 18.39 (0.98×) | 19.70 (0.94×) | 19.40 (1.00×) |
| Graphs, overlap OFF | 8.94 (0.92×) | 10.49 (1.00×) | 13.06 (1.04×) | 17.26 (1.02×) | 19.03 (1.02×) | 19.64 (1.03×) | 20.13 (0.99×) |
| Graphs + NCCL, overlap ON | 9.07 (0.91×) | 10.81 (1.00×) | 13.26 (1.00×) | 16.96 (0.95×) | 18.90 (0.95×) | 19.77 (0.94×) | 22.00 (0.88×) |
| Optimized Moments, overlap ON | 3.16 (2.60×) | 3.50 (3.08×) | 3.70 (3.58×) | 4.93 (3.28×) | 5.14 (3.49×) | 5.52 (3.36×) | 5.65 (3.44×) |
| Optimized Moments, overlap OFF | 2.95 (2.80×) | 3.11 (3.35×) | 4.55 (2.99×) | 4.94 (3.57×) | 5.37 (3.62×) | 5.85 (3.45×) | 6.30 (3.15×) |

### Hat functions: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 4.69 (1.00×) | 4.69 (1.00×) | 4.86 (1.00×) | 4.86 (1.00×) | 4.90 (1.00×) | 5.16 (1.00×) | 5.40 (1.00×) |
| Baseline, overlap OFF | 4.49 (1.00×) | 4.43 (1.00×) | 4.58 (1.00×) | 4.56 (1.00×) | 4.60 (1.00×) | 4.81 (1.00×) | 5.01 (1.00×) |
| Graphs, overlap ON | 4.78 (0.98×) | 4.72 (0.99×) | 4.92 (0.99×) | 4.87 (1.00×) | 4.95 (0.99×) | 5.17 (1.00×) | 5.37 (1.01×) |
| Graphs, overlap OFF | 4.57 (0.98×) | 4.50 (0.98×) | 4.65 (0.98×) | 4.61 (0.99×) | 4.66 (0.99×) | 4.83 (1.00×) | 5.07 (0.99×) |
| Graphs + NCCL, overlap ON | 5.69 (0.82×) | 4.90 (0.96×) | 5.00 (0.97×) | 5.26 (0.92×) | 5.34 (0.92×) | 5.23 (0.99×) | 5.93 (0.91×) |
| Optimized Moments, overlap ON | 3.02 (1.55×) | 3.00 (1.56×) | 3.05 (1.60×) | 3.07 (1.58×) | 3.10 (1.58×) | 3.18 (1.62×) | 3.34 (1.62×) |
| Optimized Moments, overlap OFF | 3.38 (1.33×) | 3.39 (1.31×) | 3.54 (1.29×) | 3.50 (1.30×) | 3.56 (1.29×) | 3.69 (1.30×) | 3.83 (1.31×) |

### Weak efficiency at N64 vs N1

| version | efficiency |
|---|---:|
| Baseline, overlap ON | 96.7% |
| Baseline, overlap OFF | 97.1% |
| Graphs, overlap ON | 97.5% |
| Graphs, overlap OFF | 97.1% |
| Graphs + NCCL, overlap ON | 97.5% |
| Optimized Moments, overlap ON | 98.3% |
| Optimized Moments, overlap OFF | 97.5% |

## Weak scaling, 2x field cells

### Whole cycle: ms (speedup vs Baseline ON)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 583.8 (1.00×) | 585.0 (1.00×) | 588.0 (1.00×) | 589.1 (1.00×) | 592.0 (1.00×) | 593.6 (1.00×) | 597.8 (1.00×) |
| Baseline, overlap OFF | 583.1 (1.00×) | 584.6 (1.00×) | 587.4 (1.00×) | 589.9 (1.00×) | 592.6 (1.00×) | 618.4 (0.96×) | 622.5 (0.96×) |
| Graphs, overlap ON | 581.8 (1.00×) | 582.6 (1.00×) | 584.3 (1.01×) | 586.5 (1.00×) | 588.3 (1.01×) | 590.3 (1.01×) | 595.2 (1.00×) |
| Graphs, overlap OFF | 583.2 (1.00×) | 584.7 (1.00×) | 587.6 (1.00×) | 590.1 (1.00×) | 592.1 (1.00×) | 618.9 (0.96×) | 622.0 (0.96×) |
| Graphs + NCCL, overlap ON | 587.9 (0.99×) | 586.2 (1.00×) | 587.6 (1.00×) | 591.8 (1.00×) | 593.8 (1.00×) | 594.1 (1.00×) | 600.0 (1.00×) |
| Optimized Moments, overlap ON | 311.7 (1.87×) | 310.6 (1.88×) | 312.2 (1.88×) | 314.1 (1.88×) | 315.5 (1.88×) | 315.9 (1.88×) | 319.8 (1.87×) |
| Optimized Moments, overlap OFF | 313.6 (1.86×) | 312.5 (1.87×) | 313.3 (1.88×) | 316.3 (1.86×) | 317.3 (1.87×) | 319.5 (1.86×) | 322.1 (1.86×) |

### MaxwellImage: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 15.11 (1.00×) | 15.23 (1.00×) | 16.08 (1.00×) | 16.27 (1.00×) | 16.69 (1.00×) | 16.78 (1.00×) | 18.80 (1.00×) |
| Baseline, overlap OFF | 14.92 (1.00×) | 15.16 (1.00×) | 15.73 (1.00×) | 16.03 (1.00×) | 16.55 (1.00×) | 16.53 (1.00×) | 18.72 (1.00×) |
| Graphs, overlap ON | 12.94 (1.17×) | 13.11 (1.16×) | 13.72 (1.17×) | 13.93 (1.17×) | 14.26 (1.17×) | 14.31 (1.17×) | 16.27 (1.16×) |
| Graphs, overlap OFF | 15.14 (0.99×) | 15.32 (0.99×) | 15.85 (0.99×) | 16.21 (0.99×) | 16.62 (1.00×) | 16.82 (0.98×) | 18.91 (0.99×) |
| Graphs + NCCL, overlap ON | 16.38 (0.92×) | 15.27 (1.00×) | 15.21 (1.06×) | 15.75 (1.03×) | 16.26 (1.03×) | 16.26 (1.03×) | 19.14 (0.98×) |
| Optimized Moments, overlap ON | 10.20 (1.48×) | 10.26 (1.48×) | 10.81 (1.49×) | 11.10 (1.47×) | 11.27 (1.48×) | 11.41 (1.47×) | 12.85 (1.46×) |
| Optimized Moments, overlap OFF | 11.76 (1.27×) | 11.95 (1.27×) | 12.35 (1.27×) | 12.58 (1.27×) | 12.98 (1.27×) | 13.05 (1.27×) | 15.01 (1.25×) |

### CalculateB: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 5.95 (1.00×) | 8.10 (1.00×) | 8.78 (1.00×) | 9.01 (1.00×) | 10.48 (1.00×) | 11.42 (1.00×) | 11.71 (1.00×) |
| Baseline, overlap OFF | 6.17 (1.00×) | 7.41 (1.00×) | 8.89 (1.00×) | 10.27 (1.00×) | 11.23 (1.00×) | 24.07 (1.00×) | 19.31 (1.00×) |
| Graphs, overlap ON | 6.40 (0.93×) | 7.51 (1.08×) | 7.76 (1.13×) | 8.58 (1.05×) | 9.87 (1.06×) | 10.92 (1.05×) | 11.27 (1.04×) |
| Graphs, overlap OFF | 5.91 (1.04×) | 7.42 (1.00×) | 8.93 (1.00×) | 10.18 (1.01×) | 11.29 (0.99×) | 24.11 (1.00×) | 18.85 (1.02×) |
| Graphs + NCCL, overlap ON | 7.03 (0.85×) | 7.80 (1.04×) | 8.64 (1.02×) | 10.61 (0.85×) | 11.68 (0.90×) | 12.36 (0.92×) | 13.11 (0.89×) |
| Optimized Moments, overlap ON | 5.21 (1.14×) | 4.87 (1.66×) | 5.72 (1.53×) | 6.52 (1.38×) | 8.19 (1.28×) | 7.62 (1.50×) | 8.76 (1.34×) |
| Optimized Moments, overlap OFF | 5.52 (1.12×) | 5.18 (1.43×) | 5.89 (1.51×) | 7.14 (1.44×) | 7.52 (1.49×) | 8.26 (2.92×) | 8.19 (2.36×) |

### Hat functions: ms per cycle (speedup vs Baseline, same overlap)

| version | N1 | N2 | N4 | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, overlap ON | 7.74 (1.00×) | 7.60 (1.00×) | 7.94 (1.00×) | 7.96 (1.00×) | 7.97 (1.00×) | 8.16 (1.00×) | 8.45 (1.00×) |
| Baseline, overlap OFF | 7.47 (1.00×) | 7.40 (1.00×) | 7.64 (1.00×) | 7.69 (1.00×) | 7.78 (1.00×) | 7.85 (1.00×) | 8.07 (1.00×) |
| Graphs, overlap ON | 7.66 (1.01×) | 7.60 (1.00×) | 7.85 (1.01×) | 7.91 (1.01×) | 7.92 (1.01×) | 8.11 (1.01×) | 8.40 (1.01×) |
| Graphs, overlap OFF | 7.52 (0.99×) | 7.36 (1.01×) | 7.60 (1.01×) | 7.66 (1.00×) | 7.71 (1.01×) | 7.78 (1.01×) | 8.03 (1.00×) |
| Graphs + NCCL, overlap ON | 9.40 (0.82×) | 8.18 (0.93×) | 8.13 (0.98×) | 8.53 (0.93×) | 8.60 (0.93×) | 8.51 (0.96×) | 9.27 (0.91×) |
| Optimized Moments, overlap ON | 4.02 (1.93×) | 3.94 (1.93×) | 4.13 (1.92×) | 4.21 (1.89×) | 4.16 (1.92×) | 4.34 (1.88×) | 4.41 (1.91×) |
| Optimized Moments, overlap OFF | 4.49 (1.66×) | 4.46 (1.66×) | 4.52 (1.69×) | 4.59 (1.68×) | 4.66 (1.67×) | 4.80 (1.64×) | 5.06 (1.60×) |

### Weak efficiency at N64 vs N1

| version | efficiency |
|---|---:|
| Baseline, overlap ON | 97.7% |
| Baseline, overlap OFF | 93.7% |
| Graphs, overlap ON | 97.8% |
| Graphs, overlap OFF | 93.8% |
| Graphs + NCCL, overlap ON | 98.0% |
| Optimized Moments, overlap ON | 97.5% |
| Optimized Moments, overlap OFF | 97.3% |

## Strong scaling, 1x (256³ global)

### Whole cycle: ms (speedup vs Baseline ON)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 572.8 (1.00×) | 296.1 (1.00×) | 153.2 (1.00×) | 83.3 (1.00×) |
| Baseline, overlap OFF | 571.6 (1.00×) | 306.5 (0.97×) | 152.9 (1.00×) | 85.3 (0.98×) |
| Graphs, overlap ON | 572.1 (1.00×) | 294.3 (1.01×) | 152.5 (1.00×) | 82.0 (1.01×) |
| Graphs, overlap OFF | 572.1 (1.00×) | 306.6 (0.97×) | 152.6 (1.00×) | 85.3 (0.98×) |
| Graphs + NCCL, overlap ON | 573.4 (1.00×) | 295.0 (1.00×) | 153.4 (1.00×) | 83.8 (0.99×) |
| Optimized Moments, overlap ON | 282.3 (2.03×) | 146.1 (2.03×) | 79.3 (1.93×) | 44.6 (1.87×) |
| Optimized Moments, overlap OFF | 283.9 (2.02×) | 147.5 (2.01×) | 83.4 (1.84×) | 45.8 (1.82×) |

### MaxwellImage: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 7.28 (1.00×) | 5.55 (1.00×) | 4.54 (1.00×) | 4.05 (1.00×) |
| Baseline, overlap OFF | 7.15 (1.00×) | 5.39 (1.00×) | 4.40 (1.00×) | 3.88 (1.00×) |
| Graphs, overlap ON | 5.90 (1.23×) | 4.20 (1.32×) | 3.15 (1.44×) | 2.67 (1.52×) |
| Graphs, overlap OFF | 7.24 (0.99×) | 5.47 (0.98×) | 4.44 (0.99×) | 3.93 (0.99×) |
| Graphs + NCCL, overlap ON | 7.02 (1.04×) | 4.85 (1.14×) | 3.73 (1.22×) | 3.79 (1.07×) |
| Optimized Moments, overlap ON | 5.28 (1.38×) | 3.77 (1.47×) | 2.93 (1.55×) | 2.55 (1.59×) |
| Optimized Moments, overlap OFF | 6.44 (1.11×) | 5.00 (1.08×) | 4.86 (0.91×) | 3.84 (1.01×) |

### CalculateB: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 15.49 (1.00×) | 9.67 (1.00×) | 3.95 (1.00×) | 3.15 (1.00×) |
| Baseline, overlap OFF | 15.15 (1.00×) | 16.61 (1.00×) | 4.07 (1.00×) | 3.41 (1.00×) |
| Graphs, overlap ON | 15.63 (0.99×) | 9.21 (1.05×) | 4.22 (0.94×) | 2.94 (1.07×) |
| Graphs, overlap OFF | 15.49 (0.98×) | 16.53 (1.00×) | 4.00 (1.02×) | 3.36 (1.01×) |
| Graphs + NCCL, overlap ON | 15.57 (1.00×) | 8.57 (1.13×) | 4.16 (0.95×) | 3.31 (0.95×) |
| Optimized Moments, overlap ON | 5.76 (2.69×) | 3.92 (2.46×) | 3.26 (1.21×) | 1.74 (1.81×) |
| Optimized Moments, overlap OFF | 5.80 (2.61×) | 3.65 (4.55×) | 2.72 (1.50×) | 1.64 (2.08×) |

### Hat functions: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 4.83 (1.00×) | 3.71 (1.00×) | 3.33 (1.00×) | 3.10 (1.00×) |
| Baseline, overlap OFF | 4.53 (1.00×) | 3.46 (1.00×) | 3.06 (1.00×) | 2.84 (1.00×) |
| Graphs, overlap ON | 4.87 (0.99×) | 3.76 (0.99×) | 3.48 (0.96×) | 3.34 (0.93×) |
| Graphs, overlap OFF | 4.59 (0.99×) | 3.51 (0.99×) | 3.04 (1.01×) | 2.93 (0.97×) |
| Graphs + NCCL, overlap ON | 5.29 (0.91×) | 4.19 (0.89×) | 3.64 (0.92×) | 3.91 (0.79×) |
| Optimized Moments, overlap ON | 3.05 (1.58×) | 2.59 (1.43×) | 2.40 (1.39×) | 2.35 (1.32×) |
| Optimized Moments, overlap OFF | 3.49 (1.30×) | 3.05 (1.13×) | 2.93 (1.04×) | 2.90 (0.98×) |

### Parallel efficiency at N64 vs N8

| version | efficiency |
|---|---:|
| Baseline, overlap ON | 86.0% |
| Baseline, overlap OFF | 83.7% |
| Graphs, overlap ON | 87.2% |
| Graphs, overlap OFF | 83.8% |
| Graphs + NCCL, overlap ON | 85.6% |
| Optimized Moments, overlap ON | 79.1% |
| Optimized Moments, overlap OFF | 77.4% |

## Strong scaling, 2x (256x512x256)

### Whole cycle: ms (speedup vs Baseline ON)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 591.0 (1.00×) | 306.6 (1.00×) | 162.0 (1.00×) | 89.9 (1.00×) |
| Baseline, overlap OFF | 590.2 (1.00×) | 306.2 (1.00×) | 160.8 (1.01×) | 93.8 (0.96×) |
| Graphs, overlap ON | 586.9 (1.01×) | 305.8 (1.00×) | 159.9 (1.01×) | 87.6 (1.03×) |
| Graphs, overlap OFF | 590.4 (1.00×) | 306.1 (1.00×) | 161.4 (1.00×) | 94.6 (0.95×) |
| Graphs + NCCL, overlap ON | 591.7 (1.00×) | 306.6 (1.00×) | 162.2 (1.00×) | 89.9 (1.00×) |
| Optimized Moments, overlap ON | 313.8 (1.88×) | 165.8 (1.85×) | 88.5 (1.83×) | 50.8 (1.77×) |
| Optimized Moments, overlap OFF | 315.3 (1.87×) | 167.7 (1.83×) | 91.7 (1.77×) | 52.7 (1.71×) |

### MaxwellImage: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 16.29 (1.00×) | 10.04 (1.00×) | 7.47 (1.00×) | 6.13 (1.00×) |
| Baseline, overlap OFF | 16.00 (1.00×) | 9.96 (1.00×) | 7.21 (1.00×) | 5.82 (1.00×) |
| Graphs, overlap ON | 13.95 (1.17×) | 8.35 (1.20×) | 5.58 (1.34×) | 4.25 (1.44×) |
| Graphs, overlap OFF | 16.24 (0.99×) | 10.12 (0.98×) | 7.38 (0.98×) | 5.99 (0.97×) |
| Graphs + NCCL, overlap ON | 15.82 (1.03×) | 9.58 (1.05×) | 6.49 (1.15×) | 6.15 (1.00×) |
| Optimized Moments, overlap ON | 10.97 (1.49×) | 7.39 (1.36×) | 5.01 (1.49×) | 3.99 (1.54×) |
| Optimized Moments, overlap OFF | 12.61 (1.27×) | 8.93 (1.12×) | 6.85 (1.05×) | 5.71 (1.02×) |

### CalculateB: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 9.83 (1.00×) | 5.79 (1.00×) | 3.45 (1.00×) | 2.52 (1.00×) |
| Baseline, overlap OFF | 10.63 (1.00×) | 5.90 (1.00×) | 3.31 (1.00×) | 2.86 (1.00×) |
| Graphs, overlap ON | 9.05 (1.09×) | 6.02 (0.96×) | 3.55 (0.97×) | 2.36 (1.07×) |
| Graphs, overlap OFF | 10.37 (1.02×) | 5.58 (1.06×) | 3.38 (0.98×) | 2.88 (0.99×) |
| Graphs + NCCL, overlap ON | 10.71 (0.92×) | 5.50 (1.05×) | 3.67 (0.94×) | 2.48 (1.02×) |
| Optimized Moments, overlap ON | 7.01 (1.40×) | 4.51 (1.29×) | 3.04 (1.13×) | 2.19 (1.15×) |
| Optimized Moments, overlap OFF | 6.58 (1.61×) | 4.66 (1.27×) | 2.86 (1.16×) | 2.26 (1.26×) |

### Hat functions: ms per cycle (speedup vs Baseline, same overlap)

| version | N8 | N16 | N32 | N64 |
|---|---:|---:|---:|---:|
| Baseline, overlap ON | 7.97 (1.00×) | 5.10 (1.00×) | 3.93 (1.00×) | 3.55 (1.00×) |
| Baseline, overlap OFF | 7.68 (1.00×) | 4.89 (1.00×) | 3.50 (1.00×) | 3.06 (1.00×) |
| Graphs, overlap ON | 7.92 (1.01×) | 5.16 (0.99×) | 3.85 (1.02×) | 3.59 (0.99×) |
| Graphs, overlap OFF | 7.70 (1.00×) | 4.96 (0.99×) | 3.62 (0.97×) | 3.27 (0.94×) |
| Graphs + NCCL, overlap ON | 8.58 (0.93×) | 5.49 (0.93×) | 4.04 (0.97×) | 4.25 (0.83×) |
| Optimized Moments, overlap ON | 4.13 (1.93×) | 3.27 (1.56×) | 2.61 (1.51×) | 2.44 (1.46×) |
| Optimized Moments, overlap OFF | 4.57 (1.68×) | 3.69 (1.33×) | 3.11 (1.13×) | 3.01 (1.02×) |

### Parallel efficiency at N64 vs N8

| version | efficiency |
|---|---:|
| Baseline, overlap ON | 82.1% |
| Baseline, overlap OFF | 78.6% |
| Graphs, overlap ON | 83.7% |
| Graphs, overlap OFF | 78.0% |
| Graphs + NCCL, overlap ON | 82.2% |
| Optimized Moments, overlap ON | 77.2% |
| Optimized Moments, overlap OFF | 74.8% |
