/**
 * @file GPUBlas.cu
 * @brief CUDA kernel implementations for GPU BLAS-like operations.
 *        See GPUBlas.cuh for API documentation.
 */

#include "GPUBlas.cuh"
#include "GPUFieldArray.cuh" // for fillKernelLaunch

#ifdef GPU_SOLVER

// =========================================================================
//  Kernel configuration
// =========================================================================
static constexpr int BLAS_BLOCK = 256;
static constexpr int MAX_WARPS = BLAS_BLOCK / WARP_SIZE;
static inline size_t divCeil(size_t n, size_t d) { return (n + d - 1) / d; }

// =========================================================================
//  Element-wise CUDA kernels
// =========================================================================

template <typename T>
__global__ void k_scale(T* __restrict__ d, T alfa, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    d[i] *= alfa;
}

template <typename T>
__global__ void k_scaleCopy(T* __restrict__ dst, const T* __restrict__ src,
                            T alfa, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = src[i] * alfa;
}

template <typename T>
__global__ void k_sum(T* __restrict__ dst, const T* __restrict__ src,
                      size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] += src[i];
}

template <typename T>
__global__ void k_sub(T* __restrict__ dst, const T* __restrict__ src,
                      size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] -= src[i];
}

template <typename T>
__global__ void k_subRes(T* __restrict__ res, const T* __restrict__ a,
                         const T* __restrict__ b, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    res[i] = a[i] - b[i];
}

template <typename T>
__global__ void k_addscale(T alfa, T* __restrict__ dst,
                           const T* __restrict__ src, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] += alfa * src[i];
}

template <typename T>
__global__ void k_addscale2(T alfa, T beta, T* __restrict__ dst,
                            const T* __restrict__ src, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = beta * dst[i] + alfa * src[i];
}

template <typename T> __global__ void k_neg(T* __restrict__ d, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    d[i] = -d[i];
}

// =========================================================================
//  Element-wise host wrappers
// =========================================================================

void gpuEqValue(cudaSolverType* d, cudaSolverType val, size_t n,
                cudaStream_t stream) {
  if (n == 0)
    return;
  if (val == cudaSolverType{}) {
    cudaErrChk(cudaMemsetAsync(d, 0, n * sizeof(cudaSolverType), stream));
  } else {
    GPUFieldArray3::fillKernelLaunch(d, val, n, stream);
  }
}

void gpuScale(cudaSolverType* d, cudaSolverType alfa, size_t n,
              cudaStream_t stream) {
  if (n == 0)
    return;
  k_scale<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(d, alfa, n);
  cudaErrChk(cudaGetLastError());
}

void gpuScaleCopy(cudaSolverType* dst, const cudaSolverType* src,
                  cudaSolverType alfa, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_scaleCopy<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(dst, src, alfa,
                                                                 n);
  cudaErrChk(cudaGetLastError());
}

void gpuSum(cudaSolverType* dst, const cudaSolverType* src, size_t n,
            cudaStream_t stream) {
  if (n == 0)
    return;
  k_sum<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(dst, src, n);
  cudaErrChk(cudaGetLastError());
}

void gpuSub(cudaSolverType* dst, const cudaSolverType* src, size_t n,
            cudaStream_t stream) {
  if (n == 0)
    return;
  k_sub<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(dst, src, n);
  cudaErrChk(cudaGetLastError());
}

void gpuSubRes(cudaSolverType* res, const cudaSolverType* a,
               const cudaSolverType* b, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_subRes<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(res, a, b, n);
  cudaErrChk(cudaGetLastError());
}

void gpuAddscale(cudaSolverType alfa, cudaSolverType* dst,
                 const cudaSolverType* src, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_addscale<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(alfa, dst, src,
                                                                n);
  cudaErrChk(cudaGetLastError());
}

void gpuAddscale2(cudaSolverType alfa, cudaSolverType beta, cudaSolverType* dst,
                  const cudaSolverType* src, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_addscale2<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(alfa, beta,
                                                                 dst, src, n);
  cudaErrChk(cudaGetLastError());
}

void gpuNeg(cudaSolverType* d, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_neg<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(d, n);
  cudaErrChk(cudaGetLastError());
}

void gpuEq(cudaSolverType* dst, const cudaSolverType* src, size_t n,
           cudaStream_t stream) {
  if (n == 0)
    return;
  cudaErrChk(cudaMemcpyAsync(dst, src, n * sizeof(cudaSolverType),
                             cudaMemcpyDeviceToDevice, stream));
}

// =========================================================================
//  Fused triple kernels – 3 arrays in one launch
// =========================================================================

template <typename T>
__global__ void k_neg3(T* __restrict__ dX, T* __restrict__ dY,
                       T* __restrict__ dZ, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dX[i] = -dX[i];
    dY[i] = -dY[i];
    dZ[i] = -dZ[i];
  }
}

template <typename T>
__global__ void k_sub3(T* __restrict__ dstX, const T* __restrict__ srcX,
                       T* __restrict__ dstY, const T* __restrict__ srcY,
                       T* __restrict__ dstZ, const T* __restrict__ srcZ,
                       size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] -= srcX[i];
    dstY[i] -= srcY[i];
    dstZ[i] -= srcZ[i];
  }
}

template <typename T>
__global__ void k_scale3(T* __restrict__ dX, T* __restrict__ dY,
                         T* __restrict__ dZ, T alfa, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dX[i] *= alfa;
    dY[i] *= alfa;
    dZ[i] *= alfa;
  }
}

template <typename T>
__global__ void k_sumAddTwo3(T* __restrict__ dstX, const T* __restrict__ srcAX,
                             const T* __restrict__ srcBX, T* __restrict__ dstY,
                             const T* __restrict__ srcAY,
                             const T* __restrict__ srcBY, T* __restrict__ dstZ,
                             const T* __restrict__ srcAZ,
                             const T* __restrict__ srcBZ, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] += srcAX[i] + srcBX[i];
    dstY[i] += srcAY[i] + srcBY[i];
    dstZ[i] += srcAZ[i] + srcBZ[i];
  }
}

template <typename T>
__global__ void k_scaleCopy3(T* __restrict__ dstX, const T* __restrict__ srcX,
                             T* __restrict__ dstY, const T* __restrict__ srcY,
                             T* __restrict__ dstZ, const T* __restrict__ srcZ,
                             T alfa, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] = srcX[i] * alfa;
    dstY[i] = srcY[i] * alfa;
    dstZ[i] = srcZ[i] * alfa;
  }
}

template <typename T>
__global__ void k_sum3(T* __restrict__ dstX, const T* __restrict__ srcX,
                       T* __restrict__ dstY, const T* __restrict__ srcY,
                       T* __restrict__ dstZ, const T* __restrict__ srcZ,
                       size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] += srcX[i];
    dstY[i] += srcY[i];
    dstZ[i] += srcZ[i];
  }
}

template <typename T>
__global__ void k_addscale3(T alfa, T* __restrict__ dstX,
                            const T* __restrict__ srcX, T* __restrict__ dstY,
                            const T* __restrict__ srcY, T* __restrict__ dstZ,
                            const T* __restrict__ srcZ, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] += alfa * srcX[i];
    dstY[i] += alfa * srcY[i];
    dstZ[i] += alfa * srcZ[i];
  }
}

template <typename T>
__global__ void k_addscale2_3(T alfa, T beta, T* __restrict__ dstX,
                              const T* __restrict__ srcX, T* __restrict__ dstY,
                              const T* __restrict__ srcY, T* __restrict__ dstZ,
                              const T* __restrict__ srcZ, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    dstX[i] = alfa * srcX[i] + beta * dstX[i];
    dstY[i] = alfa * srcY[i] + beta * dstY[i];
    dstZ[i] = alfa * srcZ[i] + beta * dstZ[i];
  }
}

// ---- Fused triple host wrappers ----

void gpuNeg3(cudaSolverType* dX, cudaSolverType* dY, cudaSolverType* dZ,
             size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_neg3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(dX, dY, dZ, n);
  cudaErrChk(cudaGetLastError());
}

void gpuSub3(cudaSolverType* dstX, const cudaSolverType* srcX,
             cudaSolverType* dstY, const cudaSolverType* srcY,
             cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
             cudaStream_t stream) {
  if (n == 0)
    return;
  k_sub3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      dstX, srcX, dstY, srcY, dstZ, srcZ, n);
  cudaErrChk(cudaGetLastError());
}

void gpuScale3(cudaSolverType* dX, cudaSolverType* dY, cudaSolverType* dZ,
               cudaSolverType alfa, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_scale3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(dX, dY, dZ, alfa,
                                                              n);
  cudaErrChk(cudaGetLastError());
}

void gpuSumAddTwo3(cudaSolverType* dstX, const cudaSolverType* srcAX,
                   const cudaSolverType* srcBX, cudaSolverType* dstY,
                   const cudaSolverType* srcAY, const cudaSolverType* srcBY,
                   cudaSolverType* dstZ, const cudaSolverType* srcAZ,
                   const cudaSolverType* srcBZ, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_sumAddTwo3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      dstX, srcAX, srcBX, dstY, srcAY, srcBY, dstZ, srcAZ, srcBZ, n);
  cudaErrChk(cudaGetLastError());
}

void gpuSetAll0_N(cudaSolverType** d_ptrs, int nFields, size_t n,
                  cudaStream_t stream) {
  for (int f = 0; f < nFields; ++f)
    cudaErrChk(
        cudaMemsetAsync(d_ptrs[f], 0, n * sizeof(cudaSolverType), stream));
}

void gpuScaleCopy3(cudaSolverType* dstX, const cudaSolverType* srcX,
                   cudaSolverType* dstY, const cudaSolverType* srcY,
                   cudaSolverType* dstZ, const cudaSolverType* srcZ,
                   cudaSolverType alfa, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_scaleCopy3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      dstX, srcX, dstY, srcY, dstZ, srcZ, alfa, n);
  cudaErrChk(cudaGetLastError());
}

void gpuSum3(cudaSolverType* dstX, const cudaSolverType* srcX,
             cudaSolverType* dstY, const cudaSolverType* srcY,
             cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
             cudaStream_t stream) {
  if (n == 0)
    return;
  k_sum3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      dstX, srcX, dstY, srcY, dstZ, srcZ, n);
  cudaErrChk(cudaGetLastError());
}

void gpuAddscale3(cudaSolverType alfa, cudaSolverType* dstX,
                  const cudaSolverType* srcX, cudaSolverType* dstY,
                  const cudaSolverType* srcY, cudaSolverType* dstZ,
                  const cudaSolverType* srcZ, size_t n, cudaStream_t stream) {
  if (n == 0)
    return;
  k_addscale3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      alfa, dstX, srcX, dstY, srcY, dstZ, srcZ, n);
  cudaErrChk(cudaGetLastError());
}

void gpuAddscale2_3(cudaSolverType alfa, cudaSolverType beta,
                    cudaSolverType* dstX, const cudaSolverType* srcX,
                    cudaSolverType* dstY, const cudaSolverType* srcY,
                    cudaSolverType* dstZ, const cudaSolverType* srcZ, size_t n,
                    cudaStream_t stream) {
  if (n == 0)
    return;
  k_addscale2_3<<<divCeil(n, BLAS_BLOCK), BLAS_BLOCK, 0, stream>>>(
      alfa, beta, dstX, srcX, dstY, srcY, dstZ, srcZ, n);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  Reductions: deterministic two-pass (no floating-point atomics)
//
//  Pass 1: each block reduces its grid-stride slice and writes one partial
//          per accumulator to d_scratch[BLAS_PARTIALS_OFFSET + j*grid + b].
//  Pass 2: one block per accumulator sums the `grid` partials into
//          d_scratch[j].
//  The previous version did atomicAdd(double) from up to 1024 blocks onto
//  one address. On gfx90a that compiles to a CAS loop (no
//  -munsafe-fp-atomics), which serialises: ~300 us for a 0.8M-element norm
//  against ~16 us for an element-wise kernel on the same vector. The
//  batched kernel also kept a runtime-indexed sums[33] array, which spilled
//  to scratch memory; it is now templated on the batch size.
//  Results are bitwise reproducible run to run (fixed summation order).
// =========================================================================

static constexpr int REDUCE_MAX_GRID = 1024;
static_assert(BLAS_SCRATCH_DOUBLES >=
                  BLAS_PARTIALS_OFFSET + REDUCE_MAX_GRID * BLAS_MAX_BATCH,
              "BLAS scratch too small for partials");

static inline int reduceGridSize(size_t n) {
  int blocks = (int)divCeil(n, BLAS_BLOCK);
  return (blocks > REDUCE_MAX_GRID) ? REDUCE_MAX_GRID : blocks;
}

// Block-wide sum; result valid in thread 0.
template <typename T> __device__ __forceinline__ T blockReduceSum(T v) {
  __shared__ T warpSums[MAX_WARPS];
  v = warp_reduce_sum(v);
  const int lane = threadIdx.x % WARP_SIZE, warpId = threadIdx.x / WARP_SIZE;
  __syncthreads(); // warpSums may be reused by consecutive calls
  if (lane == 0)
    warpSums[warpId] = v;
  __syncthreads();
  if (warpId == 0) {
    v = (lane < MAX_WARPS) ? warpSums[lane] : T(0);
    v = warp_reduce_sum(v);
  }
  return v;
}

// Pass 2: blockIdx.x = accumulator index j.
template <typename T>
__global__ void k_reduceFinal(const T* __restrict__ partials, int nPartials,
                              T* __restrict__ out) {
  const int j = blockIdx.x;
  T sum = 0;
  for (int b = threadIdx.x; b < nPartials; b += blockDim.x)
    sum += partials[(size_t)j * nPartials + b];
  sum = blockReduceSum(sum);
  if (threadIdx.x == 0)
    out[j] = sum;
}

template <typename T>
__global__ void k_dotPartial(const T* __restrict__ a, const T* __restrict__ b,
                             size_t n, T* __restrict__ partials) {
  T sum = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x)
    sum += a[i] * b[i];
  sum = blockReduceSum(sum);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = sum;
}

template <typename T>
__global__ void k_norm2Partial(const T* __restrict__ a, size_t n,
                               T* __restrict__ partials) {
  T sum = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x) {
    T v = a[i];
    sum += v * v;
  }
  sum = blockReduceSum(sum);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = sum;
}

// Writes the reduced scalar to d_scratch[0].
static void launchDotOrNorm(const cudaSolverType* a, const cudaSolverType* b,
                            size_t n, cudaSolverType* d_scratch,
                            cudaStream_t stream) {
  if (n == 0) {
    cudaErrChk(cudaMemsetAsync(d_scratch, 0, sizeof(cudaSolverType), stream));
    return;
  }
  const int grid = reduceGridSize(n);
  cudaSolverType* partials = d_scratch + BLAS_PARTIALS_OFFSET;
  if (b)
    k_dotPartial<<<grid, BLAS_BLOCK, 0, stream>>>(a, b, n, partials);
  else
    k_norm2Partial<<<grid, BLAS_BLOCK, 0, stream>>>(a, n, partials);
  cudaErrChk(cudaGetLastError());
  k_reduceFinal<<<1, BLAS_BLOCK, 0, stream>>>(partials, grid, d_scratch);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  Reduction host wrappers
// =========================================================================

cudaSolverType gpuDot(const cudaSolverType* a, const cudaSolverType* b,
                      size_t n, cudaSolverType* d_scratch,
                      cudaStream_t stream) {
  launchDotOrNorm(a, b, n, d_scratch, stream);
  cudaSolverType result;
  cudaErrChk(cudaMemcpyAsync(&result, d_scratch, sizeof(cudaSolverType),
                             cudaMemcpyDeviceToHost, stream));
  cudaErrChk(cudaStreamSynchronize(stream));
  return result;
}

cudaSolverType gpuNorm2(const cudaSolverType* a, size_t n,
                        cudaSolverType* d_scratch, cudaStream_t stream) {
  launchDotOrNorm(a, nullptr, n, d_scratch, stream);
  cudaSolverType result;
  cudaErrChk(cudaMemcpyAsync(&result, d_scratch, sizeof(cudaSolverType),
                             cudaMemcpyDeviceToHost, stream));
  cudaErrChk(cudaStreamSynchronize(stream));
  return result;
}

// ---- Async variants (no stream sync — caller must sync before reading) ----

void gpuNorm2_async(const cudaSolverType* a, size_t n,
                    cudaSolverType* d_scratch, cudaSolverType* h_result,
                    cudaStream_t stream) {
  launchDotOrNorm(a, nullptr, n, d_scratch, stream);
  cudaErrChk(cudaMemcpyAsync(h_result, d_scratch, sizeof(cudaSolverType),
                             cudaMemcpyDeviceToHost, stream));
}

void gpuDot_async(const cudaSolverType* a, const cudaSolverType* b, size_t n,
                  cudaSolverType* d_scratch, cudaSolverType* h_result,
                  cudaStream_t stream) {
  launchDotOrNorm(a, b, n, d_scratch, stream);
  cudaErrChk(cudaMemcpyAsync(h_result, d_scratch, sizeof(cudaSolverType),
                             cudaMemcpyDeviceToHost, stream));
}

// =========================================================================
//  Batched dot+norm kernel for GMRES Arnoldi
//  d_out[0..k] = dot(w, V[j]), d_out[k+1] = norm2(w).
//  TOTAL = k+2 is a template parameter so the accumulators stay in registers.
// =========================================================================

template <typename T, int TOTAL>
__global__ void k_batchedDotNormPartial(const T* __restrict__ w,
                                        const T* __restrict__ V_base,
                                        size_t stride, size_t n,
                                        T* __restrict__ partials) {
  constexpr int KP1 = TOTAL - 1;
  T sums[TOTAL];
#pragma unroll
  for (int j = 0; j < TOTAL; j++)
    sums[j] = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x) {
    const T wi = w[i];
#pragma unroll
    for (int j = 0; j < KP1; j++)
      sums[j] += wi * V_base[j * stride + i];
    sums[KP1] += wi * wi;
  }
#pragma unroll
  for (int j = 0; j < TOTAL; j++) {
    T v = blockReduceSum(sums[j]);
    if (threadIdx.x == 0)
      partials[(size_t)j * gridDim.x + blockIdx.x] = v;
  }
}

template <int TOTAL>
static void launchBatched(const cudaSolverType* w, const cudaSolverType* V,
                          size_t stride, size_t n, int grid,
                          cudaSolverType* partials, cudaStream_t stream) {
  k_batchedDotNormPartial<cudaSolverType, TOTAL>
      <<<grid, BLAS_BLOCK, 0, stream>>>(w, V, stride, n, partials);
}

void gpuBatchedDotNorm(const cudaSolverType* w, const cudaSolverType* V_base,
                       size_t stride, int k, size_t n, cudaSolverType* d_out,
                       cudaStream_t stream) {
  const int total = k + 2; // k+1 dots + norm2
  if (total > BLAS_MAX_BATCH) {
    fprintf(stderr, "gpuBatchedDotNorm: k=%d exceeds BLAS_MAX_BATCH\n", k);
    abort();
  }
  if (n == 0) {
    cudaErrChk(
        cudaMemsetAsync(d_out, 0, total * sizeof(cudaSolverType), stream));
    return;
  }
  const int grid = reduceGridSize(n);
  cudaSolverType* partials = d_out + BLAS_PARTIALS_OFFSET;
  switch (total) {
#define IPIC3D_BATCH_CASE(N)                                                   \
  case N:                                                                      \
    launchBatched<N>(w, V_base, stride, n, grid, partials, stream);            \
    break;
    IPIC3D_BATCH_CASE(2) IPIC3D_BATCH_CASE(3) IPIC3D_BATCH_CASE(4)
    IPIC3D_BATCH_CASE(5) IPIC3D_BATCH_CASE(6) IPIC3D_BATCH_CASE(7)
    IPIC3D_BATCH_CASE(8) IPIC3D_BATCH_CASE(9) IPIC3D_BATCH_CASE(10)
    IPIC3D_BATCH_CASE(11) IPIC3D_BATCH_CASE(12) IPIC3D_BATCH_CASE(13)
    IPIC3D_BATCH_CASE(14) IPIC3D_BATCH_CASE(15) IPIC3D_BATCH_CASE(16)
    IPIC3D_BATCH_CASE(17) IPIC3D_BATCH_CASE(18) IPIC3D_BATCH_CASE(19)
    IPIC3D_BATCH_CASE(20) IPIC3D_BATCH_CASE(21) IPIC3D_BATCH_CASE(22)
#undef IPIC3D_BATCH_CASE
  default:
    fprintf(stderr, "gpuBatchedDotNorm: unsupported batch %d\n", total);
    abort();
  }
  cudaErrChk(cudaGetLastError());
  k_reduceFinal<<<total, BLAS_BLOCK, 0, stream>>>(partials, grid, d_out);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  Phys2Solver / Solver2Phys CUDA kernels
// =========================================================================

/**
 * Pack 3 node-based fields into interleaved Krylov vector.
 * Thread per interior point: tid ∈ [0, (nx-2)*(ny-2)*(nz-2)).
 */
template <typename T>
__global__ void
k_phys2solver3(T* __restrict__ d_solver, const T* __restrict__ d_physX,
               const T* __restrict__ d_physY, const T* __restrict__ d_physZ,
               int nx, int ny, int nz) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= numInterior)
    return;

  int nz2 = nz - 2;
  int ny2 = ny - 2;
  int kk = tid % nz2;
  int jj = (tid / nz2) % ny2;
  int ii = tid / (nz2 * ny2);

  int i = ii + 1, j = jj + 1, k = kk + 1;
  int phys_idx = i * ny * nz + j * nz + k;
  int sol_idx = tid * 3;

  d_solver[sol_idx] = d_physX[phys_idx];
  d_solver[sol_idx + 1] = d_physY[phys_idx];
  d_solver[sol_idx + 2] = d_physZ[phys_idx];
}

/** Pack single scalar field into Krylov vector (Poisson). */
template <typename T>
__global__ void k_phys2solver1(T* __restrict__ d_solver,
                               const T* __restrict__ d_phys, int nx, int ny,
                               int nz) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= numInterior)
    return;

  int nz2 = nz - 2;
  int ny2 = ny - 2;
  int kk = tid % nz2;
  int jj = (tid / nz2) % ny2;
  int ii = tid / (nz2 * ny2);

  int i = ii + 1, j = jj + 1, k = kk + 1;
  int phys_idx = i * ny * nz + j * nz + k;

  d_solver[tid] = d_phys[phys_idx];
}

/** Unpack interleaved Krylov vector into 3 node-based fields. */
template <typename T>
__global__ void k_solver2phys3(T* __restrict__ d_physX, T* __restrict__ d_physY,
                               T* __restrict__ d_physZ,
                               const T* __restrict__ d_solver, int nx, int ny,
                               int nz) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= numInterior)
    return;

  int nz2 = nz - 2;
  int ny2 = ny - 2;
  int kk = tid % nz2;
  int jj = (tid / nz2) % ny2;
  int ii = tid / (nz2 * ny2);

  int i = ii + 1, j = jj + 1, k = kk + 1;
  int phys_idx = i * ny * nz + j * nz + k;
  int sol_idx = tid * 3;

  d_physX[phys_idx] = d_solver[sol_idx];
  d_physY[phys_idx] = d_solver[sol_idx + 1];
  d_physZ[phys_idx] = d_solver[sol_idx + 2];
}

/** Unpack Krylov vector into single scalar field (Poisson). */
template <typename T>
__global__ void k_solver2phys1(T* __restrict__ d_phys,
                               const T* __restrict__ d_solver, int nx, int ny,
                               int nz) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= numInterior)
    return;

  int nz2 = nz - 2;
  int ny2 = ny - 2;
  int kk = tid % nz2;
  int jj = (tid / nz2) % ny2;
  int ii = tid / (nz2 * ny2);

  int i = ii + 1, j = jj + 1, k = kk + 1;
  int phys_idx = i * ny * nz + j * nz + k;

  d_phys[phys_idx] = d_solver[tid];
}

// =========================================================================
//  Phys2Solver / Solver2Phys host wrappers
// =========================================================================

void gpuPhys2Solver3(cudaSolverType* d_solver, const cudaSolverType* d_physX,
                     const cudaSolverType* d_physY,
                     const cudaSolverType* d_physZ, int nx, int ny, int nz,
                     cudaStream_t stream) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  if (numInterior <= 0)
    return;
  int grid = (int)divCeil((size_t)numInterior, BLAS_BLOCK);
  k_phys2solver3<<<grid, BLAS_BLOCK, 0, stream>>>(d_solver, d_physX, d_physY,
                                                  d_physZ, nx, ny, nz);
  cudaErrChk(cudaGetLastError());
}

void gpuPhys2Solver1(cudaSolverType* d_solver, const cudaSolverType* d_phys,
                     int nx, int ny, int nz, cudaStream_t stream) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  if (numInterior <= 0)
    return;
  int grid = (int)divCeil((size_t)numInterior, BLAS_BLOCK);
  k_phys2solver1<<<grid, BLAS_BLOCK, 0, stream>>>(d_solver, d_phys, nx, ny, nz);
  cudaErrChk(cudaGetLastError());
}

void gpuSolver2Phys3(cudaSolverType* d_physX, cudaSolverType* d_physY,
                     cudaSolverType* d_physZ, const cudaSolverType* d_solver,
                     int nx, int ny, int nz, cudaStream_t stream) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  if (numInterior <= 0)
    return;
  int grid = (int)divCeil((size_t)numInterior, BLAS_BLOCK);
  k_solver2phys3<<<grid, BLAS_BLOCK, 0, stream>>>(d_physX, d_physY, d_physZ,
                                                  d_solver, nx, ny, nz);
  cudaErrChk(cudaGetLastError());
}

void gpuSolver2Phys1(cudaSolverType* d_phys, const cudaSolverType* d_solver,
                     int nx, int ny, int nz, cudaStream_t stream) {
  int numInterior = (nx - 2) * (ny - 2) * (nz - 2);
  if (numInterior <= 0)
    return;
  int grid = (int)divCeil((size_t)numInterior, BLAS_BLOCK);
  k_solver2phys1<<<grid, BLAS_BLOCK, 0, stream>>>(d_phys, d_solver, nx, ny, nz);
  cudaErrChk(cudaGetLastError());
}

// =========================================================================
//  Scratch buffer helpers
// =========================================================================

void gpuBlasAllocScratch(cudaSolverType** d_scratch) {
  cudaErrChk(cudaMalloc(d_scratch, BLAS_SCRATCH_DOUBLES * sizeof(cudaSolverType)));
}

void gpuBlasFreeScratch(cudaSolverType* d_scratch) {
  if (d_scratch)
    cudaFree(d_scratch);
}

#endif // GPU_SOLVER
