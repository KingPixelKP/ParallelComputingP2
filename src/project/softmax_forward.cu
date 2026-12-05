// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include "project.h"
#include <iostream>

#define THREADS 32
static constexpr auto WARP_SIZE = 32;
static constexpr auto ROWS_PER_BLOCK = 4;

__global__ void softmax_forward_kernel_v1(float *out, const float *inp,
                                          int rows, int C) {
  int ii = blockIdx.x * blockDim.x + threadIdx.x;

  if (ii < rows) {
    const float *x = inp + static_cast<size_t>(ii) * C;
    float *y = out + static_cast<size_t>(ii) * C;
    float maxv = x[0];
    for (int c = 1; c < C; c++)
      if (x[c] > maxv)
        maxv = x[c];
    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
      float e = std::exp(x[c] - maxv);
      y[c] = e;
      sum += e;
    }
    for (int c = 0; c < C; c++)
      y[c] /= sum;
  }
}

/**
 * V2 is better for two main reasons:
 *
 * Bottlenecks:
 *  First: V1's threads access indexes that are C * sizeof float bytes away from
 * eachother GPUs prefer to fetch near memory for near threads Second: V1 does
 * not parallelize reductions
 *
 * Fixes:
 * First: Use block per row instead of thread per row, now each thread accesses
 * close indexes one float apart. Second: Use Tree based reduction much like
 * BSP's
 */
__global__ void softmax_forward_kernel_v2(float *out, const float *inp,
                                          int rows, int C) {

  __shared__ float shared_buffer[THREADS];

  int row = blockIdx.x;
  int tid = threadIdx.x;

  const float *x = inp + static_cast<size_t>(row) * C;
  float *y = out + static_cast<size_t>(row) * C;

  // Finding max
  float maxv = -INFINITY;

  for (int c = tid; c < C; c += blockDim.x) {
    maxv = fmaxf(maxv, x[c]);
  }

  shared_buffer[tid] = maxv;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s /= 2) {
    if (tid < s) {
      shared_buffer[tid] = fmaxf(shared_buffer[tid], shared_buffer[tid + s]);
    }
    __syncthreads();
  }

  float row_max = shared_buffer[0];
  __syncthreads();

  // Summing
  float sum = 0.0f;

  for (int c = tid; c < C; c += blockDim.x) {
    float e = std::exp(x[c] - row_max);
    y[c] = e;
    sum += e;
  }

  shared_buffer[tid] = sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s /= 2) {
    if (tid < s) {
      shared_buffer[tid] += shared_buffer[tid + s];
    }
    __syncthreads();
  }

  float row_sum = shared_buffer[0];
  __syncthreads();

  for (int c = tid; c < C; c += blockDim.x) {
    y[c] /= row_sum;
  }
}

static __device__ __forceinline__ float warp_max(float v) {
  for (int x = 16; x > 0; x /= 2)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, x));
  return v; // every lane returns the max over all 32 lanes
}

static __device__ __forceinline__ float warp_sum(float v) {
  for (int x = 16; x > 0; x /= 2)
    v += __shfl_xor_sync(0xffffffff, v, x);
  return v; // every lane returns the sum over all 32 lanes
}

// Warps
__global__ void softmax_forward_kernel_v3(float *out, const float *inp,
                                          int rows, int C) {
  int row = blockIdx.x;
  int tid = threadIdx.x;

  const float *x = inp + static_cast<size_t>(row) * C;
  float *y = out + static_cast<size_t>(row) * C;

  float maxv = -INFINITY;
  for (int i = tid; i < C; i += WARP_SIZE)
    maxv = fmaxf(maxv, x[i]);

  maxv = warp_max(maxv);

  float sum = 0.0f;

  for (int i = tid; i < C; i += WARP_SIZE) {
    float e = std::exp(x[i] - maxv);
    sum += e;
    y[i] = e;
  }

  sum = warp_sum(sum);

  for (int i = tid; i < C; i += WARP_SIZE) {
    y[i] /= sum;
  }
}

// Warps + float4
__global__ void softmax_forward_kernel_v4(float *out, const float *inp,
                                          int rows, int C) {
  int row = blockIdx.x;
  int tid = threadIdx.x;

  const float4 *x =
      reinterpret_cast<const float4 *>(inp + static_cast<size_t>(row) * C);
  float4 *y = reinterpret_cast<float4 *>(out + static_cast<size_t>(row) * C);

  float maxv = -INFINITY;

  for (int i = tid; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    maxv = fmaxf(maxv, v.x);
    maxv = fmaxf(maxv, v.y);
    maxv = fmaxf(maxv, v.z);
    maxv = fmaxf(maxv, v.w);
  }

  maxv = warp_max(maxv);

  float sum = 0.0f;

  for (int i = tid; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    float4 e;
    e.x = std::exp(v.x - maxv);
    e.y = std::exp(v.y - maxv);
    e.z = std::exp(v.z - maxv);
    e.w = std::exp(v.w - maxv);
    sum += e.x + e.y + e.z + e.w;
    y[i] = e;
  }

  sum = warp_sum(sum);

  for (int i = tid; i < C / 4; i += WARP_SIZE) {
    float4 e = y[i];
    e.x /= sum;
    e.y /= sum;
    e.z /= sum;
    e.w /= sum;
    y[i] = e;
  }
}

// Warps + float4 + occupancy
__global__ void softmax_forward_kernel_v5(float *out, const float *inp,
                                          int rows, int C) {
  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;
  int row = blockIdx.x * ROWS_PER_BLOCK + warp_id;
  if (row >= rows) return;

  const float4 *x =
      reinterpret_cast<const float4 *>(inp + static_cast<size_t>(row) * C);
  float4 *y = reinterpret_cast<float4 *>(out + static_cast<size_t>(row) * C);

  float maxv = -INFINITY;

  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    maxv = fmaxf(maxv, v.x);
    maxv = fmaxf(maxv, v.y);
    maxv = fmaxf(maxv, v.z);
    maxv = fmaxf(maxv, v.w);
  }

  maxv = warp_max(maxv);

  float sum = 0.0f;

  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    float4 e;
    e.x = std::exp(v.x - maxv);
    e.y = std::exp(v.y - maxv);
    e.z = std::exp(v.z - maxv);
    e.w = std::exp(v.w - maxv);
    sum += e.x + e.y + e.z + e.w;
    y[i] = e;
  }

  sum = warp_sum(sum);

  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 e = y[i];
    e.x /= sum;
    e.y /= sum;
    e.z /= sum;
    e.w /= sum;
    y[i] = e;
  }
}

void softmax_forward(int version, float *d_out, const float *d_inp, int rows,
                     int C) {
  switch (version) {
  case 1: {
    int block = 128;
    int grid = (rows + block - 1) / block;
    softmax_forward_kernel_v1<<<grid, block>>>(d_out, d_inp, rows, C);
    break;
  }
  case 2: {
    int block = THREADS;
    int grid = rows;
    softmax_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, rows, C);
    break;
  }
  case 3: {
    int block = THREADS;
    int grid = rows;
    softmax_forward_kernel_v3<<<grid, block>>>(d_out, d_inp, rows, C);
    break;
  }
  case 4: {
    if (C % 4 != 0) {
      std::cerr << "C must be a multiple of 4 for version 4" << std::endl;
      std::exit(1);
    }
    int block = THREADS;
    int grid = rows;
    softmax_forward_kernel_v4<<<grid, block>>>(d_out, d_inp, rows, C);
    break;
  }
  case 5: {
    if (C % 4 != 0) {
      std::cerr << "C must be a multiple of 4 for version 5" << std::endl;
      std::exit(1);
    }
    int block = THREADS * ROWS_PER_BLOCK;
    int grid = (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    softmax_forward_kernel_v5<<<grid, block>>>(d_out, d_inp, rows, C);
    break;
  }
  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}
