// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include "project.h"
#include <iostream>

#define THREADS 32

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

  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}
