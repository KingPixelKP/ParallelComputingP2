
#include "project.h"
#include <cuda_runtime.h>
#include <iostream>

static __device__ __forceinline__ float residual(float x, float y) {
  return x + y;
}

__global__ void residual_forward_kernel(float *out, const float *a,
                                        const float *b, int N) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < N) {
    out[index] = residual(a[index], b[index]);
  }
}

__global__ void residual_forward_kernel_v2(float *out, const float *a,
                                           const float *b, int N) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < N) {
    float4 va = reinterpret_cast<const float4 *>(a)[index];
    float4 vb = reinterpret_cast<const float4 *>(b)[index];

    va.x = residual(va.x, vb.x);
    va.y = residual(va.y, vb.y);
    va.z = residual(va.z, vb.z);
    va.w = residual(va.w, vb.w);

    reinterpret_cast<float4 *>(out)[index] = va;
  }
}

void residual_forward(int version, float *d_out, const float *d_a,
                      const float *d_b, int N) {
  const int block = 256; // TODO: test with other values

  switch (version) {
  case 1: {
    const int grid = (N + block - 1) / block;
    residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
    break;
  }
  case 2: {
    if (N % 4 != 0) {
      std::cerr << "N must be a multiple of 4 for version 2" << std::endl;
      std::exit(1);
    }
    const int grid = (N / 4 + block - 1) / block;
    residual_forward_kernel_v2<<<grid, block>>>(d_out, d_a, d_b, N / 4);
    break;
  }

  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}
