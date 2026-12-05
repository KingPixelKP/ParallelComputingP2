
#include "project.h"
#include <cuda_runtime.h>
#include <iostream>

constexpr float sqrt_2_over_pi = 0.7978845608028654f;

static __device__ __forceinline__ float gelu(float x) {
  return 0.5f * x *
         (1.0f + std::tanh(sqrt_2_over_pi * (x + (0.044715f * x * x * x))));
}

__global__ static void gelu_forward_kernel(float *out, const float *inp,
                                           int N) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < N) {
    float x = inp[index];
    out[index] = gelu(x);
  }
}

__global__ static void gelu_forward_kernel_v2(float *out, const float *inp,
                                              int N4) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index < N4) {
    float4 v = reinterpret_cast<const float4 *>(inp)[index];
    v.x = gelu(v.x);
    v.y = gelu(v.y);
    v.z = gelu(v.z);
    v.w = gelu(v.w);
    reinterpret_cast<float4 *>(out)[index] = v;
  }
}

void gelu_forward(const int version, float *d_out, const float *d_inp,
                  const int N) {

  const int block = 256; // TODO: test with other values

  switch (version) {
  case 1: {
    const int grid = (N + block - 1) / block;
    gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
  } break;
  case 2: {
    if (N % 4 != 0) {
      std::cerr << "N must be a multiple of 4 for version 2" << std::endl;
      std::exit(1);
    }
    const int grid = (N / 4 + block - 1) / block;
    gelu_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, N / 4);
  } break;
  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}
