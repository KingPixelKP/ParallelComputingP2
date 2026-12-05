// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.

#include "project.h"
#include <iostream>

static constexpr auto THREADS = 32;
static constexpr auto WARP_SIZE = 32;
static constexpr auto ROWS_PER_BLOCK = 4;

__global__ void layernorm_forward_kernel(float *out, const float *inp,
                                         const float *weight, const float *bias,
                                         int rows, int C, float eps) {
  int ii = blockIdx.x * blockDim.x + threadIdx.x;

  if (ii < rows) {
    const float *x = inp + static_cast<size_t>(ii) * C;
    float *y = out + static_cast<size_t>(ii) * C;
    float mean = 0.0f;
    for (int c = 0; c < C; c++)
      mean += x[c];
    mean /= C;
    float var = 0.0f;
    for (int c = 0; c < C; c++) {
      float d = x[c] - mean;
      var += d * d;
    }
    var /= C;
    float rstd = 1.0f / std::sqrt(var + eps);
    for (int c = 0; c < C; c++) {
      y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
  }
}

// Copied from softmax_forward.cu lazy to create headers
static __device__ __forceinline__ float warp_sum(float v) {
  for (int x = 16; x > 0; x /= 2)
    v += __shfl_xor_sync(0xffffffff, v, x);
  return v; // every lane returns the sum over all 32 lanes
}

//NOTE: This is basically the same as softmax_forward_kernel_v5, but with more inputs. 
__global__ void layernorm_forward_kernel_v2(float *out, const float *inp,
                                            const float *weight,
                                            const float *bias, int rows, int C,
                                            float eps) {
  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;
  int row = blockIdx.x * ROWS_PER_BLOCK + warp_id;
  if (row >= rows)
    return;

  const float4 *x =
      reinterpret_cast<const float4 *>(inp + static_cast<size_t>(row) * C);
  float4 *y = reinterpret_cast<float4 *>(out + static_cast<size_t>(row) * C);

  const float4 *w = reinterpret_cast<const float4 *>(weight);
  const float4 *b = reinterpret_cast<const float4 *>(bias);

  float mean = 0.0f;
  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    mean += v.x + v.y + v.z + v.w;
  }
  mean = warp_sum(mean);
  mean /= C;

  float var = 0.0f;
  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    float4 d;
    d.x = v.x - mean;
    d.y = v.y - mean;
    d.z = v.z - mean;
    d.w = v.w - mean;
    var += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
  }
  var = warp_sum(var);
  var /= C;

  float rstd = 1.0f / std::sqrt(var + eps);

  for (int i = lane_id; i < C / 4; i += WARP_SIZE) {
    float4 v = x[i];
    float4 wv = w[i];
    float4 bv = b[i];
    float4 d;
    d.x = (v.x - mean) * rstd * wv.x + bv.x;
    d.y = (v.y - mean) * rstd * wv.y + bv.y;
    d.z = (v.z - mean) * rstd * wv.z + bv.z;
    d.w = (v.w - mean) * rstd * wv.w + bv.w;
    y[i] = d;
  }
}

void layernorm_forward(int version, float *d_out, const float *d_inp,
                       const float *d_weight, const float *d_bias, int rows,
                       int C, float eps) {
  switch (version) {
  case 1: {
    int block = 128;
    int grid = (rows + block - 1) / block;
    layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias,
                                              rows, C, eps);
    break;
  }
  case 2: {
    if (C % 4 != 0) {
      std::cerr << "C must be a multiple of 4 for version 2" << std::endl;
      std::exit(1);
    }
    int block = THREADS * ROWS_PER_BLOCK;
    int grid = (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    layernorm_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, d_weight, d_bias,
                                                 rows, C, eps);
    break;
  }

  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }
  CUDA_CHECK(cudaGetLastError());
}
