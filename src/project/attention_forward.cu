// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include "project.h"
#include <cstddef>
#include <iostream>

#define MAX_T                                                                  \
  256 // must be >= the T used at launch; bump if you need a longer sequence

__global__ void attention_forward_kernel_v1(float *out, const float *q,
                                            const float *k, const float *v,
                                            int B, int T, int NH, int HS,
                                            float *scores_buffer) {
  int ii = blockIdx.x * blockDim.x + threadIdx.x;

  int C = NH * HS;
  float scale = 1.0f / std::sqrt(static_cast<float>(HS));

  int b = ii / (T * NH);
  int t = (ii / NH) % T;
  int h = ii % NH;

  float *scores =
      scores_buffer + (size_t)ii * T; // Cast to size_t to avoid overflows

  if (b < B && t < T && h < NH) {
    const float *qt = q + ((size_t)b * T + t) * C + (size_t)h * HS;

    float maxv = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
      const float *kt2 = k + ((size_t)b * T + t2) * C + (size_t)h * HS;
      float dot = 0.0f;
      for (int s = 0; s < HS; s++)
        dot += qt[s] * kt2[s];
      dot *= scale;
      scores[t2] = dot;
      if (dot > maxv)
        maxv = dot;
    }
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
      float e = std::exp(scores[t2] - maxv);
      scores[t2] = e;
      sum += e;
    }
    for (int t2 = 0; t2 <= t; t2++)
      scores[t2] /= sum;

    float *ot = out + ((size_t)b * T + t) * C + (size_t)h * HS;
    for (int s = 0; s < HS; s++)
      ot[s] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
      const float *vt2 = v + ((size_t)b * T + t2) * C + (size_t)h * HS;
      float w = scores[t2];
      for (int s = 0; s < HS; s++)
        ot[s] += w * vt2[s];
    }
  }
}

static constexpr int QB = 8; // words (queries) per block = warps per block

// Copied from softmax_forward.cu lazy to create headers
static __device__ __forceinline__ float warp_sum(float v) {
  for (int x = 16; x > 0; x /= 2)
    v += __shfl_xor_sync(0xffffffff, v, x);
  return v; // every lane returns the sum over all 32 lanes
}

__global__ void attention_forward_kernel_v2(float *out, const float *q,
                                            const float *k, const float *v,
                                            int B, int T, int NH, int HS, int in_stride) {
  int C = NH * HS;

  // which (sentence, head) 
  int bh = blockIdx.y;
  int b = bh / NH;
  int h = bh % NH;

  //  which word, which lane 
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int t = blockIdx.x * QB + warp; // this warp's word
  if (t >= T)
    return; // fine in v2: no __syncthreads (must go in v3!)

  // row 0 of this (b,h) in each tensor; word t2's slice is at + t2*C ----
  const float *qh = q + (size_t)b * T * in_stride + h * HS;
  const float *kh = k + (size_t)b * T * in_stride + h * HS;
  const float *vh = v + (size_t)b * T * in_stride + h * HS;
  float *oh = out + (size_t)b * T * C + h * HS;

  // this lane's 2 dims of the query (32 lanes × 2 = 64 = HS)
  float q0 = qh[(size_t)t * in_stride + lane];
  float q1 = qh[(size_t)t * in_stride + lane + 32];

  float scale = 1.0f / sqrtf((float)HS);
  float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

  for (int t2 = 0; t2 <= t; t2++) { // causal: words 0..t
    float partial = q0 * kh[(size_t)t2 * in_stride + lane] + q1 * kh[(size_t)t2 * in_stride + lane + 32];
    float s = warp_sum(partial) * scale;

    float m_new = fmaxf(m, s);
    float corr = expf(m - m_new);
    float exp_s = expf(s - m_new);
    l = l * corr + exp_s;
    acc0 = acc0 * corr + exp_s * vh[(size_t)t2 * in_stride + lane];
    acc1 = acc1 * corr + exp_s * vh[(size_t)t2 * in_stride + lane + 32];
    m = m_new;
  }

  oh[(size_t)t * C + lane] = acc0 / l;
  oh[(size_t)t * C + lane + 32] = acc1 / l;
}

void attention_forward(int version, float *d_out, const float *d_q,
                       const float *d_k, const float *d_v, int B, int T, int NH,
                       int HS) {
  if (T > MAX_T) {
    std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
              << ", bump MAX_T in attention_forward.cu" << std::endl;
    std::exit(1);
  }
  int total = B * NH * T; // FIXME: Consider casting and using size_t
  int block = 128;        // TODO: test with other values
  int grid = (total + block - 1) / block;

  size_t now_len = (size_t)B * NH * T * T; // The cast here is to stop overflows

  switch (version) {
  case 1: { // NOTE: On 1 d_scores_buffer is never freed on the "last" call why?
            // because its better than doing a ton of frees and leaking one
            // buffer isn't as bad as being obligated to do sync work by the
            // free. Though it is reused if no new one is needed.

    // WARNING: Careful in phase 2 this buffer will collide in two different
    // function calls
    static float *d_scores_buffer = nullptr;
    static size_t scores_len = 0;

    if (scores_len <
        now_len) { // A call was done and the prev buffer is too small to hold
                   // (either first call or bigger calls)
      CUDA_CHECK(
          cudaFree(d_scores_buffer)); // Freeing a nullptr is a noop and freeing
                                      // a pointer is ever only done once
      scores_len = now_len;
      CUDA_CHECK(cudaMalloc(&d_scores_buffer, now_len * sizeof(float)));
    }
    attention_forward_kernel_v1<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH,
                                                 HS, d_scores_buffer);
    break;
  }
  case 2: {
    if (HS != 64 || T % QB != 0) {
      std::cerr << "v2 needs HS == 64 and T % QB == 0" << std::endl;
      std::exit(1);
    }
    dim3 grid(T / QB, B * NH);
    attention_forward_kernel_v2<<<grid, QB * 32>>>(d_out, d_q, d_k, d_v, B, T,
                                                   NH, HS, NH * HS);
    break;
  }
  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }

  CUDA_CHECK(cudaGetLastError());
}



void attention_forward_qkv(int version, float *d_out, const float *d_qkv, int B, int T, int NH,
                          int HS) {
  if (T > MAX_T) {
    std::cerr << "attention_forward_qkv: T=" << T << " exceeds MAX_T=" << MAX_T
              << ", bump MAX_T in attention_forward.cu" << std::endl;
    std::exit(1);
  }

  switch (version) {
  case 2: {
    if (HS != 64 || T % QB != 0) {
      std::cerr << "v2 needs HS == 64 and T % QB == 0" << std::endl;
      std::exit(1);
    }
    int C = NH * HS;
    dim3 grid(T / QB, B * NH);
    attention_forward_kernel_v2<<<grid, QB * 32>>>(
        d_out, d_qkv, d_qkv + C, d_qkv + 2 * C, B, T, NH, HS, 3 * C);
    break;
  }
  default:
    std::cerr << "Unknown version number " << version << std::endl;
    std::exit(1);
  }

  CUDA_CHECK(cudaGetLastError());
}
