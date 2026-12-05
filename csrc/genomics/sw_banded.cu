#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "fastbio/compat.h"

namespace fastbio {

constexpr int kNegInf = -(1 << 28);

struct SWParams {
  int match;
  int mismatch;
  int gap_open;
  int gap_extend;
  int band;
};

template <int RING>
__global__ void banded_sw_kernel(const uint8_t* __restrict__ query, const int32_t* __restrict__ qlen,
                                 const uint8_t* __restrict__ target, const int32_t* __restrict__ tlen,
                                 int64_t q_stride, int64_t t_stride, SWParams p, int32_t* __restrict__ out_score,
                                 int32_t* __restrict__ out_qend, int32_t* __restrict__ out_tend) {
  __shared__ int H[3][RING];
  __shared__ int E[2][RING];
  __shared__ int F[2][RING];
  __shared__ uint8_t qs[2048];
  __shared__ int red_s[FB_WARP];
  __shared__ int red_i[FB_WARP];
  __shared__ int red_j[FB_WARP];

  const int pair = blockIdx.x;
  const int M = qlen[pair];
  const int N = tlen[pair];
  const uint8_t* q = query + pair * q_stride;
  const uint8_t* t = target + pair * t_stride;

  for (int i = threadIdx.x; i < M && i < 2048; i += blockDim.x) qs[i] = encode_base(q[i]);
  for (int i = threadIdx.x; i < RING; i += blockDim.x) {
    H[0][i] = H[1][i] = H[2][i] = 0;
    E[0][i] = E[1][i] = kNegInf;
    F[0][i] = F[1][i] = kNegInf;
  }
  __syncthreads();

  int best = 0, best_i = -1, best_j = -1;
  int cur = 2, p1 = 1, p2 = 0, ce = 1, pe = 0;

  for (int d = 2; d <= M + N; ++d) {
    int ilo = max(1, max(d - N, (d - p.band + 1) / 2));
    int ihi = min(M, min(d - 1, (d + p.band) / 2));
    int i = ilo + threadIdx.x;
    if (i <= ihi) {
      int j = d - i;
      int slot = i & (RING - 1);
      int up = (i - 1) & (RING - 1);
      int e = max(H[p1][up] - p.gap_open, E[pe][up] - p.gap_extend);
      int f = max(H[p1][slot] - p.gap_open, F[pe][slot] - p.gap_extend);
      uint8_t a = qs[i - 1];
      uint8_t b = encode_base(t[j - 1]);
      int s = (a == b && a < 4) ? p.match : -p.mismatch;
      int h = max(0, max(H[p2][up] + s, max(e, f)));
      H[cur][slot] = h;
      E[ce][slot] = e;
      F[ce][slot] = f;
      if (h > best) {
        best = h;
        best_i = i;
        best_j = j;
      }
    }
    __syncthreads();
    int lo_next = max(1, max(d + 1 - N, (d + 1 - p.band + 1) / 2));
    int tmp = p2;
    p2 = p1;
    p1 = cur;
    cur = tmp;
    ce ^= 1;
    pe ^= 1;
    for (int k = threadIdx.x; k < RING; k += blockDim.x) {
      int ii = ((k - ilo) & (RING - 1)) + ilo;
      if (ii < lo_next - 1 || ii > ihi + 1) {
        H[cur][k] = 0;
        E[ce][k] = kNegInf;
        F[ce][k] = kNegInf;
      }
    }
    __syncthreads();
  }

  const int lane = threadIdx.x & (FB_WARP - 1);
  const int warp = threadIdx.x / FB_WARP;
#pragma unroll
  for (int o = FB_WARP / 2; o > 0; o >>= 1) {
    int ob = fb_shfl_down(best, o);
    int oi = fb_shfl_down(best_i, o);
    int oj = fb_shfl_down(best_j, o);
    if (ob > best) {
      best = ob;
      best_i = oi;
      best_j = oj;
    }
  }
  if (lane == 0) {
    red_s[warp] = best;
    red_i[warp] = best_i;
    red_j[warp] = best_j;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nw = (blockDim.x + FB_WARP - 1) / FB_WARP;
    int bs = red_s[0], bi = red_i[0], bj = red_j[0];
    for (int w = 1; w < nw; ++w)
      if (red_s[w] > bs) {
        bs = red_s[w];
        bi = red_i[w];
        bj = red_j[w];
      }
    out_score[pair] = bs;
    out_qend[pair] = bi;
    out_tend[pair] = bj;
  }
}

}  // namespace fastbio

using namespace fastbio;

std::vector<torch::Tensor> banded_sw_cuda(torch::Tensor query, torch::Tensor qlen, torch::Tensor target,
                                          torch::Tensor tlen, int64_t match, int64_t mismatch, int64_t gap_open,
                                          int64_t gap_extend, int64_t band) {
  TORCH_CHECK(query.is_cuda() && target.is_cuda(), "inputs must be on GPU");
  TORCH_CHECK(query.size(1) <= 2048, "query length > 2048 not supported by banded kernel");
  TORCH_CHECK(band >= 8 && band <= 1024, "band must be in [8, 1024]");
  const int64_t n = query.size(0);
  auto opts = qlen.options();
  auto score = torch::empty({n}, opts);
  auto qend = torch::empty({n}, opts);
  auto tend = torch::empty({n}, opts);
  SWParams p{(int)match, (int)mismatch, (int)gap_open, (int)gap_extend, (int)band};
  auto stream = at::cuda::getCurrentCUDAStream();
  int threads = std::min<int64_t>(1024, ((band / 2 + 1 + FB_WARP - 1) / FB_WARP) * FB_WARP);

#define LAUNCH(R)                                                                                               \
  banded_sw_kernel<R><<<n, threads, 0, stream>>>(query.data_ptr<uint8_t>(), qlen.data_ptr<int32_t>(),          \
                                                  target.data_ptr<uint8_t>(), tlen.data_ptr<int32_t>(),        \
                                                  query.stride(0), target.stride(0), p, score.data_ptr<int32_t>(), \
                                                  qend.data_ptr<int32_t>(), tend.data_ptr<int32_t>())
  if (band <= 126)
    LAUNCH(128);
  else if (band <= 510)
    LAUNCH(512);
  else
    LAUNCH(2048);
#undef LAUNCH
  FB_CHECK_LAUNCH();
  return {score, qend, tend};
}
