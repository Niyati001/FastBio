#pragma once

#include <cstdint>

#ifdef FASTBIO_ROCM
#include <hip/hip_runtime.h>
#define FB_WARP 64
#define FB_FULL_MASK 0xffffffffffffffffull
#define fb_shfl_down(v, d) __shfl_down(v, d)
#define fb_shfl(v, l) __shfl(v, l)
#define fb_ballot(p) __ballot(p)
#define fb_popc(x) __popcll(x)
#define fb_clz64(x) __clzll(x)
#define fbStream_t hipStream_t
#define fbGetLastError hipGetLastError
#define fbSuccess hipSuccess
#define fbGetErrorString hipGetErrorString
#else
#include <cuda_runtime.h>
#define FB_WARP 32
#define FB_FULL_MASK 0xffffffffu
#define fb_shfl_down(v, d) __shfl_down_sync(FB_FULL_MASK, v, d)
#define fb_shfl(v, l) __shfl_sync(FB_FULL_MASK, v, l)
#define fb_ballot(p) __ballot_sync(FB_FULL_MASK, p)
#define fb_popc(x) __popc(x)
#define fb_clz64(x) __clzll(x)
#define fbStream_t cudaStream_t
#define fbGetLastError cudaGetLastError
#define fbSuccess cudaSuccess
#define fbGetErrorString cudaGetErrorString
#endif

#define FB_HD __host__ __device__ __forceinline__
#define FB_D __device__ __forceinline__

#define FB_CHECK_LAUNCH()                                                         \
  do {                                                                            \
    auto _e = fbGetLastError();                                                   \
    TORCH_CHECK(_e == fbSuccess, "fastbio kernel launch: ", fbGetErrorString(_e)); \
  } while (0)

namespace fastbio {

constexpr uint64_t kEmpty = 0xffffffffffffffffull;

FB_HD uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}

FB_HD uint8_t encode_base(uint8_t c) {
  switch (c | 0x20) {
    case 'a': return 0;
    case 'c': return 1;
    case 'g': return 2;
    case 't': return 3;
    default: return 4;
  }
}

FB_HD uint64_t revcomp(uint64_t kmer, int k) {
  kmer = ~kmer;
  kmer = ((kmer >> 2) & 0x3333333333333333ull) | ((kmer & 0x3333333333333333ull) << 2);
  kmer = ((kmer >> 4) & 0x0f0f0f0f0f0f0f0full) | ((kmer & 0x0f0f0f0f0f0f0f0full) << 4);
  kmer = ((kmer >> 8) & 0x00ff00ff00ff00ffull) | ((kmer & 0x00ff00ff00ff00ffull) << 8);
  kmer = ((kmer >> 16) & 0x0000ffff0000ffffull) | ((kmer & 0x0000ffff0000ffffull) << 16);
  kmer = (kmer >> 32) | (kmer << 32);
  return kmer >> (64 - 2 * k);
}

FB_HD uint64_t canonical(uint64_t kmer, int k) {
  uint64_t rc = revcomp(kmer, k);
  return kmer < rc ? kmer : rc;
}

template <typename T>
FB_D T warp_reduce_max(T v) {
#pragma unroll
  for (int d = FB_WARP / 2; d > 0; d >>= 1) {
    T o = fb_shfl_down(v, d);
    v = v > o ? v : o;
  }
  return v;
}

}  // namespace fastbio
