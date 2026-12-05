#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "fastbio/compat.h"
#include "fastbio/hash_table.cuh"

namespace fastbio {

__global__ void count_kmers_kernel(const uint8_t* __restrict__ reads, const int32_t* __restrict__ lengths,
                                   int64_t n_reads, int64_t max_len, int k, KmerTable table) {
  const int64_t read = blockIdx.x;
  if (read >= n_reads) return;
  const uint8_t* seq = reads + read * max_len;
  const int len = lengths[read];
  const uint64_t mask = (k == 32) ? ~0ull : ((1ull << (2 * k)) - 1);

  for (int start = threadIdx.x; start + k <= len; start += blockDim.x) {
    uint64_t kmer = 0;
    bool ok = true;
#pragma unroll 4
    for (int i = 0; i < k; ++i) {
      uint8_t b = encode_base(seq[start + i]);
      if (b > 3) { ok = false; break; }
      kmer = ((kmer << 2) | b) & mask;
    }
    if (ok) table.insert(canonical(kmer, k));
  }
}

__global__ void compact_kernel(const unsigned long long* __restrict__ keys, const uint32_t* __restrict__ counts,
                               int64_t capacity, uint32_t min_count, int64_t* __restrict__ out_keys,
                               int32_t* __restrict__ out_counts, unsigned long long* __restrict__ n_out) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= capacity) return;
  unsigned long long key = keys[i];
  uint32_t c = counts[i];
  bool keep = key != kEmpty && c >= min_count;
  unsigned long long pos = 0;
#ifdef FASTBIO_ROCM
  if (keep) pos = atomicAdd(n_out, 1ull);
#else
  unsigned m = __ballot_sync(FB_FULL_MASK, keep);
  int lane = threadIdx.x & (FB_WARP - 1);
  unsigned long long base = 0;
  if (lane == 0 && m) base = atomicAdd(n_out, (unsigned long long)__popc(m));
  base = __shfl_sync(FB_FULL_MASK, base, 0);
  pos = base + __popc(m & ((1u << lane) - 1));
#endif
  if (keep) {
    out_keys[pos] = (int64_t)key;
    out_counts[pos] = (int32_t)c;
  }
}

__global__ void edges_kernel(const int64_t* __restrict__ kmers, int64_t n, int k, KmerTable nodes,
                             int64_t* __restrict__ src, int64_t* __restrict__ dst) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t km = (uint64_t)kmers[i];
  const uint64_t m1 = (1ull << (2 * (k - 1))) - 1;
  uint64_t pre = km >> 2;
  uint64_t suf = km & m1;
  uint64_t rc = revcomp(km, k);
  uint64_t rpre = rc >> 2;
  uint64_t rsuf = rc & m1;
  src[2 * i] = (int64_t)nodes.insert(pre, 0);
  dst[2 * i] = (int64_t)nodes.insert(suf, 0);
  src[2 * i + 1] = (int64_t)nodes.insert(rpre, 0);
  dst[2 * i + 1] = (int64_t)nodes.insert(rsuf, 0);
}

__global__ void degree_kernel(const int64_t* __restrict__ src, const int64_t* __restrict__ dst, int64_t n_edges,
                              int32_t* __restrict__ out_deg, int32_t* __restrict__ in_deg,
                              int64_t* __restrict__ succ, int64_t* __restrict__ pred) {
  int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (e >= n_edges) return;
  int64_t s = src[e], d = dst[e];
  atomicAdd(&out_deg[s], 1);
  atomicAdd(&in_deg[d], 1);
  succ[s] = d;
  pred[d] = s;
}

__global__ void init_chain_kernel(const int32_t* __restrict__ out_deg, const int32_t* __restrict__ in_deg,
                                  const int64_t* __restrict__ succ, int64_t n, int64_t* __restrict__ next,
                                  int64_t* __restrict__ rank) {
  int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (v >= n) return;
  bool linear = out_deg[v] == 1;
  int64_t s = linear ? succ[v] : -1;
  if (s >= 0 && in_deg[s] != 1) s = -1;
  next[v] = s;
  rank[v] = s >= 0 ? 1 : 0;
}

__global__ void jump_kernel(const int64_t* __restrict__ next_in, const int64_t* __restrict__ rank_in, int64_t n,
                            int64_t* __restrict__ next_out, int64_t* __restrict__ rank_out,
                            int* __restrict__ changed) {
  int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (v >= n) return;
  int64_t nx = next_in[v];
  if (nx >= 0) {
    int64_t nn = next_in[nx];
    rank_out[v] = rank_in[v] + rank_in[nx];
    next_out[v] = nn >= 0 ? nn : nx;
    if (nn >= 0) *changed = 1;
  } else {
    rank_out[v] = rank_in[v];
    next_out[v] = nx;
  }
}

}  // namespace fastbio

using namespace fastbio;

static inline int64_t pow2_capacity(int64_t want) {
  int64_t c = 1;
  while (c < want) c <<= 1;
  return c;
}

std::vector<torch::Tensor> count_kmers_cuda(torch::Tensor reads, torch::Tensor lengths, int64_t k,
                                            int64_t min_count, double load_factor) {
  TORCH_CHECK(reads.is_cuda() && reads.dtype() == torch::kUInt8, "reads must be uint8 on GPU");
  TORCH_CHECK(k >= 3 && k <= 31, "k must be in [3, 31]");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t n = reads.size(0), L = reads.size(1);
  const int64_t est = std::max<int64_t>(1024, (int64_t)(lengths.sum().item<int64_t>() / load_factor));
  const int64_t cap = pow2_capacity(est);

  auto opts = reads.options();
  auto keys = torch::full({cap}, -1, opts.dtype(torch::kInt64));
  auto counts = torch::zeros({cap}, opts.dtype(torch::kInt32));
  KmerTable t{reinterpret_cast<unsigned long long*>(keys.data_ptr<int64_t>()),
              reinterpret_cast<uint32_t*>(counts.data_ptr<int32_t>()), (uint64_t)(cap - 1)};

  count_kmers_kernel<<<n, 256, 0, stream>>>(reads.data_ptr<uint8_t>(), lengths.data_ptr<int32_t>(), n, L, (int)k, t);
  FB_CHECK_LAUNCH();

  auto out_keys = torch::empty({cap}, opts.dtype(torch::kInt64));
  auto out_counts = torch::empty({cap}, opts.dtype(torch::kInt32));
  auto n_out = torch::zeros({1}, opts.dtype(torch::kInt64));
  compact_kernel<<<(cap + 255) / 256, 256, 0, stream>>>(
      t.keys, t.counts, cap, (uint32_t)min_count, out_keys.data_ptr<int64_t>(), out_counts.data_ptr<int32_t>(),
      reinterpret_cast<unsigned long long*>(n_out.data_ptr<int64_t>()));
  FB_CHECK_LAUNCH();
  const int64_t m = n_out.item<int64_t>();
  return {out_keys.narrow(0, 0, m), out_counts.narrow(0, 0, m)};
}

std::vector<torch::Tensor> debruijn_cuda(torch::Tensor kmers, int64_t k) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t n = kmers.size(0);
  const int64_t cap = pow2_capacity(std::max<int64_t>(1024, 4 * n));
  auto opts = kmers.options();
  auto node_keys = torch::full({cap}, -1, opts.dtype(torch::kInt64));
  auto node_cnt = torch::zeros({cap}, opts.dtype(torch::kInt32));
  KmerTable nodes{reinterpret_cast<unsigned long long*>(node_keys.data_ptr<int64_t>()),
                  reinterpret_cast<uint32_t*>(node_cnt.data_ptr<int32_t>()), (uint64_t)(cap - 1)};
  auto src = torch::empty({2 * n}, opts.dtype(torch::kInt64));
  auto dst = torch::empty({2 * n}, opts.dtype(torch::kInt64));
  edges_kernel<<<(n + 255) / 256, 256, 0, stream>>>(kmers.data_ptr<int64_t>(), n, (int)k, nodes,
                                                     src.data_ptr<int64_t>(), dst.data_ptr<int64_t>());
  FB_CHECK_LAUNCH();

  auto valid = node_keys.ne(-1);
  auto remap = torch::cumsum(valid.to(torch::kInt64), 0) - 1;
  auto node_ids = node_keys.masked_select(valid);
  src = remap.index_select(0, src);
  dst = remap.index_select(0, dst);
  auto e = torch::stack({src, dst});
  e = std::get<0>(torch::unique_dim(e, 1));
  return {node_ids, e[0].contiguous(), e[1].contiguous()};
}

std::vector<torch::Tensor> unitigs_cuda(torch::Tensor src, torch::Tensor dst, int64_t n_nodes) {
  auto stream = at::cuda::getCurrentCUDAStream();
  auto opts = src.options();
  const int64_t ne = src.size(0);
  auto out_deg = torch::zeros({n_nodes}, opts.dtype(torch::kInt32));
  auto in_deg = torch::zeros({n_nodes}, opts.dtype(torch::kInt32));
  auto succ = torch::full({n_nodes}, -1, opts.dtype(torch::kInt64));
  auto pred = torch::full({n_nodes}, -1, opts.dtype(torch::kInt64));
  degree_kernel<<<(ne + 255) / 256, 256, 0, stream>>>(src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(), ne,
                                                       out_deg.data_ptr<int32_t>(), in_deg.data_ptr<int32_t>(),
                                                       succ.data_ptr<int64_t>(), pred.data_ptr<int64_t>());
  FB_CHECK_LAUNCH();

  auto next_a = torch::empty({n_nodes}, opts.dtype(torch::kInt64));
  auto rank_a = torch::empty({n_nodes}, opts.dtype(torch::kInt64));
  auto next_b = torch::empty_like(next_a);
  auto rank_b = torch::empty_like(rank_a);
  const int blocks = (int)((n_nodes + 255) / 256);
  init_chain_kernel<<<blocks, 256, 0, stream>>>(out_deg.data_ptr<int32_t>(), in_deg.data_ptr<int32_t>(),
                                                 succ.data_ptr<int64_t>(), n_nodes, next_a.data_ptr<int64_t>(),
                                                 rank_a.data_ptr<int64_t>());
  FB_CHECK_LAUNCH();

  auto changed = torch::zeros({1}, opts.dtype(torch::kInt32));
  for (int it = 0; it < 64; ++it) {
    changed.zero_();
    jump_kernel<<<blocks, 256, 0, stream>>>(next_a.data_ptr<int64_t>(), rank_a.data_ptr<int64_t>(), n_nodes,
                                             next_b.data_ptr<int64_t>(), rank_b.data_ptr<int64_t>(),
                                             changed.data_ptr<int>());
    FB_CHECK_LAUNCH();
    std::swap(next_a, next_b);
    std::swap(rank_a, rank_b);
    if (changed.item<int>() == 0) break;
  }
  auto tail = torch::where(next_a.ge(0), next_a, torch::arange(n_nodes, opts.dtype(torch::kInt64)));
  return {tail, rank_a, in_deg, out_deg};
}
