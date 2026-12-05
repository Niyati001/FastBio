#include <torch/extension.h>

std::vector<torch::Tensor> count_kmers_cuda(torch::Tensor reads, torch::Tensor lengths, int64_t k,
                                            int64_t min_count, double load_factor);
std::vector<torch::Tensor> debruijn_cuda(torch::Tensor kmers, int64_t k);
std::vector<torch::Tensor> unitigs_cuda(torch::Tensor src, torch::Tensor dst, int64_t n_nodes);
std::vector<torch::Tensor> banded_sw_cuda(torch::Tensor query, torch::Tensor qlen, torch::Tensor target,
                                          torch::Tensor tlen, int64_t match, int64_t mismatch, int64_t gap_open,
                                          int64_t gap_extend, int64_t band);

TORCH_LIBRARY(fastbio, m) {
  m.def("count_kmers(Tensor reads, Tensor lengths, int k, int min_count, float load_factor) -> Tensor[]");
  m.def("debruijn(Tensor kmers, int k) -> Tensor[]");
  m.def("unitigs(Tensor src, Tensor dst, int n_nodes) -> Tensor[]");
  m.def(
      "banded_sw(Tensor query, Tensor qlen, Tensor target, Tensor tlen, int match, int mismatch, int gap_open, "
      "int gap_extend, int band) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(fastbio, CUDA, m) {
  m.impl("count_kmers", &count_kmers_cuda);
  m.impl("debruijn", &debruijn_cuda);
  m.impl("unitigs", &unitigs_cuda);
  m.impl("banded_sw", &banded_sw_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "FastBio native genomics kernels";
}
