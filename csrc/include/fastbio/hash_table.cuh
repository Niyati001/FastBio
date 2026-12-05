#pragma once

#include "fastbio/compat.h"

namespace fastbio {

struct KmerTable {
  unsigned long long* keys;
  uint32_t* counts;
  uint64_t capacity_mask;

  FB_D uint64_t insert(uint64_t key, uint32_t add = 1) {
    uint64_t slot = mix64(key) & capacity_mask;
    while (true) {
      unsigned long long prev = atomicCAS(&keys[slot], (unsigned long long)kEmpty, (unsigned long long)key);
      if (prev == kEmpty || prev == key) {
        atomicAdd(&counts[slot], add);
        return slot;
      }
      slot = (slot + 1) & capacity_mask;
    }
  }

  FB_D int64_t find(uint64_t key) const {
    uint64_t slot = mix64(key) & capacity_mask;
    while (true) {
      unsigned long long k = keys[slot];
      if (k == key) return (int64_t)slot;
      if (k == kEmpty) return -1;
      slot = (slot + 1) & capacity_mask;
    }
  }
};

}  // namespace fastbio
