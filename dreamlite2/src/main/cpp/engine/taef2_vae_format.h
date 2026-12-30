#pragma once

#include <cstdint>

namespace dl2 {

// ASFT format for TAEF2 Tiny VAE (32-ch latents, 8x spatial scale, FP16 weights)
// Compatible with ASFTFVAE container from evankuo/ASFT.
constexpr uint32_t kVaeMaxTensors = 512;

#pragma pack(push, 1)
struct VaeTensorEntry {
    char     name[96];
    uint32_t dtype;    // 0 = fp32, 1 = fp16
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;   // relative to file start, 64-byte aligned
    uint64_t nbytes;
};

struct VaeFileHeader {
    char     magic[8];     // "ASFTFVAE"
    uint32_t version;      // 1
    uint32_t num_tensors;
    uint32_t ch;           // 64 for TAEF2
    uint32_t z_channels;   // 32
    uint32_t norm_groups;  // 4
    float    eps;          // 1e-6
    uint64_t toc_offset;   // 4096
    uint64_t data_offset;  // 4KB aligned
};
#pragma pack(pop)

static_assert(sizeof(VaeFileHeader) <= 4096, "VaeFileHeader must fit in 4096 bytes");

}  // namespace dl2
