#pragma once

#include <cstdint>

namespace dl2 {

// ASFT format for Qwen3.5-0.8B Text-Only Encoder (Hybrid GatedDeltaNet + Full Attention)
// Magic: "ASFTQ35T", version 1 = W8A16 (per-32 symmetric INT8: q[N,K] int8 + scale[N,K/32] fp16)
//
// Each of the 24 layers is stored as a self-contained 4KB-aligned contiguous blob so the engine
// streams 1 layer at a time via pread() + posix_fadvise(POSIX_FADV_DONTNEED) (~30-40 MB peak RAM).
// Token embeddings (248320 x 1024) are stored row-wise Q8_0 (1088 bytes/token) and looked up via
// pread() without mapping the whole embedding table into RAM.
constexpr uint32_t kQ35MaxLayers = 32;
constexpr uint32_t kQ35MaxLayerTensors = 24;

// Tensor entry inside a per-layer blob (starts at offset 0 of each layer blob)
#pragma pack(push, 1)
struct Q35LayerTensorDesc {
    char     name[40];  // e.g. "attn_norm", "q_proj.q", "q_proj.s", "ssm_a", ...
    uint32_t dtype;     // 0 = fp32, 1 = fp16, 2 = int8 (Q8_0 weights)
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;    // relative to layer blob start, 64-byte aligned
    uint64_t nbytes;
};

struct Q35LayerSubHeader {
    uint32_t layer_index;
    uint32_t is_full_attn;  // 1 = full attention, 0 = GatedDeltaNet linear attention
    uint32_t num_tensors;
    uint32_t reserved;
    Q35LayerTensorDesc tensors[kQ35MaxLayerTensors];
};

struct Q35FileHeader {
    char     magic[8];          // "ASFTQ35T"
    uint32_t version;           // 1 = W8A16 (per-32 INT8)
    uint32_t vocab_size;        // 248320
    uint32_t num_layers;        // 24
    uint32_t full_attn_mask;    // bits 3,7,11,15,19,23 = 1 (full attn)
    uint32_t dim;               // 1024
    uint32_t mlp_dim;           // 3584
    // Full attention config
    uint32_t num_heads;         // 8
    uint32_t kv_heads;          // 2
    uint32_t head_dim;          // 256
    uint32_t rotary_dim;        // 64 (partial_rotary_factor = 0.25)
    // Linear attention (GatedDeltaNet) config
    uint32_t lin_k_heads;       // 16
    uint32_t lin_k_dim;         // 128
    uint32_t lin_v_heads;       // 16
    uint32_t lin_v_dim;         // 128
    uint32_t lin_conv_k;        // 4
    float    rms_eps;           // 1e-6
    float    rope_theta;        // 10000000.0
    uint64_t embed_offset;      // row-wise Q8_0: [dim] int8 + [dim/32] fp16 = 1088 bytes/row
    uint64_t embed_row_bytes;   // 1088
    uint64_t final_norm_offset; // [dim] fp32
    uint64_t layers_offset;     // 4KB aligned
    uint64_t layer_file_offsets[kQ35MaxLayers]; // absolute file offset (4KB aligned)
    uint64_t layer_blob_sizes[kQ35MaxLayers];   // padded to 4KB
};
#pragma pack(pop)

static_assert(sizeof(Q35FileHeader) <= 4096, "Q35FileHeader must fit in 4096 bytes");
static_assert(sizeof(Q35LayerSubHeader) <= 4096, "Q35LayerSubHeader must fit in 4096 bytes");

}  // namespace dl2
