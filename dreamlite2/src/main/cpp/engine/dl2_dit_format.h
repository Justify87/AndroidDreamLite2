#pragma once

#include <cstdint>

namespace dl2 {

constexpr uint32_t kPageSize = 4096;
constexpr uint32_t kAlign64  = 64;

// ASFT format for DreamLite2 Hybrid DiT (0.39B, 20 blocks: 2 Full + 16 Linear + 2 Full)
// Magic: "ASFTDL2D", version 1 = W16A16 (FP16 linear weights, FP32 norms/biases)
//
// Layout:
//   [0 .. 4095]                 : Dl2FileHeader (4 KB)
//   [global_toc_offset .. ]     : num_globals * Dl2GlobalEntry (4 KB aligned)
//   [global_data_offset .. ]    : Global tensors (Down/Up ConvNeXt wing, TimeEmbed, CaptionProj)
//   [layers_offset + i*stride]  : Per-layer contiguous 4KB-aligned blob for block i (0..19)
//                                 Order: full_before[0..1], middle_linear[0..15], full_after[0..1]
enum Dl2LayerTensor : int {
    L_SCALE_SHIFT      = 0,   // [6, 1152] fp32
    L_ATTN1_NORM_Q     = 1,   // [32] fp32
    L_ATTN1_NORM_K     = 2,   // [32] fp32
    L_ATTN1_Q_W        = 3,   // [1152, 1152] fp16
    L_ATTN1_K_W        = 4,   // [1152, 1152] fp16
    L_ATTN1_V_W        = 5,   // [1152, 1152] fp16
    L_ATTN1_OUT_W      = 6,   // [1152, 1152] fp16
    L_ATTN1_OUT_B      = 7,   // [1152] fp32
    L_ATTN2_NORM_Q     = 8,   // [72] fp32
    L_ATTN2_NORM_K     = 9,   // [72] fp32
    L_ATTN2_Q_W        = 10,  // [1152, 1152] fp16
    L_ATTN2_Q_B        = 11,  // [1152] fp32
    L_ATTN2_K_W        = 12,  // [1152, 1152] fp16
    L_ATTN2_K_B        = 13,  // [1152] fp32
    L_ATTN2_V_W        = 14,  // [1152, 1152] fp16
    L_ATTN2_V_B        = 15,  // [1152] fp32
    L_ATTN2_OUT_W      = 16,  // [1152, 1152] fp16
    L_ATTN2_OUT_B      = 17,  // [1152] fp32
    L_FF_FC1_W         = 18,  // [2880, 1152] fp16
    L_FF_FC1_B         = 19,  // [2880] fp32
    L_FF_FC2_W         = 20,  // [1152, 2880] fp16
    L_FF_FC2_B         = 21,  // [1152] fp32
    DL2_L_COUNT        = 22
};

#pragma pack(push, 1)
struct Dl2GlobalEntry {
    char     name[96];
    uint32_t dtype;    // 0 = fp32, 1 = fp16
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;   // relative to file start, 64-byte aligned
    uint64_t nbytes;
};

struct Dl2FileHeader {
    char     magic[8];          // "ASFTDL2D"
    uint32_t version;           // 1 = W16A16 (FP16)
    uint32_t num_layers;        // 20 (2 full_before + 16 linear + 2 full_after)
    uint32_t full_attn_mask;    // bitmask: bit i == 1 -> full attention, 0 -> RoPE linear attention
    uint32_t dim;               // 1152
    uint32_t heads;             // 36
    uint32_t head_dim;          // 32
    uint32_t cross_heads;       // 16
    uint32_t cross_head_dim;    // 72
    uint32_t mlp_dim;           // 2880
    uint32_t in_ch;             // 32
    uint32_t out_ch;            // 32
    uint32_t down_width;        // 384
    uint32_t down_blocks;       // 3
    uint32_t up_blocks;         // 3
    uint32_t down_ffn_ratio;    // 3
    uint32_t down_kernel;       // 7
    uint32_t caption_dim;       // 1024
    uint32_t ref_t_scale;       // 10
    uint32_t rope_axes[3];      // {4, 6, 6}
    float    rope_theta;        // 10000.0
    float    norm_eps;          // 1e-6
    float    timestep_scale;    // 1.0
    uint32_t num_globals;
    uint64_t global_toc_offset; // 4096
    uint64_t global_data_offset;// 4KB aligned
    uint64_t global_data_bytes;
    uint64_t layers_offset;     // 4KB aligned
    uint64_t layer_stride;      // 4KB aligned
    uint64_t layer_offsets[DL2_L_COUNT]; // relative to layer blob start
};
#pragma pack(pop)

static_assert(sizeof(Dl2FileHeader) <= kPageSize, "Dl2FileHeader must fit in 4096 bytes");
static_assert(sizeof(Dl2GlobalEntry) == 136, "Dl2GlobalEntry packed size check");

}  // namespace dl2
