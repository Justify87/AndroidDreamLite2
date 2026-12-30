#pragma once

#include "gemm_backend.h"
#include "qwen35_te_format.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace dl2 {

// Layer-by-layer streaming W8A16 Qwen3.5-0.8B Text Encoder (18 GatedDeltaNet + 6 Full Attention).
// - embed_tokens (248320 x 1024) is looked up via pread() per input token (0 MB resident RAM).
// - Each of the 24 layers is streamed via pread() + posix_fadvise(DONTNEED) (~35 MB peak RAM).
class Qwen35TextEncoder {
public:
    Qwen35TextEncoder() = default;
    ~Qwen35TextEncoder() { unload(); }
    Qwen35TextEncoder(const Qwen35TextEncoder&) = delete;
    Qwen35TextEncoder& operator=(const Qwen35TextEncoder&) = delete;

    bool load(const std::string& asft_path, GemmBackend* backend, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0 && backend_ != nullptr; }
    const Q35FileHeader& header() const { return hdr_; }

    // Encode token IDs [seq_len] -> hidden states [seq_len, 1024] fp32 (after final RMSNorm).
    // If drop_prefix > 0, slices out [drop_prefix .. seq_len - 1].
    bool encode(const std::vector<int32_t>& token_ids,
                int drop_prefix,
                std::vector<float>& out_embeds,
                int& out_seq_len,
                std::function<void(int, int)> layer_cb = nullptr);

private:
    int fd_ = -1;
    GemmBackend* backend_ = nullptr;
    Q35FileHeader hdr_{};
    std::vector<float> final_norm_w_;
    std::vector<uint8_t> layer_buf_;
};

}  // namespace dl2
