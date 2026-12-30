#include "qwen35_te.h"
#include "dl2_math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unordered_map>
#include <unistd.h>

namespace dl2 {

namespace {

static bool preadAll(int fd, void* dst, size_t bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, offset + (off_t)done);
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

static void evictPageCache(int fd, off_t offset, off_t len) {
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)offset; (void)len;
#endif
}

static void rmsNorm(const float* x, const float* w, float* y, int seq, int dim, float eps) {
    for (int t = 0; t < seq; ++t) {
        const float* xt = x + (size_t)t * dim;
        float* yt = y + (size_t)t * dim;
        float ss = 0.0f;
        for (int d = 0; d < dim; ++d) ss += xt[d] * xt[d];
        float inv = 1.0f / std::sqrt(ss / (float)dim + eps);
        for (int d = 0; d < dim; ++d) yt[d] = xt[d] * inv * w[d];
    }
}

static void applyPartialRope1D(float* x, int seq, int heads, int head_dim, int rotary_dim, float theta) {
    // Qwen3.5 uses partial_rotary_factor=0.25 -> rotary_dim=64 (half=32), NeoX split-half style on [0..rotary_dim)
    const int half = rotary_dim / 2;
    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(theta, (2.0f * (float)i) / (float)rotary_dim);
    }
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < heads; ++h) {
            float* xh = x + ((size_t)t * heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float ang = (float)t * inv_freq[i];
                float c = std::cos(ang), s = std::sin(ang);
                float a = xh[i], b = xh[i + half];
                xh[i]        = a * c - b * s;
                xh[i + half] = b * c + a * s;
            }
        }
    }
}

}  // namespace

bool Qwen35TextEncoder::load(const std::string& asft_path, GemmBackend* backend, bool verbose) {
    unload();
    backend_ = backend;
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[Qwen35TE] Failed to open %s\n", asft_path.c_str());
        return false;
    }
    if (!preadAll(fd_, &hdr_, sizeof(hdr_), 0) || std::memcmp(hdr_.magic, "ASFTQ35T", 8) != 0) {
        fprintf(stderr, "[Qwen35TE] Invalid ASFTQ35T header in %s\n", asft_path.c_str());
        unload();
        return false;
    }
    final_norm_w_.resize(hdr_.dim);
    if (!preadAll(fd_, final_norm_w_.data(), hdr_.dim * sizeof(float), (off_t)hdr_.final_norm_offset)) {
        unload();
        return false;
    }

    uint64_t max_blob = 0;
    for (uint32_t i = 0; i < hdr_.num_layers; ++i) {
        if (hdr_.layer_blob_sizes[i] > max_blob) max_blob = hdr_.layer_blob_sizes[i];
    }
    layer_buf_.resize((size_t)max_blob);

    if (verbose) {
        printf("[Qwen35TE] Loaded %s (W8A16, %u layers, dim=%u, max_blob=%.2f MiB, backend=%s)\n",
               asft_path.c_str(), hdr_.num_layers, hdr_.dim, max_blob / 1048576.0,
               backend_ ? backend_->activeBackendName().c_str() : "none");
    }
    return true;
}

void Qwen35TextEncoder::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    final_norm_w_.clear();
    layer_buf_.clear();
    layer_buf_.shrink_to_fit();
    backend_ = nullptr;
}

bool Qwen35TextEncoder::encode(const std::vector<int32_t>& token_ids,
                               int drop_prefix,
                               std::vector<float>& out_embeds,
                               int& out_seq_len,
                               std::function<void(int, int)> layer_cb) {
    if (!isLoaded() || token_ids.empty()) return false;

    const int S = (int)token_ids.size();
    const int D = (int)hdr_.dim;         // 1024
    const int MLP = (int)hdr_.mlp_dim;   // 3584
    const float eps = hdr_.rms_eps;

    // 1. Row-wise pread embedding lookup (Q8_0: [D] int8 + [D/32] fp16 per token)
    std::vector<float> hidden((size_t)S * D, 0.0f);
    std::vector<uint8_t> row_buf((size_t)hdr_.embed_row_bytes);
    const int nb = D / 32;
    for (int t = 0; t < S; ++t) {
        int32_t tid = token_ids[t];
        if (tid < 0 || (uint32_t)tid >= hdr_.vocab_size) tid = 0;
        off_t roff = (off_t)(hdr_.embed_offset + (uint64_t)tid * hdr_.embed_row_bytes);
        if (!preadAll(fd_, row_buf.data(), row_buf.size(), roff)) return false;
        const int8_t* qp = reinterpret_cast<const int8_t*>(row_buf.data());
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(row_buf.data() + D);
        float* dst = hidden.data() + (size_t)t * D;
        for (int kb = 0; kb < nb; ++kb) {
            float sc = fp16ToFp32(sp[kb]);
            for (int i = 0; i < 32; ++i) dst[kb * 32 + i] = (float)qp[kb * 32 + i] * sc;
        }
    }

    std::vector<float> norm_h((size_t)S * D);
    std::vector<float> mlp_gate((size_t)S * MLP), mlp_up((size_t)S * MLP), mlp_out((size_t)S * D);

    // 2. Stream 24 layers one by one
    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        off_t loff = (off_t)hdr_.layer_file_offsets[li];
        size_t lsz = (size_t)hdr_.layer_blob_sizes[li];
        if (!preadAll(fd_, layer_buf_.data(), lsz, loff)) return false;
        evictPageCache(fd_, loff, (off_t)lsz);

        const auto* sub = reinterpret_cast<const Q35LayerSubHeader*>(layer_buf_.data());
        std::unordered_map<std::string, const Q35LayerTensorDesc*> tmap;
        for (uint32_t ti = 0; ti < sub->num_tensors; ++ti) {
            tmap[std::string(sub->tensors[ti].name)] = &sub->tensors[ti];
        }

        auto getF32 = [&](const char* name) -> const float* {
            auto it = tmap.find(name);
            if (it == tmap.end()) return nullptr;
            return reinterpret_cast<const float*>(layer_buf_.data() + it->second->offset);
        };
        auto getQ8 = [&](const char* base, const int8_t*& q, const uint16_t*& s, int& N, int& K) -> bool {
            auto iq = tmap.find(std::string(base) + ".q");
            auto is = tmap.find(std::string(base) + ".s");
            if (iq == tmap.end() || is == tmap.end()) return false;
            q = reinterpret_cast<const int8_t*>(layer_buf_.data() + iq->second->offset);
            s = reinterpret_cast<const uint16_t*>(layer_buf_.data() + is->second->offset);
            N = (int)iq->second->shape[0];
            K = (int)iq->second->shape[1];
            return true;
        };
        auto runLinear = [&](const char* base, const float* X, float* Y, int M, int expected_N, int expected_K) {
            const int8_t* q = nullptr;
            const uint16_t* s = nullptr;
            int N = 0, K = 0;
            if (getQ8(base, q, s, N, K)) {
                backend_->linearQ8(X, q, s, Y, M, N, K);
            } else {
                // Fallback if stored as fp32 (e.g. tiny 16x1024 ssm_alpha/beta projections)
                auto it = tmap.find(base);
                if (it != tmap.end()) {
                    const float* wf = reinterpret_cast<const float*>(layer_buf_.data() + it->second->offset);
                    for (int m = 0; m < M; ++m) {
                        for (int n = 0; n < expected_N; ++n) {
                            float acc = 0.0f;
                            const float* xp = X + (size_t)m * expected_K;
                            const float* wp = wf + (size_t)n * expected_K;
                            for (int k = 0; k < expected_K; ++k) acc += xp[k] * wp[k];
                            Y[(size_t)m * expected_N + n] = acc;
                        }
                    }
                }
            }
        };

        // Pre-attention RMSNorm
        rmsNorm(hidden.data(), getF32("attn_norm"), norm_h.data(), S, D, eps);
        std::vector<float> attn_res((size_t)S * D, 0.0f);

        if (sub->is_full_attn) {
            // === Qwen3.5 Full Attention (GQA 8Q / 2KV, head_dim=256, output gate, partial RoPE 64) ===
            const int HQ = (int)hdr_.num_heads;  // 8
            const int HK = (int)hdr_.kv_heads;   // 2
            const int HD = (int)hdr_.head_dim;   // 256
            const int group = HQ / HK;

            std::vector<float> qg((size_t)S * HQ * HD * 2);
            std::vector<float> K((size_t)S * HK * HD), V((size_t)S * HK * HD);
            runLinear("attn_q", norm_h.data(), qg.data(), S, HQ * HD * 2, D);
            runLinear("attn_k", norm_h.data(), K.data(), S, HK * HD, D);
            runLinear("attn_v", norm_h.data(), V.data(), S, HK * HD, D);

            // Split qg [S, HQ, 2*HD] -> Q [S, HQ, HD] + gate [S, HQ, HD]
            std::vector<float> Q((size_t)S * HQ * HD), gate((size_t)S * HQ * HD);
            for (int t = 0; t < S; ++t) {
                for (int h = 0; h < HQ; ++h) {
                    const float* src = qg.data() + ((size_t)t * HQ + h) * (2 * HD);
                    std::memcpy(Q.data()    + ((size_t)t * HQ + h) * HD, src,      HD * sizeof(float));
                    std::memcpy(gate.data() + ((size_t)t * HQ + h) * HD, src + HD, HD * sizeof(float));
                }
            }

            // Per-head QK RMSNorm + partial RoPE (rotary_dim=64)
            rmsNorm(Q.data(), getF32("attn_q_norm"), Q.data(), S * HQ, HD, eps);
            rmsNorm(K.data(), getF32("attn_k_norm"), K.data(), S * HK, HD, eps);
            applyPartialRope1D(Q.data(), S, HQ, HD, (int)hdr_.rotary_dim, hdr_.rope_theta);
            applyPartialRope1D(K.data(), S, HK, HD, (int)hdr_.rotary_dim, hdr_.rope_theta);

            // Causal GQA attention
            const float inv_sqrt_d = 1.0f / std::sqrt((float)HD);
            std::vector<float> out_q((size_t)S * HQ * HD, 0.0f);
            std::vector<float> scores(S);
            for (int h = 0; h < HQ; ++h) {
                int kh = h / group;
                for (int i = 0; i < S; ++i) {
                    const float* qi = Q.data() + ((size_t)i * HQ + h) * HD;
                    float mx = -1e30f;
                    for (int j = 0; j <= i; ++j) {
                        const float* kj = K.data() + ((size_t)j * HK + kh) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        dot *= inv_sqrt_d;
                        scores[j] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j <= i; ++j) {
                        scores[j] = std::exp(scores[j] - mx);
                        sum += scores[j];
                    }
                    float inv_sum = 1.0f / sum;
                    float* oi = out_q.data() + ((size_t)i * HQ + h) * HD;
                    for (int j = 0; j <= i; ++j) {
                        float w = scores[j] * inv_sum;
                        const float* vj = V.data() + ((size_t)j * HK + kh) * HD;
                        for (int d = 0; d < HD; ++d) oi[d] += w * vj[d];
                    }
                }
            }
            // Output gate: out_q *= sigmoid(gate)
            for (size_t i = 0; i < out_q.size(); ++i) {
                out_q[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
            }
            runLinear("attn_output", out_q.data(), attn_res.data(), S, D, HQ * HD);
        } else {
            // === Qwen3.5 GatedDeltaNet Linear Attention ===
            const int HK = (int)hdr_.lin_k_heads;   // 16
            const int DK = (int)hdr_.lin_k_dim;     // 128
            const int HV = (int)hdr_.lin_v_heads;   // 16
            const int DV = (int)hdr_.lin_v_dim;     // 128
            const int KDIM = HK * DK;               // 2048
            const int VDIM = HV * DV;               // 2048
            const int CDIM = KDIM * 2 + VDIM;       // 6144
            const int CK   = (int)hdr_.lin_conv_k;  // 4

            std::vector<float> qkv((size_t)S * CDIM);
            std::vector<float> z((size_t)S * VDIM);
            std::vector<float> a((size_t)S * HV), b((size_t)S * HV);

            runLinear("attn_qkv", norm_h.data(), qkv.data(), S, CDIM, D);
            runLinear("attn_gate", norm_h.data(), z.data(), S, VDIM, D);
            runLinear("ssm_alpha", norm_h.data(), a.data(), S, HV, D);
            runLinear("ssm_beta",  norm_h.data(), b.data(), S, HV, D);

            // Causal 1D depthwise conv (kernel=4, left-pad=3) + SiLU
            const float* conv_w = getF32("ssm_conv1d"); // [CDIM, CK]
            std::vector<float> qkv_c((size_t)S * CDIM, 0.0f);
            for (int t = 0; t < S; ++t) {
                float* dst = qkv_c.data() + (size_t)t * CDIM;
                for (int c = 0; c < CDIM; ++c) {
                    const float* wc = conv_w + (size_t)c * CK;
                    float acc = 0.0f;
                    for (int k = 0; k < CK; ++k) {
                        int src_t = t - (CK - 1 - k);
                        if (src_t >= 0) acc += qkv[(size_t)src_t * CDIM + c] * wc[k];
                    }
                    dst[c] = silu(acc);
                }
            }

            const float* ssm_a = getF32("ssm_a");         // [HV] (already -exp(A_log) in GGUF!)
            const float* dt_bias = getF32("ssm_dt_bias"); // [HV]
            const float* norm_w = getF32("ssm_norm");     // [DV]

            // Recurrent Gated Delta Rule per head
            std::vector<float> core_out((size_t)S * VDIM, 0.0f);
            const float q_scale = 1.0f / std::sqrt((float)DK);
            const int rep = HV / HK;

            std::vector<float> state((size_t)DK * DV);
            std::vector<float> q_vec(DK), k_vec(DK), kv_mem(DV);

            for (int h = 0; h < HV; ++h) {
                int kh = h / rep;
                std::fill(state.begin(), state.end(), 0.0f);
                float a_neg_exp = ssm_a[h]; // GGUF stores -exp(A_log) directly (negative!)
                float dtb = dt_bias[h];

                for (int t = 0; t < S; ++t) {
                    const float* row = qkv_c.data() + (size_t)t * CDIM;
                    const float* qr = row + kh * DK;
                    const float* kr = row + KDIM + kh * DK;
                    const float* vr = row + 2 * KDIM + h * DV;

                    // L2-normalize Q and K (eps=1e-6), scale Q by 1/sqrt(DK)
                    float qn = 0.0f, kn = 0.0f;
                    for (int d = 0; d < DK; ++d) { qn += qr[d] * qr[d]; kn += kr[d] * kr[d]; }
                    float iq = q_scale / std::sqrt(qn + 1e-6f);
                    float ik = 1.0f / std::sqrt(kn + 1e-6f);
                    for (int d = 0; d < DK; ++d) { q_vec[d] = qr[d] * iq; k_vec[d] = kr[d] * ik; }

                    float g = a_neg_exp * softplus(a[(size_t)t * HV + h] + dtb);
                    float decay = std::exp(g);
                    float beta = 1.0f / (1.0f + std::exp(-b[(size_t)t * HV + h]));

                    // S *= decay; kv_mem = S^T @ k
                    std::fill(kv_mem.begin(), kv_mem.end(), 0.0f);
                    for (int dk = 0; dk < DK; ++dk) {
                        float* sr = state.data() + (size_t)dk * DV;
                        float kd = k_vec[dk];
                        for (int dv = 0; dv < DV; ++dv) {
                            float sv = sr[dv] * decay;
                            sr[dv] = sv;
                            kv_mem[dv] += sv * kd;
                        }
                    }

                    // S += outer(k, (v - kv_mem) * beta); out = S^T @ q
                    float* oh = core_out.data() + (size_t)t * VDIM + h * DV;
                    for (int dk = 0; dk < DK; ++dk) {
                        float* sr = state.data() + (size_t)dk * DV;
                        float kd = k_vec[dk];
                        float qd = q_vec[dk];
                        for (int dv = 0; dv < DV; ++dv) {
                            float delta = (vr[dv] - kv_mem[dv]) * beta;
                            float sv = sr[dv] + kd * delta;
                            sr[dv] = sv;
                            oh[dv] += sv * qd;
                        }
                    }
                }
            }

            // Qwen3_5RMSNormGated(core_out, z): rmsNorm(core_out, norm_w, eps) * silu(z)
            for (int t = 0; t < S; ++t) {
                for (int h = 0; h < HV; ++h) {
                    float* oh = core_out.data() + (size_t)t * VDIM + h * DV;
                    const float* zh = z.data() + (size_t)t * VDIM + h * DV;
                    float ss = 0.0f;
                    for (int d = 0; d < DV; ++d) ss += oh[d] * oh[d];
                    float inv = 1.0f / std::sqrt(ss / (float)DV + eps);
                    for (int d = 0; d < DV; ++d) oh[d] = (oh[d] * inv * norm_w[d]) * silu(zh[d]);
                }
            }

            runLinear("ssm_out", core_out.data(), attn_res.data(), S, D, VDIM);
        }

        // Residual + Post-attention SwiGLU FFN
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_res[i];
        rmsNorm(hidden.data(), getF32("ffn_norm"), norm_h.data(), S, D, eps);
        runLinear("ffn_gate", norm_h.data(), mlp_gate.data(), S, MLP, D);
        runLinear("ffn_up",   norm_h.data(), mlp_up.data(),   S, MLP, D);
        for (size_t i = 0; i < mlp_gate.size(); ++i) mlp_gate[i] = silu(mlp_gate[i]) * mlp_up[i];
        runLinear("ffn_down", mlp_gate.data(), mlp_out.data(), S, D, MLP);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += mlp_out[i];

        if (layer_cb) layer_cb((int)li + 1, (int)hdr_.num_layers);
    }

    // 3. Final RMSNorm
    rmsNorm(hidden.data(), final_norm_w_.data(), hidden.data(), S, D, eps);

    // 4. Slice off system prompt prefix (QWEN_DROP_INDEX = 34 for T2I, 64 for Edit)
    int start = std::min(std::max(0, drop_prefix), std::max(0, S - 1));
    out_seq_len = S - start;
    out_embeds.assign(hidden.begin() + (size_t)start * D, hidden.end());
    return true;
}

}  // namespace dl2
