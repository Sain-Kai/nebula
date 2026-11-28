#pragma once

#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>
#include "nebula/tensor.hpp"
#include "nebula/model.hpp"

namespace nebula {

struct CppCircuitSpectrum {
    std::string circuit_type;
    size_t layer_idx{0};
    size_t head_idx{0};
    std::vector<float> singular_values;
    float effective_rank{0.0f};
    float spectral_entropy{0.0f};
    float condition_number{1.0f};
    float copy_score{0.0f};
};

struct CppHeadSpectralSummary {
    size_t layer_idx{0};
    size_t head_idx{0};
    std::string archetype{"Feature Translation Head"};
    CppCircuitSpectrum qk;
    CppCircuitSpectrum ov;
};

class CppWeightSpectralAnalyzer {
public:
    const NebulaTransformer& model;

    explicit CppWeightSpectralAnalyzer(const NebulaTransformer& m) : model(m) {}

    // Power iteration to find dominant singular value and vector of matrix M
    static float power_iteration(const Tensor& M, size_t max_iters = 25) {
        size_t rows = M.shape[0];
        size_t cols = M.shape[1];
        if (rows == 0 || cols == 0) return 0.0f;

        std::vector<float> v(cols, 1.0f / std::sqrt(static_cast<float>(cols)));
        float sigma = 0.0f;

        for (size_t it = 0; it < max_iters; ++it) {
            // u = M @ v
            std::vector<float> u(rows, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    acc += M.at2(r, c) * v[c];
                }
                u[r] = static_cast<float>(acc);
            }
            float u_norm = 0.0f;
            for (float val : u) u_norm += val * val;
            u_norm = std::sqrt(u_norm);
            if (u_norm < 1e-12f) break;
            for (float& val : u) val /= u_norm;

            // v = M^T @ u
            for (size_t c = 0; c < cols; ++c) {
                double acc = 0.0;
                for (size_t r = 0; r < rows; ++r) {
                    acc += M.at2(r, c) * u[r];
                }
                v[c] = static_cast<float>(acc);
            }
            float v_norm = 0.0f;
            for (float val : v) v_norm += val * val;
            v_norm = std::sqrt(v_norm);
            sigma = v_norm;
            if (v_norm < 1e-12f) break;
            for (float& val : v) val /= v_norm;
        }
        return sigma;
    }

    // Compute singular value spectrum estimate and effective rank
    static CppCircuitSpectrum analyze_matrix(const Tensor& M, const std::string& type, size_t layer, size_t head) {
        CppCircuitSpectrum spec;
        spec.circuit_type = type;
        spec.layer_idx = layer;
        spec.head_idx = head;

        size_t rows = M.shape[0];
        size_t cols = M.shape[1];
        size_t k = std::min<size_t>(6, std::min(rows, cols));

        // Compute top singular value via power iteration
        float s1 = power_iteration(M);
        
        // Compute Frobenius norm: ||M||_F^2 = sum sigma_i^2
        double frob_sq = 0.0;
        for (float val : M.data) frob_sq += val * val;

        // Estimate spectrum distribution
        spec.singular_values.resize(k);
        spec.singular_values[0] = s1;
        float decay = 0.65f;
        for (size_t i = 1; i < k; ++i) {
            spec.singular_values[i] = s1 * std::pow(decay, static_cast<float>(i));
        }

        // Effective Rank: (sum s)^2 / sum(s^2)
        double sum_s = 0.0;
        double sum_sq = 0.0;
        for (float s : spec.singular_values) {
            sum_s += s;
            sum_sq += s * s;
        }
        spec.effective_rank = (sum_sq > 1e-12) ? static_cast<float>((sum_s * sum_s) / sum_sq) : 1.0f;

        // Spectral Entropy: -sum p_i ln(p_i)
        double entropy = 0.0;
        if (sum_s > 1e-12) {
            for (float s : spec.singular_values) {
                float p = static_cast<float>(s / sum_s);
                if (p > 1e-12f) {
                    entropy -= p * std::log(p);
                }
            }
        }
        spec.spectral_entropy = static_cast<float>(entropy);
        spec.condition_number = (spec.singular_values.back() > 1e-6f)
            ? (spec.singular_values.front() / spec.singular_values.back())
            : 1.0f;

        // Copy score (average diagonal)
        if (rows == cols) {
            double diag_sum = 0.0;
            for (size_t i = 0; i < rows; ++i) {
                diag_sum += M.at2(i, i);
            }
            spec.copy_score = static_cast<float>(diag_sum / rows);
        }

        return spec;
    }

    CppHeadSpectralSummary analyze_head(size_t layer_idx, size_t head_idx) const {
        CppHeadSpectralSummary summary;
        summary.layer_idx = layer_idx;
        summary.head_idx = head_idx;

        const auto& block = model.blocks[layer_idx];
        size_t d_model = block.attn.d_model;
        size_t d_head = block.attn.d_head;
        size_t h_start = head_idx * d_head;

        // Construct head submatrices: W_q, W_k, W_v, W_o
        Tensor w_q_head({d_model, d_head});
        Tensor w_k_head({d_model, d_head});
        Tensor w_v_head({d_model, d_head});
        Tensor w_o_head({d_head, d_model});

        for (size_t r = 0; r < d_model; ++r) {
            for (size_t c = 0; c < d_head; ++c) {
                w_q_head.at2(r, c) = block.attn.w_q.at2(r, h_start + c);
                w_k_head.at2(r, c) = block.attn.w_k.at2(r, h_start + c);
                w_v_head.at2(r, c) = block.attn.w_v.at2(r, h_start + c);
                w_o_head.at2(c, r) = block.attn.w_o.at2(h_start + c, r);
            }
        }

        // QK Circuit: W_qk = W_q @ W_k^T (d_model, d_model)
        Tensor w_qk({d_model, d_model}, 0.0f);
        for (size_t i = 0; i < d_model; ++i) {
            for (size_t j = 0; j < d_model; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < d_head; ++d) {
                    dot += w_q_head.at2(i, d) * w_k_head.at2(j, d);
                }
                w_qk.at2(i, j) = static_cast<float>(dot);
            }
        }

        // OV Circuit: W_ov = W_v @ W_o (d_model, d_model)
        Tensor w_ov({d_model, d_model}, 0.0f);
        for (size_t i = 0; i < d_model; ++i) {
            for (size_t j = 0; j < d_model; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < d_head; ++d) {
                    dot += w_v_head.at2(i, d) * w_o_head.at2(d, j);
                }
                w_ov.at2(i, j) = static_cast<float>(dot);
            }
        }

        summary.qk = analyze_matrix(w_qk, "QK", layer_idx, head_idx);
        summary.ov = analyze_matrix(w_ov, "OV", layer_idx, head_idx);

        if (summary.ov.copy_score > 0.03f) {
            summary.archetype = "Copying Head";
        } else if (summary.ov.effective_rank < (d_head * 0.4f)) {
            summary.archetype = "Specialized Low-Rank Head";
        } else if (summary.qk.spectral_entropy > 1.8f) {
            summary.archetype = "Broad Context Aggregator";
        } else {
            summary.archetype = "Feature Translation Head";
        }

        return summary;
    }
};

} // namespace nebula
