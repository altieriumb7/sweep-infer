#include "sweep_isa.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float tree_dot_f32(const float* SWEEP_RESTRICT a, const float* SWEEP_RESTRICT b, int D) {
    int j = 0;
    float sum = 0.0f;

#if defined(SWEEP_HAS_AVX2)
    __m256 v_acc = _mm256_setzero_ps();
    for (; j <= D - 8; j += 8) {
        v_acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), v_acc);
    }
    __m128 v_hi = _mm256_extractf128_ps(v_acc, 1);
    __m128 v_lo = _mm256_castps256_ps128(v_acc);
    __m128 v_sum = _mm_add_ps(v_lo, v_hi);
    v_sum = _mm_hadd_ps(v_sum, v_sum);
    v_sum = _mm_hadd_ps(v_sum, v_sum);
    sum = _mm_cvtss_f32(v_sum);
#elif defined(SWEEP_HAS_NEON)
    float32x4_t v_acc = vdupq_n_f32(0.0f);
    for (; j <= D - 4; j += 4) {
        v_acc = vfmaq_f32(v_acc, vld1q_f32(a + j), vld1q_f32(b + j));
    }
    sum = vaddvq_f32(v_acc);
#endif

    for (; j < D; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

SWEEP_KERNEL_EXPORT void synaptic_tree_avx2_forward(
    const float* SWEEP_RESTRICT node_latents,
    const float* SWEEP_RESTRICT branch_weights,
    const float* SWEEP_RESTRICT branch_biases,
    const int*   SWEEP_RESTRICT parent_indices,
    int num_nodes,
    int D,
    float prob_threshold,
    float* SWEEP_RESTRICT out_path_scores,
    int*   SWEEP_RESTRICT out_selected_nodes,
    float* SWEEP_RESTRICT out_causal_mask,
    int*   SWEEP_RESTRICT out_num_selected
) {
    if (!out_num_selected) return;
    if (num_nodes <= 0 || !node_latents || !branch_weights || !branch_biases || !parent_indices) {
        *out_num_selected = 0;
        return;
    }

    float logits[32];
    float scores[32];
    if (num_nodes > 32) num_nodes = 32;

    /* 1. Vectorized dot products for all nodes (AVX2 / NEON / Scalar) */
    for (int i = 0; i < num_nodes; ++i) {
        const float* x = node_latents + (size_t)i * (size_t)D;
        const float* w = branch_weights + (size_t)i * (size_t)D;
        logits[i] = tree_dot_f32(x, w, D) + branch_biases[i];
    }

    /* 2. Compute path scores hierarchically */
    scores[0] = 1.0f;
    for (int i = 1; i < num_nodes; ++i) {
        int P = parent_indices[i];
        if (P < 0 || P >= num_nodes || scores[P] <= 0.0f) {
            scores[i] = 0.0f;
            continue;
        }

        int siblings[32];
        int num_sibs = 0;
        for (int k = 1; k < num_nodes; ++k) {
            if (parent_indices[k] == P) {
                siblings[num_sibs++] = k;
            }
        }

        float p_i = 0.0f;
        if (num_sibs > 1) {
            float max_z = logits[siblings[0]];
            for (int s = 1; s < num_sibs; ++s) {
                if (logits[siblings[s]] > max_z) max_z = logits[siblings[s]];
            }
            float sum_exp = 0.0f;
            for (int s = 0; s < num_sibs; ++s) {
                sum_exp += expf(logits[siblings[s]] - max_z);
            }
            p_i = (sum_exp > 0.0f) ? (expf(logits[i] - max_z) / sum_exp) : 0.0f;
        } else {
            p_i = 1.0f / (1.0f + expf(-logits[i]));
        }

        scores[i] = scores[P] * p_i;
    }

    /* 3. Pruning against threshold */
    for (int i = 0; i < num_nodes; ++i) {
        if (scores[i] < prob_threshold) {
            scores[i] = 0.0f;
        }
    }
    for (int i = 1; i < num_nodes; ++i) {
        int P = parent_indices[i];
        if (P >= 0 && P < num_nodes && scores[P] == 0.0f) {
            scores[i] = 0.0f;
        }
    }

    for (int i = 0; i < num_nodes; ++i) {
        out_path_scores[i] = scores[i];
    }

    /* 4. Select top surviving nodes (max 4) */
    for (int i = 0; i < 4; ++i) {
        out_selected_nodes[i] = -1;
    }

    int num_sel = 0;
    if (scores[0] > 0.0f) {
        out_selected_nodes[0] = 0;
        num_sel = 1;
    }

    int candidates[32];
    int num_cands = 0;
    for (int k = 1; k < num_nodes; ++k) {
        if (scores[k] > 0.0f) {
            candidates[num_cands++] = k;
        }
    }

    for (int a = 0; a < num_cands - 1; ++a) {
        for (int b = a + 1; b < num_cands; ++b) {
            if (scores[candidates[b]] > scores[candidates[a]]) {
                int tmp = candidates[a];
                candidates[a] = candidates[b];
                candidates[b] = tmp;
            }
        }
    }

    for (int c = 0; c < num_cands && num_sel < 4; ++c) {
        out_selected_nodes[num_sel++] = candidates[c];
    }

    *out_num_selected = num_sel;

    /* 5. Construct 4x4 causal attention mask */
    memset(out_causal_mask, 0, 16 * sizeof(float));
    for (int r = 0; r < num_sel; ++r) {
        int u = out_selected_nodes[r];
        for (int c = 0; c < num_sel; ++c) {
            int v = out_selected_nodes[c];
            int curr = u;
            int is_anc = 0;
            while (curr >= 0 && curr < num_nodes) {
                if (curr == v) {
                    is_anc = 1;
                    break;
                }
                if (curr == 0) break;
                curr = parent_indices[curr];
            }
            if (is_anc) {
                out_causal_mask[r * 4 + c] = 1.0f;
            }
        }
    }
}
