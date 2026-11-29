#include "sweep_isa.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_K 16

static inline void update_topk_slot(
    float val, int idx, int k,
    float* top_vals, int* top_idxs,
    float* current_min, int* min_slot
) {
    if (val > *current_min) {
        top_vals[*min_slot] = val;
        top_idxs[*min_slot] = idx;
        float m = top_vals[0];
        int ms = 0;
        for (int s = 1; s < k; ++s) {
            if (top_vals[s] < m) {
                m = top_vals[s];
                ms = s;
            }
        }
        *current_min = m;
        *min_slot = ms;
    }
}

/* Cross-ISA Vectorized Top-K Selection and Shannon Entropy Calculation */
SWEEP_KERNEL_EXPORT void synaptic_topk_entropy_avx2(
    const float* SWEEP_RESTRICT logits,
    int vocab_size,
    int k,
    int* SWEEP_RESTRICT out_indices,
    float* SWEEP_RESTRICT out_probs,
    float* SWEEP_RESTRICT out_entropy,
    float* SWEEP_RESTRICT out_margin
) {
    if (!logits || !out_indices || !out_probs || vocab_size <= 0 || k <= 0) return;
    if (k > MAX_K) k = MAX_K;
    if (k > vocab_size) k = vocab_size;

    float top_vals[MAX_K];
    int top_idxs[MAX_K];

    for (int i = 0; i < k; ++i) {
        top_vals[i] = -1e30f;
        top_idxs[i] = -1;
    }
    float current_min = -1e30f;
    int min_slot = 0;
    int i = 0;

#if defined(SWEEP_HAS_AVX2)
    int unroll_limit = vocab_size - 8;
    for (; i <= unroll_limit; i += 8) {
        __m256 v_logits = _mm256_loadu_ps(&logits[i]);
        __m256 v_min = _mm256_set1_ps(current_min);
        __m256 v_cmp = _mm256_cmp_ps(v_logits, v_min, _CMP_GT_OQ);
        int mask = _mm256_movemask_ps(v_cmp);
        if (SWEEP_LIKELY(mask == 0)) {
            continue;
        }
        for (int lane = 0; lane < 8; ++lane) {
            if (mask & (1 << lane)) {
                update_topk_slot(logits[i + lane], i + lane, k, top_vals, top_idxs, &current_min, &min_slot);
            }
        }
    }
#elif defined(SWEEP_HAS_NEON)
    int unroll_limit = vocab_size - 4;
    for (; i <= unroll_limit; i += 4) {
        float32x4_t v_logits = vld1q_f32(&logits[i]);
        float32x4_t v_min = vdupq_n_f32(current_min);
        uint32x4_t v_cmp = vcgtq_f32(v_logits, v_min);
        if (SWEEP_LIKELY(vmaxvq_u32(v_cmp) == 0)) {
            continue;
        }
        for (int lane = 0; lane < 4; ++lane) {
            update_topk_slot(logits[i + lane], i + lane, k, top_vals, top_idxs, &current_min, &min_slot);
        }
    }
#endif

    /* Scalar tail (and full path on scalar CPUs) */
    for (; i < vocab_size; ++i) {
        float val = logits[i];
        if (!isnan(val)) {
            update_topk_slot(val, i, k, top_vals, top_idxs, &current_min, &min_slot);
        }
    }

    /* Descending sort over small k <= 16 */
    for (int a = 0; a < k - 1; ++a) {
        int best_idx = a;
        for (int b = a + 1; b < k; ++b) {
            if (top_vals[b] > top_vals[best_idx]) {
                best_idx = b;
            }
        }
        if (best_idx != a) {
            float tmp_v = top_vals[a];
            top_vals[a] = top_vals[best_idx];
            top_vals[best_idx] = tmp_v;

            int tmp_i = top_idxs[a];
            top_idxs[a] = top_idxs[best_idx];
            top_idxs[best_idx] = tmp_i;
        }
    }

    /* Numerically stable Softmax over top-k */
    float max_val = top_vals[0];
    float sum_exp = 0.0f;
    for (int a = 0; a < k; ++a) {
        float e = expf(top_vals[a] - max_val);
        top_vals[a] = e;
        sum_exp += e;
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : (1.0f / (float)k);
    float entropy = 0.0f;
    for (int a = 0; a < k; ++a) {
        float p = (sum_exp > 0.0f) ? (top_vals[a] * inv_sum) : inv_sum;
        out_probs[a] = p;
        out_indices[a] = top_idxs[a];
        if (p > 1e-12f) {
            entropy -= p * log2f(p);
        }
    }

    if (out_entropy) *out_entropy = entropy;
    if (out_margin) {
        *out_margin = (k >= 2) ? (out_probs[0] - out_probs[1]) : 1.0f;
    }
}
