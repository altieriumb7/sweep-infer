#include "sweep_isa.h"
#include <stdint.h>

static inline float dot_f32(const float* SWEEP_RESTRICT a, const float* SWEEP_RESTRICT b, int D) {
    int j = 0;
    float sum = 0.0f;

#if defined(SWEEP_HAS_AVX2)
    __m256 v_acc0 = _mm256_setzero_ps();
    __m256 v_acc1 = _mm256_setzero_ps();
    int unroll_limit = D - 16;
    for (; j <= unroll_limit; j += 16) {
        __m256 vx0 = _mm256_loadu_ps(a + j);
        __m256 vw0 = _mm256_loadu_ps(b + j);
        v_acc0 = _mm256_fmadd_ps(vx0, vw0, v_acc0);

        __m256 vx1 = _mm256_loadu_ps(a + j + 8);
        __m256 vw1 = _mm256_loadu_ps(b + j + 8);
        v_acc1 = _mm256_fmadd_ps(vx1, vw1, v_acc1);
    }
    v_acc0 = _mm256_add_ps(v_acc0, v_acc1);
    for (; j <= D - 8; j += 8) {
        v_acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), v_acc0);
    }
    __m128 v_hi = _mm256_extractf128_ps(v_acc0, 1);
    __m128 v_lo = _mm256_castps256_ps128(v_acc0);
    __m128 v_sum = _mm_add_ps(v_lo, v_hi);
    v_sum = _mm_hadd_ps(v_sum, v_sum);
    v_sum = _mm_hadd_ps(v_sum, v_sum);
    sum = _mm_cvtss_f32(v_sum);
#elif defined(SWEEP_HAS_NEON)
    float32x4_t v_acc0 = vdupq_n_f32(0.0f);
    float32x4_t v_acc1 = vdupq_n_f32(0.0f);
    int unroll_limit = D - 8;
    for (; j <= unroll_limit; j += 8) {
        v_acc0 = vfmaq_f32(v_acc0, vld1q_f32(a + j), vld1q_f32(b + j));
        v_acc1 = vfmaq_f32(v_acc1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    }
    v_acc0 = vaddq_f32(v_acc0, v_acc1);
    for (; j <= D - 4; j += 4) {
        v_acc0 = vfmaq_f32(v_acc0, vld1q_f32(a + j), vld1q_f32(b + j));
    }
    sum = vaddvq_f32(v_acc0);
#endif

    for (; j < D; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

SWEEP_KERNEL_EXPORT void synaptic_column_avx2_forward(
    const float* SWEEP_RESTRICT x,
    const float* SWEEP_RESTRICT W_centroids,
    const float* SWEEP_RESTRICT b_resting,
    float* SWEEP_RESTRICT out_potentials,
    int D,
    int num_columns,
    float v_threshold
) {
    if (!x || !W_centroids || !b_resting || !out_potentials || D <= 0 || num_columns <= 0) return;

    for (int c = 0; c < num_columns; ++c) {
        const float* W_row = W_centroids + (size_t)c * (size_t)D;
        float sum = dot_f32(x, W_row, D) + b_resting[c];
        out_potentials[c] = (sum >= v_threshold) ? sum : 0.0f;
    }
}
