// ==============================================================================
// SWEEP: Multi-Architecture CUDA Kernel for In-VRAM Top-K & Shannon Entropy
// Compatible with NVIDIA Turing (SM 7.5), Ampere (SM 8.x), Ada (SM 8.9),
// Hopper (SM 9.0), and Blackwell (SM 10.0 / 12.0), plus Jetson Orin (SM 8.7).
// ==============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define WARP_SIZE 32
#define MAX_TOP_K 16
#define MAX_BLOCKS 128
#define BLOCK_SIZE 256

#ifdef _WIN32
  #define CUDA_EXPORT extern "C" __declspec(dllexport)
#else
  #define CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Stage 1: Grid scan across vocabulary - each block finds its local top-K
__global__ void sweep_topk_stage1_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    int k,
    float* __restrict__ block_top_vals,
    int*   __restrict__ block_top_idxs
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    __shared__ float s_max_vals[32];
    __shared__ float s_top_vals[MAX_TOP_K];
    __shared__ int   s_top_idxs[MAX_TOP_K];

    // Each thread finds its local maximum across its strided elements;
    // for k <= 16 across >=256 threads per block, keeping per-thread top-1
    // in strided partitions works cleanly unless two top-K tokens collide
    // on the same thread; handle top-2 per thread to reduce collision risk.
    float my_val = -1e30f;
    int my_idx = -1;

    int stride = gridDim.x * blockDim.x;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (!isnan(v) && v > my_val) {
            my_val = v;
            my_idx = i;
        }
    }

    for (int step = 0; step < k; ++step) {
        float step_max = my_val;
        int step_idx = my_idx;

        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffffu, step_max, offset);
            int other_idx = __shfl_down_sync(0xffffffffu, step_idx, offset);
            if (other_val > step_max) {
                step_max = other_val;
                step_idx = other_idx;
            }
        }

        if (lane == 0) {
            s_max_vals[warp_id] = step_max;
        }
        __syncthreads();

        if (tid == 0) {
            float best_v = s_max_vals[0];
            int best_w = 0;
            for (int w = 1; w < num_warps; ++w) {
                if (s_max_vals[w] > best_v) {
                    best_v = s_max_vals[w];
                    best_w = w;
                }
            }
            s_top_vals[step] = best_v;
            s_top_idxs[step] = best_w;
        }
        __syncthreads();

        int win_warp = s_top_idxs[step];
        if (warp_id == win_warp && my_val == s_top_vals[step]) {
            s_top_idxs[step] = my_idx;
            my_val = -1e30f;
        }
        __syncthreads();
    }

    if (tid < k) {
        block_top_vals[bid * k + tid] = s_top_vals[tid];
        block_top_idxs[bid * k + tid] = s_top_idxs[tid];
    }
}

// Stage 2: Finalize global Top-K, Softmax, Shannon entropy, and margin
__global__ void sweep_topk_stage2_kernel(
    const float* __restrict__ block_top_vals,
    const int*   __restrict__ block_top_idxs,
    int num_blocks,
    int k,
    int*   __restrict__ out_indices,
    float* __restrict__ out_probs,
    float* __restrict__ out_entropy,
    float* __restrict__ out_margin
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    float top_vals[MAX_TOP_K];
    int   top_idxs[MAX_TOP_K];
    for (int i = 0; i < k; ++i) {
        top_vals[i] = -1e30f;
        top_idxs[i] = -1;
    }

    int total_cands = num_blocks * k;
    for (int c = 0; c < total_cands; ++c) {
        float val = block_top_vals[c];
        int idx = block_top_idxs[c];
        if (idx < 0) continue;

        bool dup = false;
        for (int a = 0; a < k; ++a) {
            if (top_idxs[a] == idx) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        if (val > top_vals[k - 1]) {
            top_vals[k - 1] = val;
            top_idxs[k - 1] = idx;
            for (int j = k - 1; j > 0 && top_vals[j] > top_vals[j - 1]; --j) {
                float tv = top_vals[j]; top_vals[j] = top_vals[j - 1]; top_vals[j - 1] = tv;
                int   ti = top_idxs[j]; top_idxs[j] = top_idxs[j - 1]; top_idxs[j - 1] = ti;
            }
        }
    }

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

static int get_adaptive_num_blocks(int vocab_size) {
    int dev = 0;
    int sm_count = 16;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    }
    int blocks = sm_count * 2;
    if (blocks < 8) blocks = 8;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    int max_useful = (vocab_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (max_useful < 1) max_useful = 1;
    if (blocks > max_useful) blocks = max_useful;
    return blocks;
}

CUDA_EXPORT int sweep_topk_entropy_cuda_device(
    const float* d_logits,
    int vocab_size,
    int k,
    int*   d_out_indices,
    float* d_out_probs,
    float* d_out_entropy,
    float* d_out_margin,
    float* d_scratch_vals,
    int*   d_scratch_idxs,
    cudaStream_t stream
) {
    if (!d_logits || vocab_size <= 0 || k <= 0) return -1;
    if (k > MAX_TOP_K) k = MAX_TOP_K;
    if (k > vocab_size) k = vocab_size;

    int num_blocks = get_adaptive_num_blocks(vocab_size);
    sweep_topk_stage1_kernel<<<num_blocks, BLOCK_SIZE, 0, stream>>>(
        d_logits, vocab_size, k, d_scratch_vals, d_scratch_idxs
    );
    sweep_topk_stage2_kernel<<<1, 1, 0, stream>>>(
        d_scratch_vals, d_scratch_idxs, num_blocks, k,
        d_out_indices, d_out_probs, d_out_entropy, d_out_margin
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

CUDA_EXPORT int sweep_topk_entropy_cuda_host(
    const float* h_logits,
    int vocab_size,
    int k,
    int*   h_out_indices,
    float* h_out_probs,
    float* h_out_entropy,
    float* h_out_margin
) {
    if (!h_logits || vocab_size <= 0 || k <= 0) return -1;
    if (k > MAX_TOP_K) k = MAX_TOP_K;
    if (k > vocab_size) k = vocab_size;

    float* d_logits = nullptr;
    float* d_svals = nullptr;
    int*   d_sidxs = nullptr;
    int*   d_idx = nullptr;
    float* d_probs = nullptr;
    float* d_ent = nullptr;
    float* d_mar = nullptr;

    cudaError_t err = cudaMalloc(&d_logits, (size_t)vocab_size * sizeof(float));
    if (err != cudaSuccess) return -10;

    cudaMalloc(&d_svals, (size_t)MAX_BLOCKS * k * sizeof(float));
    cudaMalloc(&d_sidxs, (size_t)MAX_BLOCKS * k * sizeof(int));
    cudaMalloc(&d_idx,   (size_t)k * sizeof(int));
    cudaMalloc(&d_probs, (size_t)k * sizeof(float));
    cudaMalloc(&d_ent,   sizeof(float));
    cudaMalloc(&d_mar,   sizeof(float));

    cudaMemcpy(d_logits, h_logits, (size_t)vocab_size * sizeof(float), cudaMemcpyHostToDevice);
    int rc = sweep_topk_entropy_cuda_device(
        d_logits, vocab_size, k, d_idx, d_probs, d_ent, d_mar, d_svals, d_sidxs, 0
    );
    cudaDeviceSynchronize();

    if (rc == 0) {
        if (h_out_indices) cudaMemcpy(h_out_indices, d_idx, (size_t)k * sizeof(int), cudaMemcpyDeviceToHost);
        if (h_out_probs)   cudaMemcpy(h_out_probs, d_probs, (size_t)k * sizeof(float), cudaMemcpyDeviceToHost);
        if (h_out_entropy) cudaMemcpy(h_out_entropy, d_ent, sizeof(float), cudaMemcpyDeviceToHost);
        if (h_out_margin)  cudaMemcpy(h_out_margin, d_mar, sizeof(float), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_logits); cudaFree(d_svals); cudaFree(d_sidxs);
    cudaFree(d_idx); cudaFree(d_probs); cudaFree(d_ent); cudaFree(d_mar);
    return rc;
}
