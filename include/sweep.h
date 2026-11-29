/*
 * SWEEP: Single-pass Wavefront Entropy-gated Execution Pipeline
 * Native C Application Programming Interface (API)
 *
 * Target: Universal Autoregressive LLMs (GGUF) across CPU (x86_64/ARM64) & GPUs
 * Author: Umberto Altieri
 * License: MIT
 */

#ifndef SWEEP_H
#define SWEEP_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#if defined(_WIN32)
  #if defined(SWEEP_BUILD_DLL)
    #define SWEEP_API __declspec(dllexport)
  #else
    #define SWEEP_API __declspec(dllimport)
  #endif
#else
  #define SWEEP_API __attribute__((visibility("default")))
#endif

/* Data Types */
typedef int32_t sweep_token_t;
typedef struct sweep_engine sweep_engine_t;

/* Engine Configuration */
typedef struct {
    const char* model_path;          /* Path to GGUF model file */
    int32_t     n_gpu_layers;        /* 0 for CPU-only, -1 or 99+ for full GPU offload */
    int32_t     n_threads;           /* CPU computation threads (0 = auto) */
    int32_t     n_ctx;               /* Maximum context length (e.g. 2048, 4096) */
    int32_t     wavefront_k;         /* Wavefront batch size (1..8, default: 4) */
    float       entropy_threshold;   /* Shannon entropy gate threshold (default: 0.55) */
    float       margin_threshold;    /* Top-1 vs Top-2 margin threshold (default: 0.60) */
    bool        verbose;             /* Enable detailed engine telemetry logs */
} sweep_config_t;

/* Performance Telemetry */
typedef struct {
    double  tokens_per_second;       /* Overall generation speed */
    double  acceptance_rate;         /* Speculative acceptance rate alpha [0.0 - 1.0] */
    int32_t total_tokens_generated;  /* Total tokens produced */
    int32_t total_wavefront_sweeps;  /* Total DRAM sweeps executed */
    int32_t speculative_accepted;    /* Accepted candidate tokens */
    int32_t speculative_proposed;    /* Proposed candidate tokens */
    double  elapsed_seconds;         /* Total execution time in seconds */
} sweep_stats_t;

/* Callback signature for streaming generation (return false to stop early) */
typedef bool (*sweep_token_callback_t)(sweep_token_t token, const char* piece, void* user_data);

SWEEP_API sweep_config_t sweep_default_config(void);
SWEEP_API sweep_engine_t* sweep_create(const sweep_config_t* config);
SWEEP_API void sweep_free(sweep_engine_t* engine);

SWEEP_API int32_t sweep_tokenize(
    sweep_engine_t* engine,
    const char* text,
    sweep_token_t* out_tokens,
    int32_t max_tokens
);

SWEEP_API int32_t sweep_token_to_piece(
    sweep_engine_t* engine,
    sweep_token_t token,
    char* out_piece,
    int32_t max_len
);

SWEEP_API int32_t sweep_generate(
    sweep_engine_t* engine,
    const char* prompt,
    int32_t max_new_tokens,
    sweep_token_callback_t callback,
    void* user_data
);

SWEEP_API void sweep_get_stats(
    sweep_engine_t* engine,
    sweep_stats_t* out_stats
);

SWEEP_API const char* sweep_version(void);
SWEEP_API const char* sweep_isa(void);

#ifdef __cplusplus
}
#endif

#endif /* SWEEP_H */
