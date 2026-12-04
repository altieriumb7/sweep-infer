/*
 * SWEEP: Single-pass Wavefront Entropy-gated Execution Pipeline
 * Cross-Platform Native C Implementation (Windows / Linux / macOS, x86_64 / ARM64)
 *
 * Dynamically resolves llama.cpp / ggml shared libraries at runtime so libsweep
 * compiles standalone on any architecture without hard link-time dependencies.
 *
 * Author: Umberto Altieri
 * License: MIT
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
  #define _POSIX_C_SOURCE 200809L
#endif

#include "sweep.h"
#include "sweep_isa.h"
#include "sweep_router.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  typedef HMODULE sweep_dl_t;
  #define sweep_dlopen(p)    LoadLibraryA(p)
  #define sweep_dlsym(h, s)  ((void*)GetProcAddress((h), (s)))
  #define sweep_dlclose(h)   FreeLibrary(h)
#else
  #include <dlfcn.h>
  #include <unistd.h>
  typedef void* sweep_dl_t;
  #define sweep_dlopen(p)    dlopen((p), RTLD_LAZY | RTLD_GLOBAL)
  #define sweep_dlsym(h, s)  dlsym((h), (s))
  #define sweep_dlclose(h)   dlclose(h)
#endif

/* Kernel declarations */
extern void synaptic_topk_entropy_avx2(
    const float* logits, int vocab_size, int k,
    int* out_indices, float* out_probs, float* out_entropy, float* out_margin
);

typedef struct sweep_ngram_table sweep_ngram_table_t;
extern sweep_ngram_table_t* sweep_ngram_create(void);
extern void sweep_ngram_free(sweep_ngram_table_t* tbl);
extern void sweep_ngram_insert(sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr, int32_t t_target);
extern int32_t sweep_ngram_query(const sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr);
extern void sweep_ngram_seed(sweep_ngram_table_t* tbl, const int32_t* tokens, int32_t n_tokens);

/* Opaque llama.cpp C types & oversized ABI-safe parameter buffers */
typedef void* llama_model_p;
typedef void* llama_context_p;
typedef void* llama_vocab_p;
typedef void* llama_memory_p;

typedef struct { uint8_t data[512]; } llama_params_buf_t;

typedef struct {
    int32_t   n_tokens;
    int32_t*  token;
    float*    embd;
    int32_t*  pos;
    int32_t*  n_seq_id;
    int32_t** seq_id;
    int8_t*   logits;
} llama_batch_t;

/* Function pointer table resolved dynamically from libllama / libggml */
typedef struct {
    sweep_dl_t libllama;
    sweep_dl_t libggml;
    void (*llama_backend_init)(void);
    void (*ggml_backend_load_all)(void);
    void (*ggml_backend_load_all_from_path)(const char*);
    llama_params_buf_t (*llama_model_default_params)(void);
    llama_params_buf_t (*llama_context_default_params)(void);
    llama_model_p (*llama_model_load_from_file)(const char*, llama_params_buf_t);
    void (*llama_model_free)(llama_model_p);
    llama_vocab_p (*llama_model_get_vocab)(llama_model_p);
    int32_t (*llama_vocab_n_tokens)(llama_vocab_p);
    bool (*llama_vocab_is_eog)(llama_vocab_p, int32_t);
    int32_t (*llama_vocab_eos)(llama_vocab_p);
    int32_t (*llama_vocab_eot)(llama_vocab_p);
    llama_context_p (*llama_init_from_model)(llama_model_p, llama_params_buf_t);
    void (*llama_free)(llama_context_p);
    llama_batch_t (*llama_batch_init)(int32_t, int32_t, int32_t);
    void (*llama_batch_free)(llama_batch_t);
    int32_t (*llama_decode)(llama_context_p, llama_batch_t);
    float* (*llama_get_logits)(llama_context_p);
    float* (*llama_get_logits_ith)(llama_context_p, int32_t);
    llama_memory_p (*llama_get_memory)(llama_context_p);
    bool (*llama_memory_seq_rm)(llama_memory_p, int32_t, int32_t, int32_t);
    bool (*llama_kv_self_seq_rm)(llama_context_p, int32_t, int32_t, int32_t);
    bool (*llama_kv_cache_seq_rm)(llama_context_p, int32_t, int32_t, int32_t);
    int32_t (*llama_tokenize)(llama_vocab_p, const char*, int32_t, int32_t*, int32_t, bool, bool);
    int32_t (*llama_token_to_piece)(llama_vocab_p, int32_t, char*, int32_t, int32_t, bool);
    int32_t (*llama_model_meta_val_str)(llama_model_p, const char*, char*, size_t);
    uint32_t (*llama_n_rs_seq)(llama_context_p);
} llama_api_t;

struct sweep_engine {
    sweep_config_t     config;
    llama_api_t        api;
    llama_model_p      model;
    llama_vocab_p      vocab;
    int32_t            vocab_size;
    int32_t            eos_tok;
    int32_t            eot_tok;
    bool               is_hybrid_recurrent;
    sweep_code_bank_t* code_bank;
    sweep_stats_t      last_stats;
};

static double get_time_sec(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int32_t default_cpu_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int32_t n = (int32_t)(si.dwNumberOfProcessors / 2);
    return n > 0 ? n : 4;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 1) ? (int32_t)(n / 2 > 0 ? n / 2 : n) : 4;
#endif
}

static bool load_llama_runtime(llama_api_t* api) {
    memset(api, 0, sizeof(*api));
    const char* env_lib = getenv("SWEEP_LLAMA_LIB");
    if (!env_lib) env_lib = getenv("LLAMA_CPP_LIB");

    const char* candidates[16];
    int nc = 0;
    if (env_lib && env_lib[0]) candidates[nc++] = env_lib;
#if defined(_WIN32)
    candidates[nc++] = "libllama.dll";
    candidates[nc++] = "llama.dll";
#elif defined(__APPLE__)
    candidates[nc++] = "libllama.dylib";
    candidates[nc++] = "/opt/homebrew/lib/libllama.dylib";
    candidates[nc++] = "/usr/local/lib/libllama.dylib";
#else
    candidates[nc++] = "libllama.so";
    candidates[nc++] = "/usr/local/lib/libllama.so";
    candidates[nc++] = "/usr/local/lib/ollama/libllama.so";
    candidates[nc++] = "/usr/lib/ollama/libllama.so";
#endif

    for (int i = 0; i < nc; ++i) {
        api->libllama = sweep_dlopen(candidates[i]);
        if (api->libllama) break;
    }
    if (!api->libllama) return false;

    #define LOAD_SYM(name) *(void**)(&api->name) = sweep_dlsym(api->libllama, #name)
    LOAD_SYM(llama_backend_init);
    LOAD_SYM(llama_model_default_params);
    LOAD_SYM(llama_context_default_params);
    LOAD_SYM(llama_model_load_from_file);
    LOAD_SYM(llama_model_free);
    LOAD_SYM(llama_model_get_vocab);
    LOAD_SYM(llama_vocab_n_tokens);
    LOAD_SYM(llama_vocab_is_eog);
    LOAD_SYM(llama_vocab_eos);
    LOAD_SYM(llama_vocab_eot);
    LOAD_SYM(llama_init_from_model);
    LOAD_SYM(llama_free);
    LOAD_SYM(llama_batch_init);
    LOAD_SYM(llama_batch_free);
    LOAD_SYM(llama_decode);
    LOAD_SYM(llama_get_logits);
    LOAD_SYM(llama_get_logits_ith);
    LOAD_SYM(llama_get_memory);
    LOAD_SYM(llama_memory_seq_rm);
    LOAD_SYM(llama_kv_self_seq_rm);
    LOAD_SYM(llama_kv_cache_seq_rm);
    LOAD_SYM(llama_tokenize);
    LOAD_SYM(llama_token_to_piece);
    LOAD_SYM(llama_model_meta_val_str);
    LOAD_SYM(llama_n_rs_seq);
    #undef LOAD_SYM

    if (!api->llama_model_load_from_file || !api->llama_init_from_model ||
        !api->llama_decode || !api->llama_tokenize || !api->llama_token_to_piece) {
        sweep_dlclose(api->libllama);
        api->libllama = NULL;
        return false;
    }

    if (api->llama_backend_init) api->llama_backend_init();
    return true;
}

static void set_model_n_gpu_layers(llama_params_buf_t* mp, int32_t ngl) {
    int32_t* ints = (int32_t*)mp->data;
    /* Modern llama.cpp: two pointers (16 bytes -> ints[4]), split_mode at ints[5] == 1 */
    if (ints[0] == 0 && ints[1] == 0 && ints[2] == 0 && ints[3] == 0 && ints[5] == 1) {
        ints[4] = (ngl < 0) ? 999 : ngl;
    } else if (ints[1] == 1 || ints[1] == 0) {
        /* Legacy llama.cpp: n_gpu_layers at ints[0] */
        ints[0] = (ngl < 0) ? 999 : ngl;
    } else {
        ints[4] = (ngl < 0) ? 999 : ngl;
    }
}

static void set_ctx_params(llama_params_buf_t* cp, int32_t n_ctx, int32_t n_threads, int32_t n_rs_seq) {
    int32_t* ints = (int32_t*)cp->data;
    /* Locate n_ctx (default 512) and n_batch (default 2048) */
    if (ints[0] == 512 && ints[1] == 2048) {
        ints[0] = n_ctx;
        ints[1] = 2048;
    } else {
        ints[0] = n_ctx;
    }
    if (n_rs_seq > 0 && ints[3] == 1 && ints[4] == 0) {
        ints[4] = n_rs_seq;
    }
    /* Locate paired (n_threads, n_threads_batch) */
    for (int i = 4; i < 16; ++i) {
        if (ints[i] > 0 && ints[i] == ints[i + 1] && ints[i] <= 64) {
            ints[i] = n_threads;
            ints[i + 1] = n_threads;
            break;
        }
    }
}

static bool is_eog_token(const sweep_engine_t* e, int32_t tok) {
    if (tok < 0) return true;
    if (e->api.llama_vocab_is_eog) return e->api.llama_vocab_is_eog(e->vocab, tok);
    if (tok == e->eos_tok || tok == e->eot_tok) return true;
    return (tok == 2 || tok == 128001 || tok == 128009 || tok == 151643 || tok == 151645);
}

static bool kv_rollback(const sweep_engine_t* e, llama_context_p ctx, int32_t p0) {
    if (e->api.llama_get_memory && e->api.llama_memory_seq_rm) {
        llama_memory_p mem = e->api.llama_get_memory(ctx);
        if (mem) return e->api.llama_memory_seq_rm(mem, 0, p0, -1);
    }
    if (e->api.llama_kv_self_seq_rm) {
        return e->api.llama_kv_self_seq_rm(ctx, 0, p0, -1);
    } else if (e->api.llama_kv_cache_seq_rm) {
        return e->api.llama_kv_cache_seq_rm(ctx, 0, p0, -1);
    }
    return false;
}

static bool detect_hybrid_arch(const sweep_engine_t* e) {
    if (!e->api.llama_model_meta_val_str || !e->model) return false;
    char arch[64] = {0};
    if (e->api.llama_model_meta_val_str(e->model, "general.architecture", arch, sizeof(arch)) <= 0) {
        return false;
    }
    return (
        strcmp(arch, "qwen35") == 0 || strcmp(arch, "qwen35moe") == 0 ||
        strcmp(arch, "mamba") == 0 || strcmp(arch, "mamba2") == 0 ||
        strcmp(arch, "rwkv6") == 0 || strcmp(arch, "rwkv7") == 0 ||
        strcmp(arch, "jamba") == 0 || strcmp(arch, "lfm2") == 0 ||
        strcmp(arch, "granitehybrid") == 0 || strcmp(arch, "nemotron_h") == 0
    );
}

SWEEP_API sweep_config_t sweep_default_config(void) {
    sweep_config_t cfg;
    cfg.model_path = NULL;
    cfg.n_gpu_layers = 0;
    cfg.n_threads = 0;
    cfg.n_ctx = 2048;
    cfg.wavefront_k = 4;
    cfg.entropy_threshold = 0.55f;
    cfg.margin_threshold = 0.60f;
    cfg.verbose = false;
    return cfg;
}

SWEEP_API const char* sweep_version(void) {
    return "SWEEP 2.2.0 (Universal Cross-Architecture Wavefront Engine)";
}

SWEEP_API const char* sweep_isa(void) {
    return sweep_isa_name();
}

static int32_t sweep_cb_tokenize(void* ud, const char* text, int32_t* out_toks, int32_t max_toks) {
    sweep_engine_t* e = (sweep_engine_t*)ud;
    if (!e || !e->vocab || !text || !out_toks || max_toks <= 0) return 0;
    int32_t n = e->api.llama_tokenize(e->vocab, text, (int32_t)strlen(text), out_toks, max_toks, false, false);
    return (n > 0) ? n : 0;
}

static int32_t sweep_cb_piece(void* ud, int32_t tok, char* buf, int32_t buf_cap) {
    sweep_engine_t* e = (sweep_engine_t*)ud;
    if (!e || !e->vocab || !buf || buf_cap <= 1) return 0;
    int32_t n = e->api.llama_token_to_piece(e->vocab, tok, buf, buf_cap - 1, 0, false);
    if (n < 0) {
        buf[0] = '\0';
        return 0;
    }
    if (n >= buf_cap) n = buf_cap - 1;
    buf[n] = '\0';
    return n;
}

static bool sweep_cb_is_eog(void* ud, int32_t tok) {
    return is_eog_token((const sweep_engine_t*)ud, tok);
}

SWEEP_API sweep_engine_t* sweep_create(const sweep_config_t* config) {
    if (!config || !config->model_path) return NULL;

    sweep_engine_t* engine = (sweep_engine_t*)calloc(1, sizeof(sweep_engine_t));
    if (!engine) return NULL;
    engine->config = *config;
    if (engine->config.n_threads <= 0) engine->config.n_threads = default_cpu_threads();
    if (engine->config.n_ctx <= 0) engine->config.n_ctx = 2048;
    if (engine->config.wavefront_k < 1) engine->config.wavefront_k = 1;
    if (engine->config.wavefront_k > 8) engine->config.wavefront_k = 8;

    if (!load_llama_runtime(&engine->api)) {
        free(engine);
        return NULL;
    }

    llama_params_buf_t mp = engine->api.llama_model_default_params();
    set_model_n_gpu_layers(&mp, engine->config.n_gpu_layers);

    engine->model = engine->api.llama_model_load_from_file(engine->config.model_path, mp);
    if (!engine->model) {
        sweep_dlclose(engine->api.libllama);
        free(engine);
        return NULL;
    }

    engine->vocab = engine->api.llama_model_get_vocab
        ? engine->api.llama_model_get_vocab(engine->model)
        : engine->model;
    engine->vocab_size = engine->api.llama_vocab_n_tokens(engine->vocab);
    engine->eos_tok = engine->api.llama_vocab_eos ? engine->api.llama_vocab_eos(engine->vocab) : 2;
    engine->eot_tok = engine->api.llama_vocab_eot ? engine->api.llama_vocab_eot(engine->vocab) : -1;
    engine->is_hybrid_recurrent = detect_hybrid_arch(engine);
    engine->code_bank = sweep_code_bank_create(sweep_cb_tokenize, sweep_cb_piece, engine);
    return engine;
}

SWEEP_API void sweep_free(sweep_engine_t* engine) {
    if (!engine) return;
    if (engine->code_bank) {
        sweep_code_bank_free(engine->code_bank);
        engine->code_bank = NULL;
    }
    if (engine->model && engine->api.llama_model_free) {
        engine->api.llama_model_free(engine->model);
    }
    if (engine->api.libllama) {
        sweep_dlclose(engine->api.libllama);
    }
    free(engine);
}

SWEEP_API int32_t sweep_tokenize(
    sweep_engine_t* engine, const char* text, sweep_token_t* out_tokens, int32_t max_tokens
) {
    if (!engine || !text || !out_tokens || max_tokens <= 0) return -1;
    return engine->api.llama_tokenize(
        engine->vocab, text, (int32_t)strlen(text), out_tokens, max_tokens, true, true
    );
}

SWEEP_API int32_t sweep_token_to_piece(
    sweep_engine_t* engine, sweep_token_t token, char* out_piece, int32_t max_len
) {
    if (!engine || !out_piece || max_len <= 0) return -1;
    int32_t n = engine->api.llama_token_to_piece(engine->vocab, token, out_piece, max_len - 1, 0, false);
    if (n >= 0 && n < max_len) {
        out_piece[n] = '\0';
    } else if (n < 0) {
        out_piece[0] = '\0';
    }
    return n;
}

SWEEP_API int32_t sweep_generate(
    sweep_engine_t* engine, const char* prompt, int32_t max_new_tokens,
    sweep_token_callback_t callback, void* user_data
) {
    if (!engine || !prompt || max_new_tokens <= 0) return -1;

    double t0 = get_time_sec();
    memset(&engine->last_stats, 0, sizeof(sweep_stats_t));

    int32_t cap = (int32_t)strlen(prompt) + 256;
    sweep_token_t* prompt_toks = (sweep_token_t*)malloc((size_t)cap * sizeof(sweep_token_t));
    if (!prompt_toks) return -2;

    int32_t n_prompt = engine->api.llama_tokenize(
        engine->vocab, prompt, (int32_t)strlen(prompt), prompt_toks, cap, true, true
    );
    if (n_prompt < 0) {
        cap = -n_prompt + 16;
        sweep_token_t* resized = (sweep_token_t*)realloc(prompt_toks, (size_t)cap * sizeof(sweep_token_t));
        if (!resized) { free(prompt_toks); return -2; }
        prompt_toks = resized;
        n_prompt = engine->api.llama_tokenize(
            engine->vocab, prompt, (int32_t)strlen(prompt), prompt_toks, cap, true, true
        );
    }
    if (n_prompt <= 0) { free(prompt_toks); return -3; }

    int32_t max_k = engine->config.wavefront_k;
    if (max_k < 1) max_k = 1;
    if (max_k > 8) max_k = 8;

    int32_t req_rs_seq = (engine->is_hybrid_recurrent && max_k > 1 && engine->api.llama_n_rs_seq) ? (max_k > 4 ? max_k : 4) : 0;
    llama_params_buf_t cp = engine->api.llama_context_default_params();
    set_ctx_params(&cp, engine->config.n_ctx, engine->config.n_threads, req_rs_seq);
    llama_context_p ctx = engine->api.llama_init_from_model(engine->model, cp);
    if (!ctx) { free(prompt_toks); return -4; }

    sweep_router_t* router = sweep_router_create(
        engine->code_bank,
        sweep_cb_tokenize,
        sweep_cb_piece,
        sweep_cb_is_eog,
        engine,
        prompt_toks,
        n_prompt,
        prompt
    );

    /* Prefill prompt in chunks of 512 */
    const int32_t CHUNK = 512;
    for (int32_t off = 0; off < n_prompt; off += CHUNK) {
        int32_t len = (n_prompt - off > CHUNK) ? CHUNK : (n_prompt - off);
        llama_batch_t pb = engine->api.llama_batch_init(len, 0, 1);
        for (int32_t i = 0; i < len; ++i) {
            pb.token[i] = prompt_toks[off + i];
            pb.pos[i] = off + i;
            pb.n_seq_id[i] = 1;
            pb.seq_id[i][0] = 0;
            pb.logits[i] = (off + i == n_prompt - 1) ? 1 : 0;
        }
        pb.n_tokens = len;
        int32_t rc = engine->api.llama_decode(ctx, pb);
        engine->api.llama_batch_free(pb);
        if (rc != 0) {
            sweep_router_free(router);
            engine->api.llama_free(ctx);
            free(prompt_toks);
            return -5;
        }
    }

    int32_t top_idx[8];
    float   top_prob[8];
    float   H_local = 10.0f, margin = 0.0f;
    float   prev_H = 10.0f, ema_surprisal = 0.5f, ema_accept = 0.5f;
    int32_t sweeps_done = 0;
    bool    has_prev_H = false;
    bool    in_think = false;
    bool    hybrid_gpu = engine->is_hybrid_recurrent && (engine->config.n_gpu_layers > 0);
    if (strstr(prompt, "<think>") != NULL) {
        const char* last_open = strstr(prompt, "<think>");
        const char* last_close = strstr(prompt, "</think>");
        in_think = (last_close == NULL || last_open > last_close);
    }
    float*  logits = engine->api.llama_get_logits(ctx);
    synaptic_topk_entropy_avx2(logits, engine->vocab_size, 5, top_idx, top_prob, &H_local, &margin);

    int32_t next_tok = top_idx[0];
    int32_t curr_pos = n_prompt;
    int32_t generated = 0;
    int32_t sweeps = 0, proposed = 0, accepted = 0;

    llama_batch_t batch = engine->api.llama_batch_init(max_k + 2, 0, 1);
    char piece_buf[256];
    int32_t draft_buf[16];
    bool stop_requested = false;
    bool can_speculate = engine->is_hybrid_recurrent
        ? (engine->api.llama_n_rs_seq && engine->api.llama_n_rs_seq(ctx) > 0)
        : true;

    while (generated < max_new_tokens && curr_pos < engine->config.n_ctx && !stop_requested) {
        if (is_eog_token(engine, next_tok)) break;

        int32_t draft_len = 0;
        float delta_H = has_prev_H ? (H_local - prev_H) : 0.0f;
        prev_H = H_local;
        has_prev_H = true;

        int32_t cur_k = max_k;
        if (sweeps_done >= 2) {
            if (hybrid_gpu) {
                if (ema_accept < 0.15f) cur_k = 1;
                else if (ema_accept < 0.35f) cur_k = (max_k < 2) ? max_k : 2;
                else if (ema_accept < 0.55f) cur_k = (max_k < 4) ? max_k : 4;
            } else {
                if (ema_accept < 0.12f) cur_k = 1;
                else if (ema_accept < 0.25f) cur_k = (max_k < 2) ? max_k : 2;
                else if (ema_accept < 0.45f) cur_k = (max_k < 4) ? max_k : 4;
                else if (ema_accept < 0.65f) cur_k = (max_k < 6) ? max_k : 6;
            }
        }
        if (cur_k > 1 && ema_surprisal > 0.85f && delta_H > 0.20f) {
            cur_k = (cur_k / 2 > 1) ? (cur_k / 2) : 1;
        }

        float base_mod_cap = hybrid_gpu ? 0.85f : ((engine->config.n_gpu_layers > 0) ? 1.00f : 1.35f);
        bool hard_gate = (H_local < engine->config.entropy_threshold) && (margin >= engine->config.margin_threshold);
        bool moderate_gate = (!hard_gate) && !(hybrid_gpu && in_think) && (H_local < base_mod_cap) && (delta_H <= 0.15f);
        bool gate_open = can_speculate &&
                         (router != NULL) &&
                         (cur_k > 1) &&
                         (hard_gate || moderate_gate) &&
                         (generated + 2 <= max_new_tokens) &&
                         (curr_pos + 2 < engine->config.n_ctx);

        if (gate_open) {
            int32_t rem_gen = max_new_tokens - generated - 1;
            int32_t rem_ctx = engine->config.n_ctx - curr_pos - 1;
            int32_t max_draft = cur_k - 1;
            if (rem_gen < max_draft) max_draft = rem_gen;
            if (rem_ctx < max_draft) max_draft = rem_ctx;
            if (max_draft > 16) max_draft = 16;
            if (max_draft > 0) {
                draft_len = sweep_router_project_ex(router, next_tok, draft_buf, max_draft, moderate_gate);
                if (hybrid_gpu && (moderate_gate || in_think) && draft_len < 2) {
                    draft_len = 0;
                }
            }
        }

        int32_t b_n = 1 + draft_len;
        batch.token[0] = next_tok;
        batch.pos[0] = curr_pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        for (int32_t j = 0; j < draft_len; ++j) {
            batch.token[1 + j] = draft_buf[j];
            batch.pos[1 + j] = curr_pos + 1 + j;
            batch.n_seq_id[1 + j] = 1;
            batch.seq_id[1 + j][0] = 0;
            batch.logits[1 + j] = 1;
        }
        batch.n_tokens = b_n;

        if (engine->api.llama_decode(ctx, batch) != 0) break;
        sweeps++;
        proposed += draft_len;

        /* Emit confirmed next_tok */
        if (router) sweep_router_observe(router, next_tok);
        sweep_token_to_piece(engine, next_tok, piece_buf, sizeof(piece_buf));
        if (strstr(piece_buf, "<think>") != NULL) in_think = true;
        else if (strstr(piece_buf, "</think>") != NULL) in_think = false;
        generated++;
        if (callback && !callback(next_tok, piece_buf, user_data)) {
            stop_requested = true;
            break;
        }

        int32_t matched = 0;

        for (int32_t j = 0; j <= draft_len; ++j) {
            float* lj = engine->api.llama_get_logits_ith(ctx, j);
            synaptic_topk_entropy_avx2(lj, engine->vocab_size, 5, top_idx, top_prob, &H_local, &margin);
            int32_t pred = top_idx[0];

            if (j < draft_len && pred == draft_buf[j] && generated < max_new_tokens) {
                accepted++;
                matched++;
                if (router) sweep_router_observe(router, pred);
                sweep_token_to_piece(engine, pred, piece_buf, sizeof(piece_buf));
                if (strstr(piece_buf, "<think>") != NULL) in_think = true;
                else if (strstr(piece_buf, "</think>") != NULL) in_think = false;
                generated++;
                if (callback && !callback(pred, piece_buf, user_data)) {
                    stop_requested = true;
                    break;
                }
            } else {
                if (j < draft_len) {
                    if (!kv_rollback(engine, ctx, curr_pos + 1 + matched)) {
                        can_speculate = false;
                    }
                }
                next_tok = pred;
                if (draft_len > 0) {
                    sweeps_done++;
                    float rate = (float)matched / (float)draft_len;
                    ema_accept = 0.85f * ema_accept + 0.15f * rate;
                }
                float p_next = (top_prob[0] > 1e-6f) ? top_prob[0] : 1e-6f;
                float surp = -log2f(p_next);
                ema_surprisal = 0.70f * ema_surprisal + 0.30f * surp;
                break;
            }
        }
        curr_pos += 1 + matched;
    }

    double elapsed = get_time_sec() - t0;
    engine->last_stats.total_tokens_generated = generated;
    engine->last_stats.total_wavefront_sweeps = sweeps;
    engine->last_stats.speculative_proposed = proposed;
    engine->last_stats.speculative_accepted = accepted;
    engine->last_stats.acceptance_rate = (proposed > 0) ? ((double)accepted / (double)proposed) : 0.0;
    engine->last_stats.elapsed_seconds = elapsed;
    engine->last_stats.tokens_per_second = (elapsed > 0.0) ? ((double)generated / elapsed) : 0.0;

    engine->api.llama_batch_free(batch);
    sweep_router_free(router);
    engine->api.llama_free(ctx);
    free(prompt_toks);
    return generated;
}

SWEEP_API void sweep_get_stats(sweep_engine_t* engine, sweep_stats_t* out_stats) {
    if (!engine || !out_stats) return;
    *out_stats = engine->last_stats;
}
