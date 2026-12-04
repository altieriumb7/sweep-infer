#ifndef SWEEP_ROUTER_H
#define SWEEP_ROUTER_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(SWEEP_ROUTER_API)
  #if defined(_WIN32)
    #if defined(SWEEP_BUILD_DLL)
      #define SWEEP_ROUTER_API __declspec(dllexport)
    #else
      #define SWEEP_ROUTER_API
    #endif
  #else
    #define SWEEP_ROUTER_API __attribute__((visibility("default")))
  #endif
#endif

typedef int32_t (*sweep_tokenize_cb)(void* user_data, const char* text, int32_t* out_toks, int32_t max_toks);
typedef int32_t (*sweep_tok_piece_cb)(void* user_data, int32_t tok, char* buf, int32_t buf_cap);
typedef bool    (*sweep_is_eog_cb)(void* user_data, int32_t tok);

typedef struct sweep_code_bank sweep_code_bank_t;
typedef struct sweep_router    sweep_router_t;

/*
 * Builds an immutable, model-specific pattern bank + BPE indentation table once per model load.
 * tok_cb and piece_cb may be NULL (falls back to pure token-ID suffix & skip-1 routing).
 */
SWEEP_ROUTER_API sweep_code_bank_t* sweep_code_bank_create(
    sweep_tokenize_cb  tok_cb,
    sweep_tok_piece_cb piece_cb,
    void*              user_data
);

SWEEP_ROUTER_API void sweep_code_bank_free(sweep_code_bank_t* bank);

/*
 * Creates a per-request stateful speculative router seeded from prompt_tokens & optional prompt_text.
 */
SWEEP_ROUTER_API sweep_router_t* sweep_router_create(
    const sweep_code_bank_t* bank,
    sweep_tokenize_cb        tok_cb,
    sweep_tok_piece_cb       piece_cb,
    sweep_is_eog_cb          eog_cb,
    void*                    user_data,
    const int32_t*           prompt_tokens,
    int32_t                  n_prompt,
    const char*              prompt_text
);

SWEEP_ROUTER_API void sweep_router_free(sweep_router_t* router);

/* Records a confirmed target-model token into generated history, symbols, and AST-lite state. */
SWEEP_ROUTER_API void sweep_router_observe(sweep_router_t* router, int32_t tok);

/*
 * Projects up to max_draft speculative tokens starting after next_token.
 * Returns number of tokens written to out_draft (0 .. max_draft).
 */
SWEEP_ROUTER_API int32_t sweep_router_project(
    sweep_router_t* router,
    int32_t         next_token,
    int32_t*        out_draft,
    int32_t         max_draft
);

/*
 * Extended projection with strict_only mode:
 * When strict_only is true, only high-precision structural/exact tiers
 * (long generated n-grams, prompt-code table, generated >=2-gram, prompt >=4-gram,
 * and structural indentation/dedent) are queried, skipping heuristic fallback tiers.
 */
SWEEP_ROUTER_API int32_t sweep_router_project_ex(
    sweep_router_t* router,
    int32_t         next_token,
    int32_t*        out_draft,
    int32_t         max_draft,
    bool            strict_only
);

/* Exposed for C unit verification of BPE indentation probe discovery */
SWEEP_ROUTER_API int32_t sweep_code_bank_indent_token(const sweep_code_bank_t* bank, int32_t spaces);

#ifdef __cplusplus
}
#endif

#endif /* SWEEP_ROUTER_H */
