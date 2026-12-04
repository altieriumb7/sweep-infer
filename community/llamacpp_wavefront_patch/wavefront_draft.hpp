#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "llama.h"
#include "sweep_router.h"

namespace sweep_llamacpp {

struct EntropyGateStats {
    float entropy   = 10.0f;
    float margin    = 0.0f;
    float top_prob0 = 1.0f;
    llama_token argmax = 0;
};

// Computes top-K softmax probabilities and truncated Shannon entropy / confidence margin
// directly over an unnormalized vocab logit vector in a single O(V) pass.
EntropyGateStats compute_entropy_margin(const float * logits, int32_t n_vocab, int32_t topk = 5);

class WavefrontSpeculator {
public:
    WavefrontSpeculator(
        const llama_model * model,
        float entropy_threshold = 0.55f,
        float margin_threshold  = 0.60f,
        int32_t max_k           = 6,
        bool is_hybrid_recurrent = false,
        bool on_gpu              = true
    );
    ~WavefrontSpeculator();

    WavefrontSpeculator(const WavefrontSpeculator &) = delete;
    WavefrontSpeculator & operator=(const WavefrontSpeculator &) = delete;

    void begin_sequence(const std::vector<llama_token> & prompt_tokens, const std::string & prompt_text = "");
    int32_t recommended_n_rs_seq() const;

    bool gate_open(const EntropyGateStats & stats, bool * out_strict_only = nullptr);
    void record_sweep(int32_t matched, int32_t proposed, float top_prob0);

    int32_t project(
        llama_token next_tok,
        std::vector<llama_token> & out_draft,
        int32_t limit = -1,
        bool strict_only = false
    );
    void observe(llama_token confirmed_tok);

    static bool rollback_kv(llama_context * ctx, llama_seq_id seq_id, llama_pos keep_until);

private:
    static int32_t cb_tokenize(void * ud, const char * text, int32_t * out_toks, int32_t max_toks);
    static int32_t cb_piece(void * ud, int32_t tok, char * buf, int32_t buf_cap);
    static bool    cb_is_eog(void * ud, int32_t tok);

    const llama_vocab * vocab_  = nullptr;
    int32_t             n_vocab_ = 0;
    float               entropy_thr_;
    float               margin_thr_;
    int32_t             max_k_;
    bool                is_hybrid_;
    bool                on_gpu_;
    float               prev_H_        = 10.0f;
    bool                has_prev_H_    = false;
    float               ema_surprisal_ = 0.5f;
    float               ema_accept_    = 0.5f;
    int32_t             sweeps_done_   = 0;
    sweep_code_bank_t * bank_   = nullptr;
    sweep_router_t *    router_ = nullptr;
};

} // namespace sweep_llamacpp
