#include "wavefront_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sweep_llamacpp {

EntropyGateStats compute_entropy_margin(const float * logits, int32_t n_vocab, int32_t topk) {
    EntropyGateStats res;
    if (!logits || n_vocab <= 0) {
        return res;
    }

    const int32_t k = std::max<int32_t>(2, std::min<int32_t>(topk, 16));
    float   top_v[16];
    int32_t top_i[16];
    for (int32_t j = 0; j < k; ++j) {
        top_v[j] = -1e30f;
        top_i[j] = 0;
    }

    float max_l = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > max_l) {
            max_l = logits[v];
        }
        const float lv = logits[v];
        if (lv > top_v[k - 1]) {
            int32_t pos = k - 1;
            while (pos > 0 && lv > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = lv;
            top_i[pos] = v;
        }
    }
    if (logits[0] > top_v[k - 1]) {
        // Handle index 0 cleanly into sorted top_k list
        float lv = logits[0];
        int32_t pos = k - 1;
        bool already = false;
        for (int32_t j = 0; j < k; ++j) {
            if (top_i[j] == 0) { already = true; break; }
        }
        if (!already) {
            while (pos > 0 && lv > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = lv;
            top_i[pos] = 0;
        }
    }

    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
    }

    double probs[16];
    double H = 0.0;
    for (int32_t j = 0; j < k; ++j) {
        probs[j] = std::exp(static_cast<double>(top_v[j] - max_l)) / sum_exp;
        if (probs[j] > 1e-12) {
            H -= probs[j] * std::log(probs[j]);
        }
    }

    res.argmax    = static_cast<llama_token>(top_i[0]);
    res.entropy   = static_cast<float>(H);
    res.margin    = static_cast<float>(probs[0] - probs[1]);
    res.top_prob0 = static_cast<float>(probs[0]);
    return res;
}

int32_t WavefrontSpeculator::cb_tokenize(void * ud, const char * text, int32_t * out_toks, int32_t max_toks) {
    auto * self = static_cast<WavefrontSpeculator *>(ud);
    if (!self || !self->vocab_ || !text || !out_toks || max_toks <= 0) {
        return 0;
    }
    int32_t n = llama_tokenize(
        self->vocab_, text, static_cast<int32_t>(std::strlen(text)),
        out_toks, max_toks, false, false
    );
    return n > 0 ? n : 0;
}

int32_t WavefrontSpeculator::cb_piece(void * ud, int32_t tok, char * buf, int32_t buf_cap) {
    auto * self = static_cast<WavefrontSpeculator *>(ud);
    if (!self || !self->vocab_ || !buf || buf_cap <= 1) {
        return 0;
    }
    int32_t n = llama_token_to_piece(self->vocab_, tok, buf, buf_cap - 1, 0, false);
    if (n < 0 || n >= buf_cap) {
        buf[0] = '\0';
        return 0;
    }
    buf[n] = '\0';
    return n;
}

bool WavefrontSpeculator::cb_is_eog(void * ud, int32_t tok) {
    auto * self = static_cast<WavefrontSpeculator *>(ud);
    return self && self->vocab_ && llama_vocab_is_eog(self->vocab_, tok);
}

WavefrontSpeculator::WavefrontSpeculator(
    const llama_model * model,
    float entropy_threshold,
    float margin_threshold,
    int32_t max_k,
    bool is_hybrid_recurrent,
    bool on_gpu
) : entropy_thr_(entropy_threshold),
    margin_thr_(margin_threshold),
    max_k_(max_k),
    is_hybrid_(is_hybrid_recurrent),
    on_gpu_(on_gpu) {
    vocab_ = model ? llama_model_get_vocab(model) : nullptr;
    n_vocab_ = vocab_ ? llama_vocab_n_tokens(vocab_) : 0;
    bank_ = sweep_code_bank_create(
        &WavefrontSpeculator::cb_tokenize,
        &WavefrontSpeculator::cb_piece,
        this
    );
}

WavefrontSpeculator::~WavefrontSpeculator() {
    if (router_) {
        sweep_router_free(router_);
        router_ = nullptr;
    }
    if (bank_) {
        sweep_code_bank_free(bank_);
        bank_ = nullptr;
    }
}

void WavefrontSpeculator::begin_sequence(
    const std::vector<llama_token> & prompt_tokens,
    const std::string & prompt_text
) {
    if (router_) {
        sweep_router_free(router_);
        router_ = nullptr;
    }
    prev_H_ = 10.0f;
    has_prev_H_ = false;
    ema_surprisal_ = 0.5f;
    ema_accept_ = 0.5f;
    sweeps_done_ = 0;
    router_ = sweep_router_create(
        bank_,
        &WavefrontSpeculator::cb_tokenize,
        &WavefrontSpeculator::cb_piece,
        &WavefrontSpeculator::cb_is_eog,
        this,
        prompt_tokens.data(),
        static_cast<int32_t>(prompt_tokens.size()),
        prompt_text.empty() ? nullptr : prompt_text.c_str()
    );
}

int32_t WavefrontSpeculator::recommended_n_rs_seq() const {
    return (is_hybrid_ && max_k_ > 1) ? std::max<int32_t>(max_k_, 4) : 0;
}

bool WavefrontSpeculator::gate_open(const EntropyGateStats & stats, bool * out_strict_only) {
    float delta_H = has_prev_H_ ? (stats.entropy - prev_H_) : 0.0f;
    prev_H_ = stats.entropy;
    has_prev_H_ = true;

    const bool hybrid_gpu = is_hybrid_ && on_gpu_;
    int32_t cur_k = max_k_;
    if (sweeps_done_ >= 2) {
        if (hybrid_gpu) {
            if (ema_accept_ < 0.15f) cur_k = 1;
            else if (ema_accept_ < 0.35f) cur_k = std::min<int32_t>(max_k_, 2);
            else if (ema_accept_ < 0.55f) cur_k = std::min<int32_t>(max_k_, 4);
        } else {
            if (ema_accept_ < 0.12f) cur_k = 1;
            else if (ema_accept_ < 0.25f) cur_k = std::min<int32_t>(max_k_, 2);
            else if (ema_accept_ < 0.45f) cur_k = std::min<int32_t>(max_k_, 4);
            else if (ema_accept_ < 0.65f) cur_k = std::min<int32_t>(max_k_, 6);
        }
    }
    if (cur_k > 1 && ema_surprisal_ > 0.85f && delta_H > 0.20f) {
        cur_k = std::max<int32_t>(1, cur_k / 2);
    }

    const float base_mod_cap = hybrid_gpu ? 0.85f : (on_gpu_ ? 1.00f : 1.35f);
    const bool hard_gate = stats.entropy < entropy_thr_ && stats.margin >= margin_thr_;
    const bool mod_gate  = !hard_gate && stats.entropy < base_mod_cap && delta_H <= 0.15f;
    if (out_strict_only) {
        *out_strict_only = mod_gate;
    }
    return router_ != nullptr && cur_k > 1 && (hard_gate || mod_gate);
}

void WavefrontSpeculator::record_sweep(int32_t matched, int32_t proposed, float top_prob0) {
    if (proposed > 0) {
        sweeps_done_++;
        float rate = static_cast<float>(matched) / static_cast<float>(proposed);
        ema_accept_ = 0.85f * ema_accept_ + 0.15f * rate;
    }
    float p = std::max(1e-6f, top_prob0);
    float surp = -std::log2(p);
    ema_surprisal_ = 0.70f * ema_surprisal_ + 0.30f * surp;
}

int32_t WavefrontSpeculator::project(
    llama_token next_tok,
    std::vector<llama_token> & out_draft,
    int32_t limit,
    bool strict_only
) {
    out_draft.clear();
    if (!router_ || max_k_ <= 1) {
        return 0;
    }
    int32_t cap = max_k_ - 1;
    if (limit >= 0 && limit < cap) {
        cap = limit;
    }
    if (cap <= 0) {
        return 0;
    }
    out_draft.resize(static_cast<size_t>(cap));
    int32_t n = sweep_router_project_ex(router_, next_tok, out_draft.data(), cap, strict_only);
    if (is_hybrid_ && on_gpu_ && strict_only && n < 2) {
        n = 0;
    }
    out_draft.resize(static_cast<size_t>(std::max<int32_t>(0, n)));
    return n;
}

void WavefrontSpeculator::observe(llama_token confirmed_tok) {
    if (router_) {
        sweep_router_observe(router_, confirmed_tok);
    }
}

bool WavefrontSpeculator::rollback_kv(llama_context * ctx, llama_seq_id seq_id, llama_pos keep_until) {
    if (!ctx) {
        return false;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    return mem && llama_memory_seq_rm(mem, seq_id, keep_until, -1);
}

} // namespace sweep_llamacpp
