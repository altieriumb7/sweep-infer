#include "sweep_router.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Constants & Hash Helpers
 * ========================================================================= */

#define SR_MAX_OCC           32
#define SR_MAX_ORDER         16
#define SR_TOK_PIECE_CAP     64
#define SR_TRANS_CONT_MAX    4
#define SR_SYM_CONT_MAX      6
#define SR_BUCKET_FANOUT     4
#define SR_DEDENT_COUNT      5

static const char* const SR_CODE_IDIOMS[] = {
    "from collections import OrderedDict\n",
    "from collections import defaultdict\n",
    "from collections import deque\n",
    "from collections import Counter\n",
    "from typing import Any, Dict, List, Optional, Set, Tuple\n",
    "from dataclasses import dataclass\n",
    "import numpy as np\n",
    "import json\n",
    "import math\n",
    "import heapq\n",
    "    def __init__(self, ",
    "    def __repr__(self) -> str:\n",
    "    def __len__(self) -> int:\n",
    "    for i in range(",
    "    for idx, val in enumerate(",
    "    while left <= right:\n        mid = (left + right) // 2\n",
    "        if val is None:\n            return None\n",
    "        if val is not None:\n",
    "        if isinstance(",
    "    with open(path, \"r\", encoding=\"utf-8\") as f:\n",
    "    try:\n",
    "    except Exception as e:\n",
    "        raise ValueError(",
    "if __name__ == \"__main__\":\n",
    "    return True\n",
    "    return False\n",
    "    return None\n",
    "    return []\n",
    "    return -1\n",
    "    return 0\n",
    "#include <iostream>\n#include <vector>\n",
    "int main(int argc, char** argv) {\n    return 0;\n}\n",
    "console.log(",
    "SELECT ",
    " FROM ",
    " WHERE ",
};

static const char* const SR_PROSE_COLLOCATIONS[] = {
    "on the other hand",
    "in addition to",
    "as a result of",
    "for example, ",
    "in particular, ",
    "at the same time",
    "it is important to",
    "in order to ",
    "due to the fact that",
    "such as ",
    "moreover, ",
    "however, ",
    "therefore, ",
    "for instance, ",
    "on the contrary, ",
    "in contrast, ",
    "as well as ",
    "with respect to ",
    "in terms of ",
    "on the basis of ",
    "from the perspective of ",
    "the fact that ",
    "there is no ",
    "it should be noted that",
    "takes into account ",
};

static const char* const SR_INDENT_PROBE_SPACE_PREFIX =
    "class _P:\n"
    "    def _m(self):\n"
    "        if True:\n"
    "            return 1\n"
    "                return 2\n";

static const char* const SR_INDENT_PROBE_EXACT =
    "class _P:\n"
    "    # a\n"
    "        # b\n"
    "            # c\n"
    "                # d\n";

static const char* const SR_GLUE_WORDS[] = {
    "with", "and", "or", "plus", "using", "followed", "by", "the", "a", "an",
    "to", "of", "for", "that", "which", "returns", "computes", "write", "clean",
};

static const char* const SR_DEDENT_STARTERS[SR_DEDENT_COUNT] = {
    "return", "break", "continue", "raise", "pass"
};

static inline uint64_t sr_hash_u64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t sr_hash_seq(const int32_t* seq, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= (uint32_t)seq[i];
        h *= 1099511628211ULL;
    }
    return sr_hash_u64(h);
}

static inline bool sr_is_ws_only(const char* s) {
    if (!s || !*s) return true;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (!isspace(*p)) return false;
    }
    return true;
}

static inline bool sr_all_spaces(const char* s) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) {
        if (*p != ' ') return false;
    }
    return true;
}

static inline bool sr_ends_with(const char* s, const char* suf) {
    size_t ls = strlen(s), lsf = strlen(suf);
    return ls >= lsf && memcmp(s + ls - lsf, suf, lsf) == 0;
}

static void sr_trim_copy(const char* src, char* dst, size_t dst_cap, bool lower) {
    while (*src && isspace((unsigned char)*src)) src++;
    size_t n = strlen(src);
    while (n > 0 && isspace((unsigned char)src[n - 1])) n--;
    if (n >= dst_cap) n = dst_cap - 1;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = lower ? (char)tolower((unsigned char)src[i]) : src[i];
    }
    dst[n] = '\0';
}

/* =========================================================================
 * Open-Addressed Token Piece Cache
 * ========================================================================= */

typedef struct {
    int32_t tok;
    uint8_t occupied;
    uint8_t len;
    char    piece[SR_TOK_PIECE_CAP];
} sr_piece_slot_t;

typedef struct {
    sr_piece_slot_t* slots;
    uint32_t         cap;
    uint32_t         count;
    sweep_tok_piece_cb piece_cb;
    void*            user_data;
} sr_piece_cache_t;

static void sr_pcache_init(sr_piece_cache_t* pc, sweep_tok_piece_cb cb, void* ud, uint32_t cap) {
    pc->cap = cap ? cap : 16384;
    pc->slots = (sr_piece_slot_t*)calloc(pc->cap, sizeof(sr_piece_slot_t));
    pc->count = 0;
    pc->piece_cb = cb;
    pc->user_data = ud;
}

static void sr_pcache_free(sr_piece_cache_t* pc) {
    free(pc->slots);
    pc->slots = NULL;
    pc->cap = 0;
}

static const char* sr_pcache_get(sr_piece_cache_t* pc, int32_t tok) {
    static const char* EMPTY = "";
    if (!pc || !pc->slots) return EMPTY;
    uint32_t mask = pc->cap - 1;
    uint32_t idx = (uint32_t)sr_hash_u64((uint32_t)tok) & mask;
    for (uint32_t step = 0; step < 64; ++step) {
        sr_piece_slot_t* s = &pc->slots[(idx + step) & mask];
        if (!s->occupied) {
            s->occupied = 1;
            s->tok = tok;
            s->len = 0;
            s->piece[0] = '\0';
            if (pc->piece_cb) {
                int32_t n = pc->piece_cb(pc->user_data, tok, s->piece, SR_TOK_PIECE_CAP - 1);
                if (n < 0) n = 0;
                if (n >= SR_TOK_PIECE_CAP) n = SR_TOK_PIECE_CAP - 1;
                s->piece[n] = '\0';
                s->len = (uint8_t)strlen(s->piece);
            }
            pc->count++;
            return s->piece;
        }
        if (s->tok == tok) return s->piece;
    }
    return EMPTY;
}

/* =========================================================================
 * Bounded Fanout Count-Map for (key[3] -> top target counts)
 * ========================================================================= */

typedef struct {
    int32_t  k[3];
    uint8_t  klen;
    uint8_t  occupied;
    int32_t  targets[SR_BUCKET_FANOUT];
    uint32_t counts[SR_BUCKET_FANOUT];
    uint32_t total;
} sr_fanout_slot_t;

typedef struct {
    sr_fanout_slot_t* slots;
    uint32_t          cap;
    uint32_t          count;
} sr_fanout_map_t;

static void sr_fmap_init(sr_fanout_map_t* m, uint32_t cap) {
    m->cap = cap;
    m->count = 0;
    m->slots = (sr_fanout_slot_t*)calloc(cap, sizeof(sr_fanout_slot_t));
}

static void sr_fmap_free(sr_fanout_map_t* m) {
    free(m->slots);
    m->slots = NULL;
    m->cap = 0;
}

static void sr_fmap_rehash(sr_fanout_map_t* m) {
    uint32_t new_cap = m->cap * 2;
    sr_fanout_slot_t* ns = (sr_fanout_slot_t*)calloc(new_cap, sizeof(sr_fanout_slot_t));
    if (!ns) return;
    uint32_t mask = new_cap - 1;
    for (uint32_t i = 0; i < m->cap; ++i) {
        if (!m->slots[i].occupied) continue;
        uint32_t idx = (uint32_t)sr_hash_seq(m->slots[i].k, m->slots[i].klen) & mask;
        while (ns[idx].occupied) idx = (idx + 1) & mask;
        ns[idx] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = new_cap;
}

static sr_fanout_slot_t* sr_fmap_find(const sr_fanout_map_t* m, const int32_t* k, uint8_t klen) {
    if (!m->slots || m->cap == 0) return NULL;
    uint32_t mask = m->cap - 1;
    uint32_t idx = (uint32_t)sr_hash_seq(k, klen) & mask;
    for (uint32_t step = 0; step < m->cap; ++step) {
        sr_fanout_slot_t* s = &m->slots[(idx + step) & mask];
        if (!s->occupied) return NULL;
        if (s->klen == klen && memcmp(s->k, k, klen * sizeof(int32_t)) == 0) return s;
    }
    return NULL;
}

static void sr_fmap_add(sr_fanout_map_t* m, const int32_t* k, uint8_t klen, int32_t target) {
    if ((m->count + 1) * 10 >= m->cap * 6) sr_fmap_rehash(m);
    uint32_t mask = m->cap - 1;
    uint32_t idx = (uint32_t)sr_hash_seq(k, klen) & mask;
    sr_fanout_slot_t* s = NULL;
    while (true) {
        s = &m->slots[idx];
        if (!s->occupied) {
            s->occupied = 1;
            s->klen = klen;
            memcpy(s->k, k, klen * sizeof(int32_t));
            s->targets[0] = target;
            s->counts[0] = 1;
            for (int i = 1; i < SR_BUCKET_FANOUT; ++i) { s->targets[i] = -1; s->counts[i] = 0; }
            s->total = 1;
            m->count++;
            return;
        }
        if (s->klen == klen && memcmp(s->k, k, klen * sizeof(int32_t)) == 0) break;
        idx = (idx + 1) & mask;
    }
    s->total++;
    int empty_i = -1, min_i = 0;
    for (int i = 0; i < SR_BUCKET_FANOUT; ++i) {
        if (s->targets[i] == target && s->counts[i] > 0) {
            s->counts[i]++;
            return;
        }
        if (s->counts[i] == 0 && empty_i < 0) empty_i = i;
        if (s->counts[i] < s->counts[min_i]) min_i = i;
    }
    if (empty_i >= 0) {
        s->targets[empty_i] = target;
        s->counts[empty_i] = 1;
    } else {
        s->targets[min_i] = target;
        s->counts[min_i] = 1;
    }
}

static bool sr_fmap_best(const sr_fanout_slot_t* s, int32_t* out_tok, uint32_t* out_cnt, uint32_t* out_tot) {
    if (!s || s->total == 0) return false;
    int best_i = 0;
    for (int i = 1; i < SR_BUCKET_FANOUT; ++i) {
        if (s->counts[i] > s->counts[best_i]) best_i = i;
    }
    if (s->counts[best_i] == 0) return false;
    *out_tok = s->targets[best_i];
    *out_cnt = s->counts[best_i];
    *out_tot = s->total;
    return true;
}

/* =========================================================================
 * Transition Map (prefix[2..4] -> continuation[1..4]) for Idioms & Prompt Signatures
 * ========================================================================= */

typedef struct {
    int32_t prefix[4];
    int32_t cont[SR_TRANS_CONT_MAX];
    uint8_t plen;
    uint8_t clen;
    uint8_t occupied;
} sr_trans_slot_t;

typedef struct {
    sr_trans_slot_t* slots;
    uint32_t         cap;
    uint32_t         count;
} sr_trans_map_t;

static void sr_tmap_init(sr_trans_map_t* m, uint32_t cap) {
    m->cap = cap;
    m->count = 0;
    m->slots = (sr_trans_slot_t*)calloc(cap, sizeof(sr_trans_slot_t));
}

static void sr_tmap_free(sr_trans_map_t* m) {
    free(m->slots);
    m->slots = NULL;
    m->cap = 0;
}

static void sr_tmap_rehash(sr_trans_map_t* m) {
    uint32_t new_cap = m->cap * 2;
    sr_trans_slot_t* ns = (sr_trans_slot_t*)calloc(new_cap, sizeof(sr_trans_slot_t));
    if (!ns) return;
    uint32_t mask = new_cap - 1;
    for (uint32_t i = 0; i < m->cap; ++i) {
        if (!m->slots[i].occupied) continue;
        uint32_t idx = (uint32_t)sr_hash_seq(m->slots[i].prefix, m->slots[i].plen) & mask;
        while (ns[idx].occupied) idx = (idx + 1) & mask;
        ns[idx] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = new_cap;
}

static void sr_tmap_put(sr_trans_map_t* m, const int32_t* pref, uint8_t plen, const int32_t* cont, uint8_t clen) {
    if (plen == 0 || plen > 4 || clen == 0 || clen > SR_TRANS_CONT_MAX) return;
    if ((m->count + 1) * 10 >= m->cap * 6) sr_tmap_rehash(m);
    uint32_t mask = m->cap - 1;
    uint32_t idx = (uint32_t)sr_hash_seq(pref, plen) & mask;
    while (m->slots[idx].occupied) {
        if (m->slots[idx].plen == plen && memcmp(m->slots[idx].prefix, pref, plen * sizeof(int32_t)) == 0) {
            memcpy(m->slots[idx].cont, cont, clen * sizeof(int32_t));
            m->slots[idx].clen = clen;
            return;
        }
        idx = (idx + 1) & mask;
    }
    m->slots[idx].occupied = 1;
    m->slots[idx].plen = plen;
    m->slots[idx].clen = clen;
    memcpy(m->slots[idx].prefix, pref, plen * sizeof(int32_t));
    memcpy(m->slots[idx].cont, cont, clen * sizeof(int32_t));
    m->count++;
}

static const sr_trans_slot_t* sr_tmap_query(const sr_trans_map_t* m, const int32_t* seq, int32_t n) {
    if (!m || !m->slots || m->count == 0) return NULL;
    uint32_t mask = m->cap - 1;
    for (int32_t ord = 4; ord >= 2; --ord) {
        if (n < ord) continue;
        const int32_t* pref = seq + (n - ord);
        uint32_t idx = (uint32_t)sr_hash_seq(pref, ord) & mask;
        for (uint32_t step = 0; step < m->cap; ++step) {
            const sr_trans_slot_t* s = &m->slots[(idx + step) & mask];
            if (!s->occupied) break;
            if (s->plen == (uint8_t)ord && memcmp(s->prefix, pref, (size_t)ord * sizeof(int32_t)) == 0) {
                return s;
            }
        }
    }
    return NULL;
}

/* =========================================================================
 * Bounded Suffix Index (L = 16 -> 2, Order-1, Skip-1 Wildcard Templates)
 * ========================================================================= */

typedef struct {
    int32_t  tok;
    uint8_t  occupied;
    uint8_t  count;
    uint8_t  head;
    int32_t  pos[SR_MAX_OCC];
} sr_occ_slot_t;

typedef struct {
    int32_t*         tokens;
    int32_t          n_tokens;
    int32_t          cap_tokens;
    sr_occ_slot_t*   occ_slots;
    uint32_t         occ_cap;
    uint32_t         occ_count;
    sr_fanout_map_t  o1;
    sr_fanout_map_t  skip1_after;
    sr_fanout_map_t  skip1_bridge;
} sr_suffix_index_t;

static void sr_suffix_init(sr_suffix_index_t* s) {
    s->cap_tokens = 1024;
    s->n_tokens = 0;
    s->tokens = (int32_t*)malloc((size_t)s->cap_tokens * sizeof(int32_t));
    s->occ_cap = 2048;
    s->occ_count = 0;
    s->occ_slots = (sr_occ_slot_t*)calloc(s->occ_cap, sizeof(sr_occ_slot_t));
    sr_fmap_init(&s->o1, 1024);
    sr_fmap_init(&s->skip1_after, 1024);
    sr_fmap_init(&s->skip1_bridge, 1024);
}

static void sr_suffix_free(sr_suffix_index_t* s) {
    free(s->tokens);
    free(s->occ_slots);
    sr_fmap_free(&s->o1);
    sr_fmap_free(&s->skip1_after);
    sr_fmap_free(&s->skip1_bridge);
}

static void sr_occ_rehash(sr_suffix_index_t* s) {
    uint32_t new_cap = s->occ_cap * 2;
    sr_occ_slot_t* ns = (sr_occ_slot_t*)calloc(new_cap, sizeof(sr_occ_slot_t));
    if (!ns) return;
    uint32_t mask = new_cap - 1;
    for (uint32_t i = 0; i < s->occ_cap; ++i) {
        if (!s->occ_slots[i].occupied) continue;
        uint32_t idx = (uint32_t)sr_hash_u64((uint32_t)s->occ_slots[i].tok) & mask;
        while (ns[idx].occupied) idx = (idx + 1) & mask;
        ns[idx] = s->occ_slots[i];
    }
    free(s->occ_slots);
    s->occ_slots = ns;
    s->occ_cap = new_cap;
}

static const sr_occ_slot_t* sr_occ_find(const sr_suffix_index_t* s, int32_t tok) {
    uint32_t mask = s->occ_cap - 1;
    uint32_t idx = (uint32_t)sr_hash_u64((uint32_t)tok) & mask;
    for (uint32_t step = 0; step < s->occ_cap; ++step) {
        const sr_occ_slot_t* slot = &s->occ_slots[(idx + step) & mask];
        if (!slot->occupied) return NULL;
        if (slot->tok == tok) return slot;
    }
    return NULL;
}

static void sr_suffix_append(sr_suffix_index_t* s, int32_t tok) {
    if (s->n_tokens >= s->cap_tokens) {
        int32_t nc = s->cap_tokens * 2;
        int32_t* nt = (int32_t*)realloc(s->tokens, (size_t)nc * sizeof(int32_t));
        if (!nt) return;
        s->tokens = nt;
        s->cap_tokens = nc;
    }
    int32_t pos = s->n_tokens;
    s->tokens[s->n_tokens++] = tok;

    if ((s->occ_count + 1) * 10 >= s->occ_cap * 6) sr_occ_rehash(s);
    uint32_t mask = s->occ_cap - 1;
    uint32_t idx = (uint32_t)sr_hash_u64((uint32_t)tok) & mask;
    while (s->occ_slots[idx].occupied && s->occ_slots[idx].tok != tok) {
        idx = (idx + 1) & mask;
    }
    sr_occ_slot_t* slot = &s->occ_slots[idx];
    if (!slot->occupied) {
        slot->occupied = 1;
        slot->tok = tok;
        slot->count = 1;
        slot->head = 1;
        slot->pos[0] = pos;
        s->occ_count++;
    } else {
        slot->pos[slot->head % SR_MAX_OCC] = pos;
        slot->head = (uint8_t)((slot->head + 1) % SR_MAX_OCC);
        if (slot->count < SR_MAX_OCC) slot->count++;
    }

    if (pos >= 1) {
        int32_t k1[3] = { s->tokens[pos - 1], 0, 0 };
        sr_fmap_add(&s->o1, k1, 1, tok);
    }
    if (pos >= 4) {
        int32_t ka[3] = { s->tokens[pos - 4], s->tokens[pos - 3], s->tokens[pos - 2] };
        sr_fmap_add(&s->skip1_after, ka, 3, tok);
        int32_t kb[3] = { s->tokens[pos - 4], s->tokens[pos - 3], s->tokens[pos - 1] };
        sr_fmap_add(&s->skip1_bridge, kb, 3, tok);
    }
}

static int32_t sr_suffix_query(
    const sr_suffix_index_t* s,
    const int32_t*           seq,
    int32_t                  n_seq,
    int32_t                  min_order,
    double                   min_dominance_o2,
    sr_piece_cache_t*        pc,
    bool                     forbid_ws_o2,
    int32_t*                 out_len
) {
    if (out_len) *out_len = 0;
    if (n_seq < min_order) return -1;
    const sr_occ_slot_t* slot = sr_occ_find(s, seq[n_seq - 1]);
    if (!slot || slot->count == 0) return -1;

    typedef struct {
        int32_t tok[SR_MAX_OCC];
        int32_t cnt[SR_MAX_OCC];
        int32_t uniq;
        int32_t total;
        int32_t recent;
    } len_bucket_t;

    len_bucket_t by_len[SR_MAX_ORDER + 1];
    memset(by_len, 0, sizeof(by_len));
    int32_t best_len = 0;

    int32_t start_off = (slot->count < SR_MAX_OCC) ? 0 : slot->head;
    for (int32_t k = 0; k < slot->count; ++k) {
        int32_t pos = slot->pos[(start_off + k) % SR_MAX_OCC];
        int32_t nxt_idx = pos + 1;
        if (nxt_idx >= s->n_tokens) continue;
        int32_t max_check = SR_MAX_ORDER;
        if (pos + 1 < max_check) max_check = pos + 1;
        if (n_seq < max_check) max_check = n_seq;
        int32_t L = 1;
        while (L < max_check && s->tokens[pos - L] == seq[n_seq - 1 - L]) {
            L++;
        }
        if (L < min_order) continue;
        int32_t nxt = s->tokens[nxt_idx];
        len_bucket_t* b = &by_len[L];
        int found = 0;
        for (int i = 0; i < b->uniq; ++i) {
            if (b->tok[i] == nxt) {
                b->cnt[i]++;
                found = 1;
                break;
            }
        }
        if (!found && b->uniq < SR_MAX_OCC) {
            b->tok[b->uniq] = nxt;
            b->cnt[b->uniq] = 1;
            b->uniq++;
        }
        b->total++;
        b->recent = nxt;
        if (L > best_len) best_len = L;
    }

    if (best_len == 0) return -1;

    for (int32_t L = best_len; L >= min_order; --L) {
        const len_bucket_t* b = &by_len[L];
        if (b->total == 0) continue;
        int best_i = 0;
        for (int i = 1; i < b->uniq; ++i) {
            if (b->cnt[i] > b->cnt[best_i]) best_i = i;
        }
        int32_t best_tok = b->tok[best_i];
        double ratio = (double)b->cnt[best_i] / (double)b->total;

        if (L >= 4) {
            if (out_len) *out_len = L;
            return (ratio >= 0.50) ? best_tok : b->recent;
        }
        if (L == 3) {
            if (b->total == 1 || ratio >= 0.65) {
                if (out_len) *out_len = 3;
                return best_tok;
            }
        }
        if (L == 2) {
            if (forbid_ws_o2 && pc && sr_is_ws_only(sr_pcache_get(pc, seq[n_seq - 2]))) {
                continue;
            }
            if (b->total == 1 || ratio >= min_dominance_o2) {
                if (out_len) *out_len = 2;
                return best_tok;
            }
        }
    }
    return -1;
}

static int32_t sr_suffix_query_order1(const sr_suffix_index_t* s, int32_t tok, uint32_t min_cnt, double min_ratio) {
    int32_t k[3] = { tok, 0, 0 };
    const sr_fanout_slot_t* slot = sr_fmap_find(&s->o1, k, 1);
    int32_t best_tok = -1;
    uint32_t best_cnt = 0, tot = 0;
    if (!sr_fmap_best(slot, &best_tok, &best_cnt, &tot)) return -1;
    if (best_cnt >= min_cnt && ((double)best_cnt / (double)tot) >= min_ratio) return best_tok;
    return -1;
}

static int32_t sr_suffix_query_skip1(const sr_suffix_index_t* s, const int32_t* seq, int32_t n_seq, sr_piece_cache_t* pc) {
    if (n_seq < 4) return -1;
    char cur_s[SR_TOK_PIECE_CAP];
    sr_trim_copy(sr_pcache_get(pc, seq[n_seq - 1]), cur_s, sizeof(cur_s), false);
    if (!cur_s[0]) return -1;
    static const char* const skip_ops[] = { "=", "+", "-", "*", "/", "(", "[", "{", ",", ":", "in", "not" };
    for (size_t i = 0; i < sizeof(skip_ops) / sizeof(skip_ops[0]); ++i) {
        if (strcmp(cur_s, skip_ops[i]) == 0) return -1;
    }

    int32_t kb[3] = { seq[n_seq - 4], seq[n_seq - 3], seq[n_seq - 1] };
    const sr_fanout_slot_t* bslot = sr_fmap_find(&s->skip1_bridge, kb, 3);
    int32_t btok = -1;
    uint32_t bcnt = 0, btot = 0;
    if (sr_fmap_best(bslot, &btok, &bcnt, &btot)) {
        if (btok != seq[n_seq - 1] && btot >= 1 && ((double)bcnt / (double)btot) >= 0.85) return btok;
    }

    int32_t ka[3] = { seq[n_seq - 4], seq[n_seq - 3], seq[n_seq - 2] };
    const sr_fanout_slot_t* aslot = sr_fmap_find(&s->skip1_after, ka, 3);
    int32_t atok = -1;
    uint32_t acnt = 0, atot = 0;
    if (sr_fmap_best(aslot, &atok, &acnt, &atot)) {
        char opener_s[SR_TOK_PIECE_CAP];
        sr_trim_copy(sr_pcache_get(pc, seq[n_seq - 2]), opener_s, sizeof(opener_s), false);
        bool opens = sr_ends_with(opener_s, "(") || sr_ends_with(opener_s, "[");
        if (atok != seq[n_seq - 1] && (atot >= 2 || opens) && ((double)acnt / (double)atot) >= 0.85) return atok;
    }
    return -1;
}

/* =========================================================================
 * Live Symbol Trie (Compound Multi-Token Identifiers with Ambiguity Guard)
 * ========================================================================= */

typedef struct {
    int32_t key[2];
    int32_t cont[SR_SYM_CONT_MAX];
    uint8_t klen;
    uint8_t clen;
    uint8_t ambiguous;
    uint8_t occupied;
} sr_sym_slot_t;

typedef struct {
    sr_sym_slot_t*    slots;
    uint32_t          cap;
    uint32_t          count;
    int32_t           pending[SR_SYM_CONT_MAX + 2];
    int32_t           n_pending;
    sr_piece_cache_t* pc;
    bool              entity_mode;
} sr_symbol_trie_t;

static void sr_sym_init(sr_symbol_trie_t* st, sr_piece_cache_t* pc) {
    st->cap = 1024;
    st->count = 0;
    st->n_pending = 0;
    st->pc = pc;
    st->entity_mode = false;
    st->slots = (sr_sym_slot_t*)calloc(st->cap, sizeof(sr_sym_slot_t));
}

static void sr_sym_free(sr_symbol_trie_t* st) {
    free(st->slots);
    st->slots = NULL;
    st->cap = 0;
}

static void sr_sym_rehash(sr_symbol_trie_t* st) {
    uint32_t new_cap = st->cap * 2;
    sr_sym_slot_t* ns = (sr_sym_slot_t*)calloc(new_cap, sizeof(sr_sym_slot_t));
    if (!ns) return;
    uint32_t mask = new_cap - 1;
    for (uint32_t i = 0; i < st->cap; ++i) {
        if (!st->slots[i].occupied) continue;
        uint32_t idx = (uint32_t)sr_hash_seq(st->slots[i].key, st->slots[i].klen) & mask;
        while (ns[idx].occupied) idx = (idx + 1) & mask;
        ns[idx] = st->slots[i];
    }
    free(st->slots);
    st->slots = ns;
    st->cap = new_cap;
}

static void sr_sym_put(sr_symbol_trie_t* st, const int32_t* key, uint8_t klen, const int32_t* cont, uint8_t clen) {
    if (clen == 0) return;
    if (clen > SR_SYM_CONT_MAX) clen = SR_SYM_CONT_MAX;
    if ((st->count + 1) * 10 >= st->cap * 6) sr_sym_rehash(st);
    uint32_t mask = st->cap - 1;
    uint32_t idx = (uint32_t)sr_hash_seq(key, klen) & mask;
    while (st->slots[idx].occupied) {
        sr_sym_slot_t* s = &st->slots[idx];
        if (s->klen == klen && memcmp(s->key, key, klen * sizeof(int32_t)) == 0) {
            if (!s->ambiguous) {
                if (s->clen != clen || memcmp(s->cont, cont, clen * sizeof(int32_t)) != 0) {
                    s->ambiguous = 1;
                    s->clen = 0;
                }
            }
            return;
        }
        idx = (idx + 1) & mask;
    }
    sr_sym_slot_t* s = &st->slots[idx];
    s->occupied = 1;
    s->klen = klen;
    s->clen = clen;
    s->ambiguous = 0;
    memcpy(s->key, key, klen * sizeof(int32_t));
    memcpy(s->cont, cont, clen * sizeof(int32_t));
    st->count++;
}

static bool sr_is_ident_piece(const char* s) {
    if (!s || !*s) return false;
    const unsigned char* p = (const unsigned char*)s;
    if (*p == ' ' || *p == '.') p++;
    if (!(*p == '_' || isalpha(*p))) return false;
    p++;
    while (*p) {
        if (!(*p == '_' || isalnum(*p))) return false;
        p++;
    }
    return true;
}

static void sr_sym_flush(sr_symbol_trie_t* st) {
    if (st->n_pending >= 2) {
        char full[256];
        size_t flen = 0;
        full[0] = '\0';
        for (int i = 0; i < st->n_pending; ++i) {
            const char* p = sr_pcache_get(st->pc, st->pending[i]);
            size_t lp = strlen(p);
            if (flen + lp < sizeof(full)) {
                memcpy(full + flen, p, lp);
                flen += lp;
                full[flen] = '\0';
            }
        }
        const char* bare = full;
        while (*bare == ' ' || *bare == '.') bare++;
        if (strlen(bare) >= 5) {
            char s0[SR_TOK_PIECE_CAP];
            sr_trim_copy(sr_pcache_get(st->pc, st->pending[0]), s0, sizeof(s0), false);
            if (strlen(s0) >= 2) {
                int32_t k1[2] = { st->pending[0], 0 };
                sr_sym_put(st, k1, 1, st->pending + 1, (uint8_t)(st->n_pending - 1));
            }
            if (st->n_pending >= 3) {
                sr_sym_put(st, st->pending, 2, st->pending + 2, (uint8_t)(st->n_pending - 2));
            }
        }
    }
    st->n_pending = 0;
}

static bool sr_is_entity_piece(const char* s) {
    if (!s || !s[0]) return false;
    const unsigned char* p = (const unsigned char*)s;
    if (*p == ' ') p++;
    if (!*p) return false;
    while (*p) {
        if (!(isalnum(*p) || *p == '-' || *p == '\'')) return false;
        p++;
    }
    return true;
}

static bool sr_is_entity_connector(const char* t) {
    return strcmp(t, "of") == 0 || strcmp(t, "the") == 0 ||
           strcmp(t, "and") == 0 || strcmp(t, "for") == 0 || strcmp(t, "in") == 0;
}

static void sr_sym_observe(sr_symbol_trie_t* st, int32_t tok) {
    const char* s = sr_pcache_get(st->pc, tok);
    if (st->entity_mode) {
        if (!sr_is_entity_piece(s)) {
            sr_sym_flush(st);
            return;
        }
        const char* t = (s[0] == ' ') ? (s + 1) : s;
        bool starts_upper = isupper((unsigned char)t[0]) != 0;
        if (st->n_pending == 0) {
            if (starts_upper) {
                st->pending[0] = tok;
                st->n_pending = 1;
            }
        } else if (s[0] == ' ') {
            if ((starts_upper || sr_is_entity_connector(t)) && st->n_pending < SR_SYM_CONT_MAX + 2) {
                st->pending[st->n_pending++] = tok;
            } else {
                sr_sym_flush(st);
                if (starts_upper) {
                    st->pending[0] = tok;
                    st->n_pending = 1;
                }
            }
        } else if (st->n_pending < SR_SYM_CONT_MAX + 2) {
            st->pending[st->n_pending++] = tok;
        }
        return;
    }

    if (sr_is_ident_piece(s)) {
        if (s[0] == ' ' || s[0] == '.') {
            sr_sym_flush(st);
            st->pending[0] = tok;
            st->n_pending = 1;
        } else {
            if (st->n_pending < SR_SYM_CONT_MAX + 2) {
                st->pending[st->n_pending++] = tok;
            }
        }
    } else {
        sr_sym_flush(st);
    }
}

static void sr_sym_seed(sr_symbol_trie_t* st, const int32_t* toks, int32_t n) {
    int32_t saved[SR_SYM_CONT_MAX + 2];
    int32_t saved_n = st->n_pending;
    memcpy(saved, st->pending, sizeof(saved));
    st->n_pending = 0;
    for (int32_t i = 0; i < n; ++i) sr_sym_observe(st, toks[i]);
    sr_sym_flush(st);
    memcpy(st->pending, saved, sizeof(saved));
    st->n_pending = saved_n;
}

static const sr_sym_slot_t* sr_sym_query(const sr_symbol_trie_t* st, const int32_t* seq, int32_t n) {
    if (!st || !st->slots || st->count == 0) return NULL;
    uint32_t mask = st->cap - 1;
    for (int ord = 2; ord >= 1; --ord) {
        if (n < ord) continue;
        const int32_t* key = seq + (n - ord);
        uint32_t idx = (uint32_t)sr_hash_seq(key, ord) & mask;
        for (uint32_t step = 0; step < st->cap; ++step) {
            const sr_sym_slot_t* s = &st->slots[(idx + step) & mask];
            if (!s->occupied) break;
            if (s->klen == (uint8_t)ord && memcmp(s->key, key, (size_t)ord * sizeof(int32_t)) == 0) {
                if (!s->ambiguous && s->clen > 0) return s;
                break;
            }
        }
    }
    return NULL;
}

/* =========================================================================
 * AST-Lite Stateful Code, Fence, Bracket & Indentation Tracker
 * ========================================================================= */

typedef struct {
    bool    in_code;
    bool    in_think;
    int32_t paren_depth;
    int32_t last_code_indent;
    bool    last_ended_colon;
    bool    last_is_dedent;
    char    cur_line[256];
    int32_t cur_line_len;
    char    tail_text[65];
    int32_t tail_len;
} sr_code_state_t;

static void sr_cstate_init(sr_code_state_t* cs, bool initial_in_code) {
    memset(cs, 0, sizeof(*cs));
    cs->in_code = initial_in_code;
}

static void sr_cstate_append_tail(sr_code_state_t* cs, const char* piece) {
    size_t lp = strlen(piece);
    if (lp >= 64) {
        memcpy(cs->tail_text, piece + (lp - 64), 64);
        cs->tail_text[64] = '\0';
        cs->tail_len = 64;
        return;
    }
    int32_t keep = 64 - (int32_t)lp;
    if (cs->tail_len > keep) {
        memmove(cs->tail_text, cs->tail_text + (cs->tail_len - keep), (size_t)keep);
        cs->tail_len = keep;
    }
    memcpy(cs->tail_text + cs->tail_len, piece, lp);
    cs->tail_len += (int32_t)lp;
    cs->tail_text[cs->tail_len] = '\0';
}

static bool sr_matches_code_fence_nl(const char* tail, int32_t len) {
    if (len < 4 || tail[len - 1] != '\n') return false;
    const char* p = strstr(tail, "```");
    while (p) {
        const char* next_tick = strstr(p + 3, "```");
        if (!next_tick) {
            bool valid_lang = true;
            for (const char* q = p + 3; q < tail + len - 1; ++q) {
                unsigned char c = (unsigned char)*q;
                if (!(isalnum(c) || c == '_' || c == '+' || c == '-')) { valid_lang = false; break; }
            }
            return valid_lang;
        }
        p = next_tick;
    }
    return false;
}

static bool sr_matches_code_starter(const char* tail) {
    static const char* const starters[] = { "from ", "import ", "def ", "class ", "#include " };
    for (size_t i = 0; i < sizeof(starters) / sizeof(starters[0]); ++i) {
        const char* p = tail;
        while ((p = strstr(p, starters[i])) != NULL) {
            if (p == tail || p[-1] == '\n') return true;
            p++;
        }
    }
    return false;
}

static void sr_cstate_update(sr_code_state_t* cs, const char* piece) {
    if (!piece || !*piece) return;
    sr_cstate_append_tail(cs, piece);

    if (strstr(cs->tail_text, "<think>")) {
        cs->in_think = true;
        cs->in_code = false;
    }
    const char* end_think = strstr(cs->tail_text, "</think>");
    if (end_think) {
        cs->in_think = false;
        const char* rest = end_think + 8;
        size_t rlen = strlen(rest);
        memmove(cs->tail_text, rest, rlen + 1);
        cs->tail_len = (int32_t)rlen;
    }

    if (!cs->in_think && (strchr(piece, '`') || strchr(piece, '\n'))) {
        if (strstr(piece, "```")) {
            char trimmed[SR_TOK_PIECE_CAP];
            sr_trim_copy(piece, trimmed, sizeof(trimmed), false);
            if (sr_ends_with(trimmed, "```")) cs->in_code = !cs->in_code;
            else cs->in_code = true;
        } else {
            const char* sub16 = (cs->tail_len > 16) ? (cs->tail_text + cs->tail_len - 16) : cs->tail_text;
            if (strstr(sub16, "```")) {
                if (sr_matches_code_fence_nl(cs->tail_text, cs->tail_len)) {
                    cs->in_code = true;
                } else {
                    char t_end[65];
                    sr_trim_copy(cs->tail_text, t_end, sizeof(t_end), false);
                    if (sr_ends_with(t_end, "```")) cs->in_code = !cs->in_code;
                }
            } else if (!cs->in_code && sr_matches_code_starter(cs->tail_text)) {
                cs->in_code = true;
            }
        }
    }

    for (const char* p = piece; *p; ++p) {
        char ch = *p;
        if (ch == '(' || ch == '[' || ch == '{') cs->paren_depth++;
        else if ((ch == ')' || ch == ']' || ch == '}') && cs->paren_depth > 0) cs->paren_depth--;

        if (ch == '\n') {
            cs->cur_line[cs->cur_line_len] = '\0';
            if (!sr_is_ws_only(cs->cur_line)) {
                int32_t lead = 0;
                while (cs->cur_line[lead] == ' ') lead++;
                if (lead > 0 && (lead % 4) == 3) lead++;
                cs->last_code_indent = lead;

                char no_comment[256];
                sr_trim_copy(cs->cur_line, no_comment, sizeof(no_comment), false);
                char* hash_pos = strchr(no_comment, '#');
                if (hash_pos) {
                    *hash_pos = '\0';
                    size_t nl = strlen(no_comment);
                    while (nl > 0 && isspace((unsigned char)no_comment[nl - 1])) no_comment[--nl] = '\0';
                }
                size_t nc_len = strlen(no_comment);
                cs->last_ended_colon = (nc_len > 0 && no_comment[nc_len - 1] == ':');

                char first_word[32] = {0};
                size_t wi = 0;
                while (no_comment[wi] && no_comment[wi] != '(' && !isspace((unsigned char)no_comment[wi]) && wi < 31) {
                    first_word[wi] = no_comment[wi];
                    wi++;
                }
                first_word[wi] = '\0';
                cs->last_is_dedent = false;
                if (!cs->last_ended_colon) {
                    for (int d = 0; d < SR_DEDENT_COUNT; ++d) {
                        if (strcmp(first_word, SR_DEDENT_STARTERS[d]) == 0) {
                            cs->last_is_dedent = true;
                            break;
                        }
                    }
                }
            }
            cs->cur_line_len = 0;
            cs->cur_line[0] = '\0';
        } else if (cs->cur_line_len < 254) {
            cs->cur_line[cs->cur_line_len++] = ch;
            cs->cur_line[cs->cur_line_len] = '\0';
        }
    }
}

static int32_t sr_cstate_expected_indent(const sr_code_state_t* cs) {
    if (!cs->in_code || cs->paren_depth > 0) return -1;
    if (cs->last_ended_colon) return cs->last_code_indent + 4;
    if (cs->last_is_dedent) return (cs->last_code_indent >= 4) ? (cs->last_code_indent - 4) : 0;
    return cs->last_code_indent;
}

/* =========================================================================
 * Immutable Model Code Pattern Bank + BPE Indentation Probe
 * ========================================================================= */

struct sweep_code_bank {
    sweep_tokenize_cb  tok_cb;
    sweep_tok_piece_cb piece_cb;
    void*              user_data;
    int32_t            indent_before_space[5]; /* indices 1..4 -> spaces 4,8,12,16 */
    int32_t            indent_tokens[5];
    sr_trans_map_t     transitions;
    sr_trans_map_t     prose_transitions;
};

static int32_t sr_indent_slot(int32_t logical_spaces) {
    if (logical_spaces == 4) return 1;
    if (logical_spaces == 8) return 2;
    if (logical_spaces == 12) return 3;
    if (logical_spaces == 16) return 4;
    return 0;
}

static void sr_probe_indentation(sweep_code_bank_t* bank, sr_piece_cache_t* pc) {
    if (!bank->tok_cb) return;
    int32_t toks[256];

    if (bank->piece_cb) {
        int32_t n = bank->tok_cb(bank->user_data, SR_INDENT_PROBE_SPACE_PREFIX, toks, 256);
        for (int32_t i = 0; i < n - 1; ++i) {
            const char* s_cur = sr_pcache_get(pc, toks[i]);
            const char* s_nxt = sr_pcache_get(pc, toks[i + 1]);
            if (sr_ends_with(s_cur, "\n") && sr_all_spaces(s_nxt)) {
                const char* s_nxt2 = (i + 2 < n) ? sr_pcache_get(pc, toks[i + 2]) : "";
                int32_t logical = (int32_t)strlen(s_nxt) + (s_nxt2[0] == ' ' ? 1 : 0);
                int32_t slot = sr_indent_slot(logical);
                if (slot > 0 && bank->indent_before_space[slot] < 0) {
                    bank->indent_before_space[slot] = toks[i + 1];
                }
            }
        }

        n = bank->tok_cb(bank->user_data, SR_INDENT_PROBE_EXACT, toks, 256);
        for (int32_t i = 0; i < n - 1; ++i) {
            const char* s_cur = sr_pcache_get(pc, toks[i]);
            const char* s_nxt = sr_pcache_get(pc, toks[i + 1]);
            if (sr_ends_with(s_cur, "\n") && sr_all_spaces(s_nxt)) {
                int32_t slot = sr_indent_slot((int32_t)strlen(s_nxt));
                if (slot > 0) bank->indent_tokens[slot] = toks[i + 1];
            }
        }
    }

    for (int s = 1; s <= 4; ++s) {
        int32_t spaces_m1 = s * 4 - 1;
        if (bank->indent_before_space[s] < 0) {
            char sp[20];
            memset(sp, ' ', (size_t)spaces_m1);
            sp[spaces_m1] = '\0';
            if (bank->tok_cb(bank->user_data, sp, toks, 8) == 1) {
                bank->indent_before_space[s] = toks[0];
            }
        }
        if (bank->indent_tokens[s] < 0) {
            char sp[20];
            memset(sp, ' ', (size_t)(s * 4));
            sp[s * 4] = '\0';
            if (bank->tok_cb(bank->user_data, sp, toks, 8) == 1) {
                bank->indent_tokens[s] = toks[0];
            }
        }
    }
}

typedef struct {
    int32_t  prefix[4];
    int32_t  cont[4];
    uint8_t  plen;
    uint8_t  clen;
    uint32_t count;
} sr_freq_entry_t;

static void sr_collect_transitions(
    const char* const* spans,
    size_t             n_spans,
    sweep_tokenize_cb  tok_cb,
    void*              user_data,
    sr_piece_cache_t*  pc,
    sr_symbol_trie_t*  sym_opt,
    bool               stop_on_nl,
    double             min_ratio_long,
    double             min_ratio_2,
    bool               skip_punct_prefixes,
    int32_t            cont_max,
    sr_trans_map_t*    out_map
) {
    if (!tok_cb || n_spans == 0) return;

    size_t cap = 4096;
    size_t len = 0;
    sr_freq_entry_t* entries = (sr_freq_entry_t*)calloc(cap, sizeof(sr_freq_entry_t));
    if (!entries) return;

    int32_t toks[512];
    for (size_t si = 0; si < n_spans; ++si) {
        if (!spans[si] || !spans[si][0]) continue;
        int32_t n_toks = tok_cb(user_data, spans[si], toks, 512);
        if (sym_opt && n_toks >= 2) sr_sym_seed(sym_opt, toks, n_toks);
        if (n_toks < 3) continue;

        for (int32_t n = 4; n >= 2; --n) {
            for (int32_t i = 0; i <= n_toks - n - 1; ++i) {
                int32_t cont[4];
                int32_t clen = 0;
                int32_t limit = n_toks - (i + n);
                if (limit > cont_max) limit = cont_max;
                for (int32_t c = 0; c < limit; ++c) {
                    int32_t nxt = toks[i + n + c];
                    cont[clen++] = nxt;
                    if (stop_on_nl && pc && sr_ends_with(sr_pcache_get(pc, nxt), "\n")) break;
                }
                if (clen == 0) continue;

                int found = 0;
                for (size_t e = 0; e < len; ++e) {
                    if (entries[e].plen == (uint8_t)n &&
                        entries[e].clen == (uint8_t)clen &&
                        memcmp(entries[e].prefix, toks + i, (size_t)n * sizeof(int32_t)) == 0 &&
                        memcmp(entries[e].cont, cont, (size_t)clen * sizeof(int32_t)) == 0) {
                        entries[e].count++;
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    if (len >= cap) {
                        cap *= 2;
                        sr_freq_entry_t* ne = (sr_freq_entry_t*)realloc(entries, cap * sizeof(sr_freq_entry_t));
                        if (!ne) break;
                        entries = ne;
                    }
                    entries[len].plen = (uint8_t)n;
                    entries[len].clen = (uint8_t)clen;
                    memcpy(entries[len].prefix, toks + i, (size_t)n * sizeof(int32_t));
                    memcpy(entries[len].cont, cont, (size_t)clen * sizeof(int32_t));
                    entries[len].count = 1;
                    len++;
                }
            }
        }
    }

    uint8_t* done = (uint8_t*)calloc(len + 1, 1);
    for (size_t i = 0; i < len; ++i) {
        if (done[i]) continue;
        done[i] = 1;
        uint32_t tot = entries[i].count;
        size_t best_idx = i;
        for (size_t j = i + 1; j < len; ++j) {
            if (!done[j] &&
                entries[j].plen == entries[i].plen &&
                memcmp(entries[j].prefix, entries[i].prefix, entries[i].plen * sizeof(int32_t)) == 0) {
                done[j] = 1;
                tot += entries[j].count;
                if (entries[j].count > entries[best_idx].count) best_idx = j;
            }
        }

        if (skip_punct_prefixes && pc) {
            bool all_punct = true;
            for (int p = 0; p < entries[best_idx].plen; ++p) {
                char ts[SR_TOK_PIECE_CAP];
                sr_trim_copy(sr_pcache_get(pc, entries[best_idx].prefix[p]), ts, sizeof(ts), false);
                if (ts[0] && !(strlen(ts) == 1 && strchr(":,([{", ts[0]))) {
                    all_punct = false;
                    break;
                }
            }
            if (all_punct) continue;
        }

        double ratio = (double)entries[best_idx].count / (double)tot;
        uint8_t plen = entries[best_idx].plen;
        if (plen >= 3 && ratio >= min_ratio_long) {
            sr_tmap_put(out_map, entries[best_idx].prefix, plen, entries[best_idx].cont, entries[best_idx].clen);
        } else if (plen == 2 && ratio >= min_ratio_2) {
            if (skip_punct_prefixes && pc) {
                char joined[128];
                joined[0] = '\0';
                for (int p = 0; p < 2; ++p) strncat(joined, sr_pcache_get(pc, entries[best_idx].prefix[p]), sizeof(joined) - strlen(joined) - 1);
                char trimmed[128];
                sr_trim_copy(joined, trimmed, sizeof(trimmed), false);
                if (strlen(trimmed) < 4) continue;
            }
            sr_tmap_put(out_map, entries[best_idx].prefix, plen, entries[best_idx].cont, entries[best_idx].clen);
        }
    }

    free(done);
    free(entries);
}

SWEEP_ROUTER_API sweep_code_bank_t* sweep_code_bank_create(
    sweep_tokenize_cb  tok_cb,
    sweep_tok_piece_cb piece_cb,
    void*              user_data
) {
    sweep_code_bank_t* bank = (sweep_code_bank_t*)calloc(1, sizeof(sweep_code_bank_t));
    if (!bank) return NULL;
    bank->tok_cb = tok_cb;
    bank->piece_cb = piece_cb;
    bank->user_data = user_data;
    for (int i = 0; i < 5; ++i) {
        bank->indent_before_space[i] = -1;
        bank->indent_tokens[i] = -1;
    }
    sr_tmap_init(&bank->transitions, 1024);
    sr_tmap_init(&bank->prose_transitions, 512);

    if (tok_cb) {
        sr_piece_cache_t pc;
        sr_pcache_init(&pc, piece_cb, user_data, 4096);
        sr_probe_indentation(bank, &pc);
        sr_collect_transitions(
            SR_CODE_IDIOMS,
            sizeof(SR_CODE_IDIOMS) / sizeof(SR_CODE_IDIOMS[0]),
            tok_cb, user_data, &pc, NULL,
            true, 0.80, 0.92, true, 3, &bank->transitions
        );
        sr_collect_transitions(
            SR_PROSE_COLLOCATIONS,
            sizeof(SR_PROSE_COLLOCATIONS) / sizeof(SR_PROSE_COLLOCATIONS[0]),
            tok_cb, user_data, &pc, NULL,
            false, 0.85, 0.90, true, 3, &bank->prose_transitions
        );
        sr_pcache_free(&pc);
    }
    return bank;
}

SWEEP_ROUTER_API void sweep_code_bank_free(sweep_code_bank_t* bank) {
    if (!bank) return;
    sr_tmap_free(&bank->transitions);
    sr_tmap_free(&bank->prose_transitions);
    free(bank);
}

SWEEP_ROUTER_API int32_t sweep_code_bank_indent_token(const sweep_code_bank_t* bank, int32_t spaces) {
    if (!bank) return -1;
    int32_t slot = sr_indent_slot(spaces);
    if (slot <= 0) return -1;
    return bank->indent_before_space[slot];
}

/* =========================================================================
 * Prompt Code Signature & Identifier Extractor
 * ========================================================================= */

static void sr_span_add(char** spans, int32_t* n_spans, int32_t max_spans, const char* s) {
    if (!s || sr_is_ws_only(s) || *n_spans >= max_spans) return;
    for (int32_t i = 0; i < *n_spans; ++i) {
        if (strcmp(spans[i], s) == 0) return;
    }
    size_t len = strlen(s);
    char* copy = (char*)malloc(len + 1);
    if (!copy) return;
    memcpy(copy, s, len + 1);
    spans[(*n_spans)++] = copy;
}

static void sr_extract_prompt_spans(const char* prompt_text, char** spans, int32_t* n_spans, int32_t max_spans) {
    *n_spans = 0;
    if (!prompt_text || !*prompt_text) return;

    /* 1. Fenced code blocks ```...\n...``` */
    const char* p = prompt_text;
    while ((p = strstr(p, "```")) != NULL && *n_spans < max_spans) {
        const char* nl = strchr(p + 3, '\n');
        if (!nl) break;
        const char* end = strstr(nl + 1, "```");
        if (!end) break;
        size_t blen = (size_t)(end - (nl + 1));
        if (blen > 0 && blen < 4096) {
            char* blk = (char*)malloc(blen + 1);
            if (blk) {
                memcpy(blk, nl + 1, blen);
                blk[blen] = '\0';
                sr_span_add(spans, n_spans, max_spans, blk);
                free(blk);
            }
        }
        p = end + 3;
    }

    /* Strip special <|...|> and </?think> markers into clean copy */
    size_t plen = strlen(prompt_text);
    char* clean = (char*)malloc(plen + 1);
    if (!clean) return;
    size_t ci = 0;
    for (size_t i = 0; i < plen;) {
        if (prompt_text[i] == '<' && prompt_text[i + 1] == '|') {
            const char* close = strstr(prompt_text + i + 2, "|>");
            if (close) { clean[ci++] = '\n'; i = (size_t)(close + 2 - prompt_text); continue; }
        } else if (strncmp(prompt_text + i, "<think>", 7) == 0) {
            clean[ci++] = '\n'; i += 7; continue;
        } else if (strncmp(prompt_text + i, "</think>", 8) == 0) {
            clean[ci++] = '\n'; i += 8; continue;
        }
        clean[ci++] = prompt_text[i++];
    }
    clean[ci] = '\0';

    /* 2. Inline backticks `...` */
    p = clean;
    while ((p = strchr(p, '`')) != NULL && *n_spans < max_spans) {
        const char* q = strchr(p + 1, '`');
        if (!q) break;
        bool has_nl = false;
        for (const char* r = p + 1; r < q; ++r) {
            if (*r == '\n') { has_nl = true; break; }
        }
        size_t slen = (size_t)(q - (p + 1));
        if (!has_nl && slen >= 2 && slen <= 120) {
            char tmp[128];
            memcpy(tmp, p + 1, slen);
            tmp[slen] = '\0';
            sr_span_add(spans, n_spans, max_spans, tmp);
        }
        p = q + 1;
    }

    /* 3. Identifiers, signatures foo(...), class Name, dotted a.b, snake/CamelCase */
    for (size_t i = 0; i < ci && *n_spans < max_spans;) {
        unsigned char ch = (unsigned char)clean[i];
        bool boundary = (i == 0) || !(isalnum((unsigned char)clean[i - 1]) || clean[i - 1] == '_');
        if (boundary && (isalpha(ch) || ch == '_')) {
            size_t start = i;
            size_t j = i;
            bool has_underscore = false, has_upper_mid = false, seen_lower = false;
            while (j < ci && (isalnum((unsigned char)clean[j]) || clean[j] == '_')) {
                if (clean[j] == '_') has_underscore = true;
                else if (islower((unsigned char)clean[j])) seen_lower = true;
                else if (isupper((unsigned char)clean[j]) && seen_lower) has_upper_mid = true;
                j++;
            }
            size_t tok_len = j - start;

            /* class Name */
            if (tok_len == 5 && memcmp(clean + start, "class", 5) == 0 && j < ci && isspace((unsigned char)clean[j])) {
                size_t k = j;
                while (k < ci && (clean[k] == ' ' || clean[k] == '\t')) k++;
                if (k < ci && (isalpha((unsigned char)clean[k]) || clean[k] == '_')) {
                    size_t cs = k;
                    while (k < ci && (isalnum((unsigned char)clean[k]) || clean[k] == '_')) k++;
                    if (k - cs < 80) {
                        char buf[128];
                        snprintf(buf, sizeof(buf), "class %.*s:", (int)(k - cs), clean + cs);
                        sr_span_add(spans, n_spans, max_spans, buf);
                        snprintf(buf, sizeof(buf), " %.*s(", (int)(k - cs), clean + cs);
                        sr_span_add(spans, n_spans, max_spans, buf);
                    }
                }
            }

            /* Dotted chain a.b.c */
            if (j < ci && clean[j] == '.' && j + 1 < ci && (isalpha((unsigned char)clean[j + 1]) || clean[j + 1] == '_')) {
                size_t dk = j;
                while (dk < ci && clean[dk] == '.' && dk + 1 < ci && (isalpha((unsigned char)clean[dk + 1]) || clean[dk + 1] == '_')) {
                    dk++;
                    while (dk < ci && (isalnum((unsigned char)clean[dk]) || clean[dk] == '_')) dk++;
                }
                if (dk - start < 120) {
                    char buf[128];
                    snprintf(buf, sizeof(buf), " %.*s", (int)(dk - start), clean + start);
                    sr_span_add(spans, n_spans, max_spans, buf);
                    sr_span_add(spans, n_spans, max_spans, buf + 1);
                }
                i = dk;
                continue;
            }

            /* Signature name(...) */
            if (j < ci && clean[j] == '(' && tok_len > 0) {
                size_t k = j + 1;
                while (k < ci && clean[k] != ')' && clean[k] != '(' && clean[k] != '\n' && (k - j) <= 120) k++;
                if (k < ci && clean[k] == ')') {
                    k++;
                    const char* arrow = clean + k;
                    while (*arrow == ' ' || *arrow == '\t') arrow++;
                    if (arrow[0] == '-' && arrow[1] == '>') {
                        size_t ak = (size_t)(arrow + 2 - clean);
                        while (ak < ci && clean[ak] != '\n' && clean[ak] != ':' && clean[ak] != '{' && (ak - start) < 160) ak++;
                        k = ak;
                    }
                    if (k - start < 160) {
                        char sig[168], buf[192];
                        memcpy(sig, clean + start, k - start);
                        sig[k - start] = '\0';
                        while (strlen(sig) > 0 && isspace((unsigned char)sig[strlen(sig) - 1])) sig[strlen(sig) - 1] = '\0';
                        if (strstr(sig, "self")) snprintf(buf, sizeof(buf), "    def %s:", sig);
                        else snprintf(buf, sizeof(buf), "def %s:", sig);
                        sr_span_add(spans, n_spans, max_spans, buf);
                        snprintf(buf, sizeof(buf), " %s:", sig);
                        sr_span_add(spans, n_spans, max_spans, buf);
                        snprintf(buf, sizeof(buf), " %s", sig);
                        sr_span_add(spans, n_spans, max_spans, buf);
                        sr_span_add(spans, n_spans, max_spans, sig);
                    }
                }
            }

            if ((has_underscore || (isupper((unsigned char)clean[start]) && has_upper_mid)) && tok_len >= 4 && tok_len < 100) {
                char buf[128];
                snprintf(buf, sizeof(buf), " %.*s", (int)tok_len, clean + start);
                sr_span_add(spans, n_spans, max_spans, buf);
                sr_span_add(spans, n_spans, max_spans, buf + 1);
            }
            i = j;
        } else {
            i++;
        }
    }
    free(clean);
}

/* =========================================================================
 * Main Router Lifecycle & Unified Speculative Cascade
 * ========================================================================= */

struct sweep_router {
    const sweep_code_bank_t* bank;
    sweep_tokenize_cb        tok_cb;
    sweep_is_eog_cb          eog_cb;
    void*                    user_data;
    sr_piece_cache_t         pc;
    sr_suffix_index_t        gen_index;
    sr_suffix_index_t        prompt_index;
    sr_symbol_trie_t         symbol_trie;
    sr_symbol_trie_t         entity_trie;
    sr_trans_map_t           prompt_code_table;
    sr_code_state_t          code_state;
    int32_t*                 history;
    int32_t                  n_history;
    int32_t                  cap_history;
};

static bool sr_is_glue_token(sr_piece_cache_t* pc, int32_t tok) {
    char w[32];
    sr_trim_copy(sr_pcache_get(pc, tok), w, sizeof(w), true);
    if (!w[0]) return false;
    for (size_t i = 0; i < sizeof(SR_GLUE_WORDS) / sizeof(SR_GLUE_WORDS[0]); ++i) {
        if (strcmp(w, SR_GLUE_WORDS[i]) == 0) return true;
    }
    return false;
}

static bool sr_check_eog(const sweep_router_t* r, int32_t tok) {
    if (tok < 0) return true;
    return r->eog_cb ? r->eog_cb(r->user_data, tok) : false;
}

static void sr_append_history(sweep_router_t* r, int32_t tok) {
    if (r->n_history >= r->cap_history) {
        int32_t nc = r->cap_history * 2;
        int32_t* nh = (int32_t*)realloc(r->history, (size_t)nc * sizeof(int32_t));
        if (!nh) return;
        r->history = nh;
        r->cap_history = nc;
    }
    r->history[r->n_history++] = tok;
}

SWEEP_ROUTER_API sweep_router_t* sweep_router_create(
    const sweep_code_bank_t* bank,
    sweep_tokenize_cb        tok_cb,
    sweep_tok_piece_cb       piece_cb,
    sweep_is_eog_cb          eog_cb,
    void*                    user_data,
    const int32_t*           prompt_tokens,
    int32_t                  n_prompt,
    const char*              prompt_text
) {
    sweep_router_t* r = (sweep_router_t*)calloc(1, sizeof(sweep_router_t));
    if (!r) return NULL;
    r->bank = bank;
    r->tok_cb = tok_cb ? tok_cb : (bank ? bank->tok_cb : NULL);
    r->eog_cb = eog_cb;
    r->user_data = user_data ? user_data : (bank ? bank->user_data : NULL);

    sweep_tok_piece_cb pcb = piece_cb ? piece_cb : (bank ? bank->piece_cb : NULL);
    sr_pcache_init(&r->pc, pcb, r->user_data, 16384);
    sr_suffix_init(&r->gen_index);
    sr_suffix_init(&r->prompt_index);
    sr_sym_init(&r->symbol_trie, &r->pc);
    sr_sym_init(&r->entity_trie, &r->pc);
    r->entity_trie.entity_mode = true;
    sr_tmap_init(&r->prompt_code_table, 512);

    r->cap_history = (n_prompt > 512) ? (n_prompt * 2) : 1024;
    r->history = (int32_t*)malloc((size_t)r->cap_history * sizeof(int32_t));
    r->n_history = 0;

    for (int32_t i = 0; i < n_prompt; ++i) {
        sr_append_history(r, prompt_tokens[i]);
        sr_suffix_append(&r->prompt_index, prompt_tokens[i]);
    }
    if (n_prompt > 0 && prompt_tokens) {
        sr_sym_seed(&r->entity_trie, prompt_tokens, n_prompt);
    }

    char* reconstructed = NULL;
    const char* ptext = prompt_text;
    if ((!ptext || !ptext[0]) && pcb && n_prompt > 0) {
        int32_t start = (n_prompt > 1024) ? (n_prompt - 1024) : 0;
        size_t cap = (size_t)(n_prompt - start) * 16 + 64;
        reconstructed = (char*)malloc(cap);
        if (reconstructed) {
            size_t pos = 0;
            for (int32_t i = start; i < n_prompt; ++i) {
                const char* ps = sr_pcache_get(&r->pc, prompt_tokens[i]);
                size_t lp = strlen(ps);
                if (pos + lp + 1 >= cap) {
                    cap = (pos + lp + 1) * 2;
                    char* nr = (char*)realloc(reconstructed, cap);
                    if (!nr) break;
                    reconstructed = nr;
                }
                memcpy(reconstructed + pos, ps, lp);
                pos += lp;
            }
            reconstructed[pos] = '\0';
            ptext = reconstructed;
        }
    }

    bool initial_in_code = false;
    if (ptext && ptext[0]) {
        size_t plen = strlen(ptext);
        const char* tail = (plen > 64) ? (ptext + plen - 64) : ptext;
        char ttrim[65];
        sr_trim_copy(tail, ttrim, sizeof(ttrim), false);
        if (sr_ends_with(ttrim, "```python") || sr_ends_with(tail, "```python\n") || sr_ends_with(tail, "```\n")) {
            initial_in_code = true;
        }
        if (r->tok_cb) {
            char* spans[128];
            int32_t n_spans = 0;
            sr_extract_prompt_spans(ptext, spans, &n_spans, 128);
            if (n_spans > 0) {
                sr_collect_transitions(
                    (const char* const*)spans, (size_t)n_spans,
                    r->tok_cb, r->user_data, &r->pc, &r->symbol_trie,
                    false, 0.75, 0.85, false, SR_TRANS_CONT_MAX, &r->prompt_code_table
                );
                for (int32_t i = 0; i < n_spans; ++i) free(spans[i]);
            }
        }
    }
    free(reconstructed);
    sr_cstate_init(&r->code_state, initial_in_code);
    return r;
}

SWEEP_ROUTER_API void sweep_router_free(sweep_router_t* router) {
    if (!router) return;
    sr_suffix_free(&router->gen_index);
    sr_suffix_free(&router->prompt_index);
    sr_sym_free(&router->symbol_trie);
    sr_sym_free(&router->entity_trie);
    sr_tmap_free(&router->prompt_code_table);
    sr_pcache_free(&router->pc);
    free(router->history);
    free(router);
}

SWEEP_ROUTER_API void sweep_router_observe(sweep_router_t* router, int32_t tok) {
    if (!router) return;
    sr_suffix_append(&router->gen_index, tok);
    sr_append_history(router, tok);
    sr_sym_observe(&router->symbol_trie, tok);
    sr_sym_observe(&router->entity_trie, tok);
    const char* piece = sr_pcache_get(&router->pc, tok);
    if (piece && piece[0]) sr_cstate_update(&router->code_state, piece);
}

static void sr_push_sim_token(
    sweep_router_t*  r,
    int32_t*         draft,
    int32_t*         n_draft,
    int32_t*         sim,
    int32_t*         n_sim,
    int32_t*         full_sim,
    int32_t*         n_full,
    sr_code_state_t* sim_state,
    int32_t          tok
) {
    draft[(*n_draft)++] = tok;
    sim[(*n_sim)++] = tok;
    full_sim[(*n_full)++] = tok;
    const char* p = sr_pcache_get(&r->pc, tok);
    if (p && p[0]) sr_cstate_update(sim_state, p);
}

SWEEP_ROUTER_API int32_t sweep_router_project_ex(
    sweep_router_t* router,
    int32_t         next_token,
    int32_t*        out_draft,
    int32_t         max_draft,
    bool            strict_only
) {
    if (!router || !out_draft || max_draft <= 0) return 0;
    if (max_draft > 32) max_draft = 32;

    sr_code_state_t sim_state = router->code_state;
    const char* nt_piece = sr_pcache_get(&router->pc, next_token);
    if (nt_piece && nt_piece[0]) sr_cstate_update(&sim_state, nt_piece);

    int32_t n_sim_cap = router->gen_index.n_tokens + max_draft + 4;
    int32_t n_full_cap = router->n_history + max_draft + 4;
    int32_t stack_sim[256], stack_full[512];
    int32_t* sim = (n_sim_cap <= 256) ? stack_sim : (int32_t*)malloc((size_t)n_sim_cap * sizeof(int32_t));
    int32_t* full_sim = (n_full_cap <= 512) ? stack_full : (int32_t*)malloc((size_t)n_full_cap * sizeof(int32_t));
    if (!sim || !full_sim) {
        if (sim != stack_sim) free(sim);
        if (full_sim != stack_full) free(full_sim);
        return 0;
    }

    if (router->gen_index.n_tokens > 0) {
        memcpy(sim, router->gen_index.tokens, (size_t)router->gen_index.n_tokens * sizeof(int32_t));
    }
    int32_t n_sim = router->gen_index.n_tokens;
    sim[n_sim++] = next_token;

    if (router->n_history > 0) {
        memcpy(full_sim, router->history, (size_t)router->n_history * sizeof(int32_t));
    }
    int32_t n_full = router->n_history;
    full_sim[n_full++] = next_token;

    int32_t n_draft = 0;
    int32_t allowed_max = max_draft;

    while (n_draft < allowed_max) {
        bool at_line_start_in_code = (
            sim_state.in_code &&
            router->bank != NULL &&
            sim_state.cur_line_len == 0 &&
            sr_ends_with(sr_pcache_get(&router->pc, sim[n_sim - 1]), "\n")
        );

        /* 1. Long exact suffix in generated history (L >= 4) */
        int32_t cand_long = sr_suffix_query(&router->gen_index, sim, n_sim, 4, 0.70, &router->pc, false, NULL);
        if (cand_long >= 0 && !sr_check_eog(router, cand_long)) {
            sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, cand_long);
            continue;
        }

        /* 2. AST-lite BPE indentation right after newline */
        if (at_line_start_in_code) {
            int32_t exp_sp = sr_cstate_expected_indent(&sim_state);
            int32_t ind_tok = (exp_sp > 0) ? sweep_code_bank_indent_token(router->bank, exp_sp) : -1;
            if (ind_tok >= 0 && !sr_check_eog(router, ind_tok)) {
                sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, ind_tok);
                continue;
            }
        }

        /* 3. Medium/short exact suffix in generated history (3 -> 2 with whitespace L=2 guard) */
        int32_t mlen = 0;
        int32_t cand = sr_suffix_query(&router->gen_index, sim, n_sim, 2, 0.70, &router->pc, sim_state.in_code, &mlen);
        if (cand >= 0 && !sr_check_eog(router, cand)) {
            if (mlen == 2 && n_draft == 0 && allowed_max > 3) allowed_max = 3;
            sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, cand);
            continue;
        }

        /* 4. Prompt code-signature table (in code mode) */
        if (sim_state.in_code && router->prompt_code_table.count > 0) {
            const sr_trans_slot_t* hit = sr_tmap_query(&router->prompt_code_table, full_sim, n_full);
            if (hit) {
                bool added = false;
                for (uint8_t i = 0; i < hit->clen && n_draft < allowed_max; ++i) {
                    if (sr_check_eog(router, hit->cont[i])) break;
                    sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, hit->cont[i]);
                    added = true;
                }
                if (added) continue;
            }
        }

        /* 5. Raw prompt suffix lookup (L >= 4 in code mode + non-glue guard, L >= 2 outside) */
        int32_t p_min = sim_state.in_code ? 4 : 2;
        int32_t pmlen = 0;
        int32_t pcand = sr_suffix_query(&router->prompt_index, full_sim, n_full, p_min, 0.70, &router->pc, false, &pmlen);
        if (pcand >= 0 && !sr_check_eog(router, pcand)) {
            if (!(sim_state.in_code && sr_is_glue_token(&router->pc, pcand))) {
                if (pmlen == 2 && n_draft == 0 && allowed_max > 3) allowed_max = 3;
                sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, pcand);
                continue;
            }
        }

        if (strict_only) break;

        /* 6. Unique live compound-symbol completion (code) or live entity trie (prose) */
        const sr_symbol_trie_t* trie_src = sim_state.in_code ? &router->symbol_trie : &router->entity_trie;
        const sr_sym_slot_t* shit = sr_sym_query(trie_src, sim, n_sim);
        if (shit) {
            bool added = false;
            for (uint8_t i = 0; i < shit->clen && n_draft < allowed_max; ++i) {
                if (sr_check_eog(router, shit->cont[i])) break;
                sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, shit->cont[i]);
                added = true;
            }
            if (added) continue;
        }

        /* 7. Structural Skip-1 Template Matching (code and prose) */
        if (n_sim >= 4) {
            int32_t scand = sr_suffix_query_skip1(&router->gen_index, sim, n_sim, &router->pc);
            if (scand >= 0 && !sr_check_eog(router, scand)) {
                sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, scand);
                if (n_draft == 1 && allowed_max > 2) allowed_max = 2;
                continue;
            }
        }

        /* 8. Pre-tokenized multi-language code idiom / prose collocation trie */
        int32_t cap3 = (allowed_max < 3) ? allowed_max : 3;
        if (router->bank && n_draft < cap3) {
            const sr_trans_map_t* tmap = sim_state.in_code ? &router->bank->transitions : &router->bank->prose_transitions;
            const sr_trans_slot_t* bhit = sr_tmap_query(tmap, sim, n_sim);
            if (bhit) {
                bool added = false;
                for (uint8_t i = 0; i < bhit->clen && n_draft < cap3; ++i) {
                    if (sr_check_eog(router, bhit->cont[i])) break;
                    sr_push_sim_token(router, out_draft, &n_draft, sim, &n_sim, full_sim, &n_full, &sim_state, bhit->cont[i]);
                    added = true;
                }
                if (added) continue;
            }
        }

        /* 9. Conservative order-1 fallback ONLY outside code mode */
        int32_t cap2 = (allowed_max < 2) ? allowed_max : 2;
        if (!sim_state.in_code && n_draft < cap2) {
            int32_t o1 = sr_suffix_query_order1(&router->gen_index, sim[n_sim - 1], 2, 0.75);
            if (o1 >= 0 && !sr_check_eog(router, o1)) {
                out_draft[n_draft++] = o1;
                sim[n_sim++] = o1;
                full_sim[n_full++] = o1;
                if (allowed_max > 2) allowed_max = 2;
                continue;
            }
        }

        break;
    }

    if (sim != stack_sim) free(sim);
    if (full_sim != stack_full) free(full_sim);
    return n_draft;
}

SWEEP_ROUTER_API int32_t sweep_router_project(
    sweep_router_t* router,
    int32_t         next_token,
    int32_t*        out_draft,
    int32_t         max_draft
) {
    return sweep_router_project_ex(router, next_token, out_draft, max_draft, false);
}
