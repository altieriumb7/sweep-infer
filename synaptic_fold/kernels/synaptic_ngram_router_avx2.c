#include "sweep_isa.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HASH_TABLE_SIZE 16384  /* 16K slots = 256 KB (fits in L2/L3 cache) */
#define HASH_MASK (HASH_TABLE_SIZE - 1)

typedef struct {
    uint64_t key;       /* (token_prev << 32) | token_curr */
    int32_t target_tok; /* high-probability successor token */
    uint32_t count;     /* occurrence count */
} HashEntry;

typedef struct sweep_ngram_table {
    HashEntry entries[HASH_TABLE_SIZE];
} sweep_ngram_table_t;

static sweep_ngram_table_t s_default_table;

static inline uint64_t make_key(int32_t t_prev, int32_t t_curr) {
    return (((uint64_t)(uint32_t)t_prev) << 32) | ((uint64_t)(uint32_t)t_curr);
}

static void table_insert(sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr, int32_t t_target) {
    uint64_t key = make_key(t_prev, t_curr);
    uint32_t idx = sweep_hash_u64(key) & HASH_MASK;

    for (uint32_t step = 0; step < 16; ++step) {
        uint32_t slot = (idx + step) & HASH_MASK;
        HashEntry* e = &tbl->entries[slot];
        if (e->count == 0) {
            e->key = key;
            e->target_tok = t_target;
            e->count = 1;
            return;
        } else if (e->key == key && e->target_tok == t_target) {
            e->count++;
            return;
        } else if (e->key == key) {
            e->count++;
            e->target_tok = t_target;
            return;
        }
    }
}

static int32_t table_query(const sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr) {
    uint64_t key = make_key(t_prev, t_curr);
    uint32_t idx = sweep_hash_u64(key) & HASH_MASK;

    for (uint32_t step = 0; step < 16; ++step) {
        uint32_t slot = (idx + step) & HASH_MASK;
        const HashEntry* e = &tbl->entries[slot];
        if (e->count == 0) {
            return -1;
        }
        if (e->key == key) {
            return e->target_tok;
        }
    }
    return -1;
}

/* Instance-based thread-safe API */
SWEEP_KERNEL_EXPORT sweep_ngram_table_t* sweep_ngram_create(void) {
    return (sweep_ngram_table_t*)calloc(1, sizeof(sweep_ngram_table_t));
}

SWEEP_KERNEL_EXPORT void sweep_ngram_free(sweep_ngram_table_t* tbl) {
    free(tbl);
}

SWEEP_KERNEL_EXPORT void sweep_ngram_reset(sweep_ngram_table_t* tbl) {
    if (tbl) memset(tbl, 0, sizeof(*tbl));
}

SWEEP_KERNEL_EXPORT void sweep_ngram_insert(sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr, int32_t t_target) {
    if (tbl) table_insert(tbl, t_prev, t_curr, t_target);
}

SWEEP_KERNEL_EXPORT int32_t sweep_ngram_query(const sweep_ngram_table_t* tbl, int32_t t_prev, int32_t t_curr) {
    return tbl ? table_query(tbl, t_prev, t_curr) : -1;
}

SWEEP_KERNEL_EXPORT void sweep_ngram_seed(sweep_ngram_table_t* tbl, const int32_t* tokens, int32_t n_tokens) {
    if (!tbl || !tokens || n_tokens < 3) return;
    for (int32_t i = 0; i < n_tokens - 2; ++i) {
        table_insert(tbl, tokens[i], tokens[i + 1], tokens[i + 2]);
    }
}

/* Legacy global API preserved for backward compatibility */
SWEEP_KERNEL_EXPORT void synaptic_ngram_router_init(void) {
    sweep_ngram_reset(&s_default_table);
}

SWEEP_KERNEL_EXPORT void synaptic_ngram_router_insert(int32_t t_prev, int32_t t_curr, int32_t t_target) {
    table_insert(&s_default_table, t_prev, t_curr, t_target);
}

SWEEP_KERNEL_EXPORT int32_t synaptic_ngram_router_query(int32_t t_prev, int32_t t_curr) {
    return table_query(&s_default_table, t_prev, t_curr);
}

SWEEP_KERNEL_EXPORT void synaptic_ngram_router_seed(const int32_t* tokens, int32_t n_tokens) {
    sweep_ngram_seed(&s_default_table, tokens, n_tokens);
}
