# SWEEP Wavefront Speculative Router — `llama.cpp` Integration Kit

Zero-VRAM entropy-gated wavefront speculation with a pure C11 code-aware suffix,
BPE indentation, live compound-symbol, and skip-1 router (`sweep_router.h` / `sweep_router.c`).

Aligned with [llamacpp_rfc.md](../llamacpp_rfc.md).

## Contents

- `wavefront_draft.hpp` / `wavefront_draft.cpp`: C++17 drop-in wrapper for
  `llama.cpp` (`common/speculative` or `examples/speculative`) binding `llama_vocab`,
  entropy-margin gating (`compute_entropy_margin`), speculative rollback via
  `llama_memory_seq_rm` (including hybrid recurrent `llama_n_rs_seq` gating),
  and standalone `sweep_router_*` calls.
- Upstream C11 router source in this repository:
  - [`../../src/sweep_router.h`](../../src/sweep_router.h)
  - [`../../src/sweep_router.c`](../../src/sweep_router.c)

## Drop-In Integration into `llama.cpp`

1. Copy `src/sweep_router.h`, `src/sweep_router.c`, and these two wrapper files into
   `common/` (or `tools/speculative/`):

   ```cmake
   # In common/CMakeLists.txt
   target_sources(common PRIVATE
       sweep_router.h
       sweep_router.c
       wavefront_draft.hpp
       wavefront_draft.cpp
   )
   ```

2. Wire into a decode loop alongside `--wavefront-k N`:

   ```cpp
   sweep_wavefront_adapter wf(model, /*entropy_thr=*/0.55f, /*margin_thr=*/0.60f, /*max_k=*/6);
   const bool can_speculate = (llama_n_rs_seq(ctx) > 0) || !is_recurrent_hybrid;
   wf.begin_sequence(prompt_tokens, prompt_text);

   // Inside generation step after sampling next_tok with local uncertainty:
   std::vector<llama_token> draft;
   if (can_speculate && wf.gate_open(H_local, margin)) {
       wf.project(next_tok, draft, max_draft);
   }
   // Batch verify [next_tok, draft[0..d-1]] in one llama_decode(...) call
   // Verify logits[0..d], call wf.observe(confirmed_tok), and on first mismatch call
   // wf.rollback_kv(ctx, /*seq_id=*/0, /*keep_pos=*/curr_pos + 1 + matched);
   ```

3. Why zero-VRAM single-pass wavefront routing complements `--draft` model speculation:
   - Requires **0 B additional VRAM / DRAM** (no draft GGUF loaded).
   - Works identically across dense transformers and hybrid SSM/Attention models
     (using multi-sequence recurrent state checkpoints when `llama_n_rs_seq(ctx) > 0`).
   - Preserves bit-exact greedy output at `temperature == 0.0` (`K=1` == `K>1`).
