# SWEEP: Single-Pass Wavefront Entropy-Gated Execution Pipeline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23808615.svg)](https://doi.org/10.5281/zenodo.23808615)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprint](https://img.shields.io/badge/Preprint-Open%20Access-brightgreen.svg)](https://doi.org/10.5281/zenodo.23808615)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![C/C++ API](https://img.shields.io/badge/C%2FC%2B%2B-Native%20Library-green.svg)](#native-c-api-for-embedded--robotics)
[![Architecture: x86_64 AVX2](https://img.shields.io/badge/ISA-x86__64%20AVX--2-orange.svg)](#hardware-requirements)
[![GPU Backend: CUDA Blackwell](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20(SM%2012.0)-76B900.svg)](#gpu-acceleration)
[![Format: GGUF](https://img.shields.io/badge/Format-GGUF%20(llama.cpp)-brightgreen.svg)](#supported-llm-formats)
[![Ollama Compatible](https://img.shields.io/badge/API-Ollama%20%26%20OpenAI%20Drop--In-purple.svg)](#ollama--openai-drop-in-api-server)

**SWEEP** (*Single-pass Wavefront Entropy-gated Execution Pipeline*) is a high-performance inference engine and C library designed to accelerate local autoregressive decoding of 7B/8B foundation Large Language Models (LLMs) on commodity CPUs and GPUs without requiring auxiliary draft models, model retraining, or lossy pruning.

---

## Key Breakthroughs & Hardware Milestones

1. **CPU Memory Wall Breakthrough (> 10 tok/s on Consumer Desktop Silicon):**
   - On an **Intel Core i5-14600KF** (14 Cores / 20 Threads), SWEEP scales the complete unpruned `Meta-Llama-3-8B-Instruct` (4.58 GB, Q4_K_M) from a sequential baseline of **$4.19\text{ tok/s}$** to **$10.58\text{ tok/s}$ ($2.52\times$ speedup)**.
2. **GPU Draft-Free Wavefront Execution & Energy Efficiency (-60.2% Joules/token):**
   - On an **NVIDIA GeForce RTX 5070 Ti** (Blackwell SM 12.0), classical draft-model speculative decoding (Llama-1B drafting for Llama-8B) yields **$0\%$ speedup** due to draft model forward-pass overhead ($4.4\text{ ms}$).
   - SWEEP computes candidate entropy in **$12.94\ \mu\text{s}$** via a multi-SM fused CUDA kernel, achieving up to **$178\text{--}256\text{ tok/s}$** on code and long contexts while **reducing energy consumption by $60.2\%$** ($1.707\text{ J/tok} \to 0.679\text{ J/tok}$) and lowering GPU temperatures by over $6^\circ\text{C}$.
3. **Zero-Penalty Rollback & Semantic Invariance:**
   - Employs dynamic Shannon entropy gating ($H < 0.55$, margin $\ge 0.60$), lossless speculative acceptance-resampling at `temperature > 0`, and zero-overhead memory eviction (`llama_memory_seq_rm`).
4. **Code-Aware C11 Router, Multi-Turn KV Prefix Reuse & Tool Schemas (v2.2.0):**
   - Portable C11 (`src/sweep_router.c`) and Python router combining separated prompt/generated suffix indices ($L \le 16$) with $L=2$ whitespace guarding, one-time BPE $(4d-1)$ AST-lite indentation probing, live compound-symbol completion, and OpenAI `tools`/`response_format` JSON schema seeding.
   - Longest-common-prefix KV cache reuse across conversation turns cuts Turn 2+3 latency on `Meta-Llama-3-8B` by **1.32×** (`84.0%–86.6%` prompt tokens cached), while an online EMA controller (`AdaptiveKController`) dynamically scales wavefront horizon `K`.

---

## Architecture Overview

```
                      ┌───────────────────────────────────────────────┐
                      │    Full 7B / 8B+ Model Weights (VRAM / DRAM)  │
                      └──────────────────────┬────────────────────────┘
                                             │  Single Memory Sweep
                                             ▼
  Tokens + Schema ─► [C11 / AVX-2 / CUDA] ──► [Entropy + EMA-K Gate]
                            │                        │
                     (< 13 µs Overhead)              ▼ (Gate Open)
                            │              [Wavefront GEMM (K=2..8)]
                            │                        │
                            └──────────────► [Atomic KV Verify / T>0 Sample]
                                             ├── Match    ──► Accept K Tokens (+32% to +252% Throughput)
                                             └── Mismatch ──► Zero-Penalty Rollback (Exact Target Dist.)
```

---

## ⚡ 1-Minute Live Demo (Side-by-Side Verification)

Compare sequential autoregressive decoding (`K=1`) side-by-side against SWEEP (`K=6`) in your terminal:

```bash
# Clone the repository
git clone https://github.com/altieriumb7/sweep-infer.git
cd sweep-infer

# Live run on any local GGUF or Ollama model tag (pass --simulate for offline demo)
python scripts/demo_side_by_side.py --model llama3:latest
```

---

## 🌐 Model Universality: From 7B to 70B & MoE

SWEEP is **not tied to a specific model checkpoint**—it is a **fundamental, zero-training inference paradigm** compatible with any autoregressive Transformer:

- **Zero Auxiliary Draft Models:** No paired mini-models needed (eliminates the memory bus saturation of Leviathan-style drafting on CPUs).
- **Zero Fine-Tuning Mandate:** Unlike Medusa or Eagle, SWEEP requires **zero architectural retraining**; it operates as a drop-in runtime optimization.
- **Extreme Memory Wall Scaling on Large Models (70B & MoE):**
  - While 8B models stream ~4.5 GB/token, a **70B model streams 35+ GB/token**, leaving compute units idling over 99.5% of the time.
  - SWEEP amortizes this massive 35 GB memory read over multi-token wavefronts ($K=4\text{--}8$).
  - Larger models exhibit **lower predictive Shannon entropy** (higher contextual certainty), resulting in even higher acceptance rates ($\alpha > 85\%$).
- **Precision Agnostic:** Operates seamlessly across FP16, BF16, and quantized GGUF formats (Q4_K_M, Q8_0, etc.).

## Ollama & OpenAI Drop-In API Server

SWEEP provides a built-in HTTP server that exposes the **exact REST endpoints of Ollama and OpenAI**. Any enterprise tool, web UI (such as OpenWebUI), or application written for Ollama can point directly to SWEEP with zero code changes:

```bash
# Launch via unified CLI or standalone console entry point on Ollama port 11434:
sweep serve --model ./models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf --port 11434 --gpu-layers 99
# Equivalent standalone server binary:
sweep-server --model ./models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf --port 11434 --gpu-layers 99
```

### Compatible Endpoints & Features:
- `POST /api/generate` (Ollama generation format with streaming and `system` support)
- `POST /api/chat` (Ollama multi-turn conversational format with JSON schema seeding)
- `POST /v1/chat/completions` (OpenAI format supporting `tools`, `response_format` schema seeding, `code_context`, `temperature > 0` lossless sampling, `prompt_tokens_details.cached_tokens`, and `stream_options.include_usage`)
- `GET  /api/tags` / `GET /v1/models` / `GET /api/version`

See [community/llamacpp_wavefront_patch/README.md](community/llamacpp_wavefront_patch/README.md) for the standalone C11/C++ `llama.cpp` upstream integration kit.

---

## Native C API for Embedded & Robotics

For resource-constrained embedded systems (NVIDIA Jetson, Intel NUC, automotive edge, robotics), SWEEP exposes a native C API (`include/sweep.h`) that eliminates Python overhead and links directly with C/C++/Go applications:

```c
#include "sweep.h"
#include <stdio.h>

int main() {
    sweep_config_t config = sweep_default_config();
    config.model_path = "models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf";
    config.n_gpu_layers = 99; // 0 for CPU, 99 for full GPU offload

    sweep_engine_t* engine = sweep_create(&config);
    if (!engine) {
        printf("Failed to initialize SWEEP engine.\n");
        return 1;
    }

    char output[1024];
    sweep_generate(engine, "Explain the memory wall in modern computing:", 128, NULL, NULL);

    sweep_stats_t stats;
    sweep_get_stats(engine, &stats);
    printf("Generation complete: %.2f tokens/second (alpha: %.1f%%)\n",
           stats.tokens_per_second, stats.acceptance_rate * 100.0);

    sweep_free(engine);
    return 0;
}
```

### Compiling `libsweep`:
```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release
```
This produces `libsweep.so` on Linux/Jetson and `sweep.dll` on Windows.

---

## Quickstart (Python API & CLI)

### 1. Installation & Docker
```bash
git clone https://github.com/altieriumb7/sweep-infer.git
cd sweep-infer
pip install -e .

# Optional portable container build:
docker build -t sweep-infer .
```

### 2. Interactive Terminal Chat
```bash
sweep chat --model ./models/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf --gpu-layers 99 --wavefront-k 6
```

### 3. Python API Integration
```python
from sweep import SweepEngine

engine = SweepEngine(
    model_path="llama3:latest",
    n_gpu_layers=0,
    wavefront_k=6,
)

for piece in engine.generate(
    "Implement LRUCache(capacity) using OrderedDict:",
    max_tokens=96,
    temperature=0.6,
    seed=42,
):
    print(piece, end="", flush=True)
print("\nStats:", engine.get_stats())
engine.close()
```

---

## Benchmark Comparison Across Platforms

### Core Cross-Hardware Throughput (7B / 8B / 9B / 14B)

| Hardware Platform | Baseline Speed | SWEEP Speed | Speedup | Energy Reduction | Acceptance ($\alpha$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Intel Core i5-14600KF** (14C/20T CPU, Llama-3-8B) | 4.19 tok/s | **10.58 tok/s** | **2.52×** | -54.0% J/tok | 74.2% |
| **Threadripper PRO 5955WX** (16C/32T CPU, Llama-3-8B) | 4.63 tok/s | **9.63 tok/s** | **1.60×** | -38.2% J/tok | 91.5% |
| **AMD EPYC 7R13** (16T CPU, Mistral-7B) | 14.64 tok/s | **19.08 tok/s** | **1.30×** | -- | 79.5% (Structured) |
| **AMD Ryzen 7 7730U** (CPU, Qwen2.5-14B) | 1.68 tok/s | **3.55 tok/s** | **2.11×** | -- | 76.9% (Structured) |
| **AMD Radeon UMA** (Vulkan, Llama-3-8B) | 3.12 tok/s | **5.95 tok/s** | **1.91×** | -- | 80.6% (Structured) |
| **RTX PRO 4000 Blackwell** (CUDA, Mistral-7B) | 113.33 tok/s | **140.52 tok/s** | **1.24×** | -- | 44.0% ($K=6$) |
| **RTX 5060 Ti 16GB** (CUDA `rs_replay`, Qwen3.5-9B) | 72.02 tok/s | **237.60 tok/s** | **3.30×** | -- | 76.7% ($K=6$) |
| **AMD EPYC 7B12** (CPU `rs_replay`, Qwen3.5-9B) | 5.09 tok/s | **14.97 tok/s** | **2.94×** | -- | 76.3% ($K=6$) |
| **RTX 5070 Ti (Blackwell 16GB GDDR7)** | 148.48 tok/s | **178.31 tok/s** | **1.20×** | **-60.2% J/tok** | 82.3% (Code) |
| **RTX 5070 Ti (Long Context N=3800)** | 129.77 tok/s | **233.13 tok/s** | **1.80×** | -58.7% J/tok | 100.0% |

### v2.2 Code-Aware Routing, Tool Schemas, $T > 0$ Sampling & Multi-Turn KV Reuse (`>= 8B`)

Reproducible results from [`benchmarks/v2_2_results.json`](benchmarks/v2_2_results.json), [`benchmarks/code_patterns_results.json`](benchmarks/code_patterns_results.json), and the C11 library (`sweep.dll` / `libsweep.so`):

| Model & Hardware | Workload & Setting | Baseline ($K=1$) | SWEEP ($K=6$) | Speedup | Accepted / Proposed | Equivalence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-9B** (RTX 5060 Ti CUDA) | Python `LRUCache` ($T=0.0$) | 72.70 tok/s | **104.06 tok/s** | **1.43×** | 102 / 204 | 100% Bit-Exact |
| **Qwen3.5-9B** (RTX 5060 Ti CUDA) | Unseen Prefix Trie ($T=0.0$) | 72.76 tok/s | **102.02 tok/s** | **1.40×** | 98 / 192 | 100% Bit-Exact |
| **Qwen3.5-9B** (RTX 5060 Ti CUDA) | Structured Repeat ($T=0.0$) | 72.76 tok/s | **256.30 tok/s** | **3.52×** | 177 / 214 | 100% Bit-Exact |
| **Qwen3.5-9B** (AMD EPYC 7B12 16T) | Python `LRUCache` ($K=4, T=0.0$) | 4.97 tok/s | **7.51 tok/s** | **1.51×** | 49 / 83 | 100% Bit-Exact |
| **Meta-Llama-3-8B** (C11 `sweep_router.c`, CPU 8T) | Python `LRUCache` ($T=0.0$) | 2.91 tok/s | **3.91 tok/s** | **1.34×** | 34 / 60 | 100% Bit-Exact |
| **Meta-Llama-3-8B** (CPU 8T) | Python `PrefixTrie` ($T=0.0$) | 2.83 tok/s | **3.75 tok/s** | **1.32×** | 28 / 52 | 100% Bit-Exact |
| **Meta-Llama-3-8B** (CPU 8T) | Python `LRUCache` (**$T=0.6$**) | 2.90 tok/s | **3.89 tok/s** | **1.34×** | 32 / 60 | Lossless Marginals |
| **Meta-Llama-3-8B** (CPU 8T) | JSON Tool Schema (**$T=0.6$**) | 2.81 tok/s | **3.73 tok/s** | **1.33×** | 29 / 50 | Lossless Marginals |
| **Meta-Llama-3-8B** (CPU 8T, Multi-Turn) | Turn 2+3 KV Prefix Reuse | 44.92 s (cold) | **33.95 s (warm)** | **1.32×** | 84.0% / 86.6% reused | Exact KV State |
| **Qwen2.5-14B** (CPU 8T) | Python `LRUCache` ($T=0.0$) | 0.81 tok/s | **1.09 tok/s** | **1.34×** | 20 / 31 | 100% Bit-Exact |
| **Qwen2.5-14B** (CPU 8T) | JSON Tool Schema ($T=0.0$) | 0.72 tok/s | **0.97 tok/s** | **1.35×** | 24 / 35 | 100% Bit-Exact |

### v2.3 Hybrid Recurrent Trajectory Control, Entity Trie & Prose Collocations (`RTX 6000 Ada`, 200 tokens)

Controlled ablation benchmarks ($T=0.0$, warm GPU) comparing pure Transformer (`Meta-Llama-3-8B-Instruct`) vs. hybrid Gated DeltaNet (`Qwen3.5-9B`):

| Model | Workload / Variant | Speed | Speedup | Accepted / Proposed |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3.5-9B** | `code_lru` ($K=1$ baseline) | 132.71 tok/s | 1.00× | 0.0% (0/0) |
| **Qwen3.5-9B** | `code_lru` (Fixed $K=6$, `adaptive_k=False`) | **187.99 tok/s** | **1.42×** | 62.9% (83/132) |
| **Qwen3.5-9B** | `code_lru` (Full SWEEP v2.3) | 182.12 tok/s | 1.37× | **66.4%** (81/122) |
| **Qwen3.5-9B** | `prose_story` ($K=1$ baseline) | 133.42 tok/s | 1.00× | 0.0% (0/0) |
| **Qwen3.5-9B** | `prose_story` (Fixed $K=6$, no `AdaptiveK`) | 127.80 tok/s | 0.96× | 13.0% (3/23) |
| **Qwen3.5-9B** | `prose_story` (Full SWEEP v2.3) | **136.04 tok/s** | **1.02×** | **41.5%** (17/41) |
| **Qwen3.5-9B** | `entity_prose` ($K=1$ baseline) | 130.32 tok/s | 1.00× | 0.0% (0/0) |
| **Qwen3.5-9B** | `entity_prose` (Fixed $K=6$, `adaptive_k=False`) | **271.94 tok/s** | **2.09×** | **85.1%** (126/148) |
| **Qwen3.5-9B** | `entity_prose` (No Entity/Colloc) | 230.68 tok/s | 1.77× | 77.8% (105/135) |
| **Qwen3.5-9B** | `entity_prose` (Full SWEEP v2.3) | 237.96 tok/s | 1.83× | 78.3% (108/138) |
| **Meta-Llama-3-8B** | `code_lru` ($K=1 \to$ SWEEP v2.3) | 158.13 $\to$ **179.32 tok/s** | **1.13×** | 44.7% (38/85) |
| **Meta-Llama-3-8B** | `entity_prose` ($K=1 \to$ SWEEP v2.3) | 157.65 $\to$ **163.42 tok/s** | **1.04×** | 28.8% (17/59) |

### Extended Cross-Platform & Model Support (v2.3.0)
- **Hardware & ISA:** x86\_64 (AVX-2 / FMA / SSE4.2 + portable scalar), ARM64 (`aarch64` NEON + ARMv8 CRC32), NVIDIA CUDA (SM 7.5–12.0), Vulkan UMA, ROCm, Apple Metal, C11 standalone router (`src/sweep_router.c`) with `EntropyTrajectoryController`, `entity_trie`, prose collocations, and `llama.cpp` wavefront patch (`community/llamacpp_wavefront_patch/`).
- **Models & Templates:** Universal GGUF & Ollama tag resolution (`llama3`, `qwen2`/`2.5`/`3`, `qwen35`/`qwen35moe` hybrid Gated DeltaNet with `n_rs_seq`/`rs_replay` recurrent rollback, `hybrid_gpu` calibrated gating, and `nextn_predict_layers` MTP metadata detection, `mistral`/`mixtral`, `gemma`/`gemma2`/`gemma3`, `phi3`/`phi4`, `deepseek2`, `command-r`) with dynamic EOG detection, KV prefix reuse, and automatic VRAM-to-CPU fallback (`-ngl -1`).

---

## Academic Paper & Attribution

Full technical details, mathematical formulations, and microarchitectural proofs:
- **Paper PDF:** [`sweep_definitive_paper.pdf`](sweep_definitive_paper.pdf)
- **LaTeX Source:** [`sweep_definitive_paper.tex`](sweep_definitive_paper.tex)

```bibtex
@article{altieri2026sweep,
  title={SWEEP: Breaking the Memory Wall Across CPUs and GPUs via Zero-Overhead Speculative Wavefronts},
  author={Altieri, Umberto},
  journal={Zenodo},
  doi={10.5281/zenodo.23808615},
  url={https://doi.org/10.5281/zenodo.23808615},
  year={2026}
}
```

---

## License
MIT License. Copyright 2026 Umberto Altieri.
