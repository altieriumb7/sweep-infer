"""
Reproducible SWEEP v2.2 Benchmark Suite (>=7B/8B models only).

Covers:
1. Code-aware BPE AST-lite & symbol-trie routing (Python coding, K=1 vs K=6)
2. Schema-seeded structured JSON tool calling (K=1 vs K=6)
3. Lossless temperature > 0 speculative sampling (T=0.6, K=1 vs K=6)
4. Multi-turn persistent KV prefix reuse (reuse_kv=False vs reuse_kv=True)
5. Multi-scale coverage on Meta-Llama-3-8B-Instruct and Qwen2.5-14B-Instruct
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from sweep.engine import SweepEngine


OUT_PATH = Path(__file__).resolve().parent / "v2_2_results.json"


def _run_pair(
    eng_k1: SweepEngine,
    eng_k6: SweepEngine,
    name: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    code_context: str = None,
    structured_schema: Any = None,
    reuse_kv: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    txt1 = "".join(
        eng_k1.generate_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            code_context=code_context,
            structured_schema=structured_schema,
            reuse_kv=reuse_kv,
        )
    )
    dt1 = time.perf_counter() - t0
    st1 = eng_k1.get_stats()

    t0 = time.perf_counter()
    txt6 = "".join(
        eng_k6.generate_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            code_context=code_context,
            structured_schema=structured_schema,
            reuse_kv=reuse_kv,
        )
    )
    dt6 = time.perf_counter() - t0
    st6 = eng_k6.get_stats()

    tps1 = float(st1.get("tokens_per_second", 0.0))
    tps6 = float(st6.get("tokens_per_second", 0.0))
    speedup = (tps6 / tps1) if tps1 > 0 else 0.0
    bit_exact = (txt1 == txt6) if temperature <= 0.0 else None

    res = {
        "task": name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "k1_tps": round(tps1, 2),
        "k6_tps": round(tps6, 2),
        "speedup": round(speedup, 2),
        "k1_wall_s": round(dt1, 3),
        "k6_wall_s": round(dt6, 3),
        "k6_tokens": int(st6.get("total_tokens_generated", 0)),
        "k6_sweeps": int(st6.get("total_wavefront_sweeps", 0)),
        "k6_proposed": int(st6.get("speculative_proposed", 0)),
        "k6_accepted": int(st6.get("speculative_accepted", 0)),
        "k6_acceptance_rate": round(float(st6.get("acceptance_rate", 0.0)), 4),
        "k6_final_alpha_ema": st6.get("final_alpha_ema"),
        "bit_exact": bit_exact,
        "k6_preview": txt6[:120],
    }
    print(
        f"  [{name}] K1={res['k1_tps']:.2f} tok/s -> K6={res['k6_tps']:.2f} tok/s "
        f"({res['speedup']:.2f}x) acc={res['k6_accepted']}/{res['k6_proposed']} "
        f"exact={res['bit_exact']}",
        flush=True,
    )
    return res


def _run_multiturn_kv_bench(eng: SweepEngine) -> Dict[str, Any]:
    turns = [
        {
            "role": "system",
            "content": (
                "You are a senior distributed systems engineer. Reply concisely and emit clean "
                "Python code when asked. Existing module context:\n"
                "class RateLimiter:\n"
                "    def __init__(self, rate: float, capacity: int) -> None:\n"
                "        self.rate = rate\n"
                "        self.capacity = capacity\n"
                "        self.tokens = float(capacity)\n"
                "    def allow_request(self, cost: int = 1) -> bool:\n"
                "        return cost <= self.tokens\n"
            ),
        },
        {"role": "user", "content": "Explain allow_request complexity in 2 short sentences."},
    ]
    followup_msgs = [
        ("Now write a clean Python `TokenBucket` subclass implementing `refill(self, now: float)`.", 64),
        ("Now add `try_acquire(self, key: str, cost: int = 1) -> bool` using that same `refill` method.", 64),
    ]

    def measure_sequence(reuse: bool):
        eng._invalidate_kv()
        msgs = list(turns)
        out_turns = []

        # Warm Turn 1
        t0 = time.perf_counter()
        r1 = "".join(eng.generate_chat(msgs, max_tokens=48, temperature=0.0, reuse_kv=reuse))
        dt1 = time.perf_counter() - t0
        st1 = eng.get_stats()
        msgs.append({"role": "assistant", "content": r1})
        out_turns.append({"turn": 1, "wall_s": round(dt1, 3), **st1})

        for idx, (prompt_u, n_tok) in enumerate(followup_msgs, start=2):
            msgs.append({"role": "user", "content": prompt_u})
            t0 = time.perf_counter()
            ans = "".join(eng.generate_chat(msgs, max_tokens=n_tok, temperature=0.0, reuse_kv=reuse))
            dt = time.perf_counter() - t0
            st = eng.get_stats()
            msgs.append({"role": "assistant", "content": ans})
            out_turns.append({"turn": idx, "wall_s": round(dt, 3), **st})
        return out_turns

    cold = measure_sequence(reuse=False)
    warm = measure_sequence(reuse=True)
    cold_t23_wall = cold[1]["wall_s"] + cold[2]["wall_s"]
    warm_t23_wall = warm[1]["wall_s"] + warm[2]["wall_s"]
    res = {
        "cold_turns": cold,
        "warm_turns": warm,
        "followup_wall_cold_s": round(cold_t23_wall, 3),
        "followup_wall_warm_s": round(warm_t23_wall, 3),
        "followup_speedup": round(cold_t23_wall / warm_t23_wall, 2) if warm_t23_wall > 0 else 0.0,
    }
    print(
        f"  [multi_turn_kv] Turn2+3 wall cold={res['followup_wall_cold_s']:.2f}s -> "
        f"warm={res['followup_wall_warm_s']:.2f}s ({res['followup_speedup']:.2f}x), "
        f"reused_t2={warm[1]['kv_prefix_reused_tokens']}/{warm[1]['prompt_tokens']} toks, "
        f"reused_t3={warm[2]['kv_prefix_reused_tokens']}/{warm[2]['prompt_tokens']} toks",
        flush=True,
    )
    return res


def main():
    tool_schema = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "create_deployment_manifest",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_name": {"type": "string"},
                            "replicas": {"type": "integer"},
                            "region": {"type": "string", "enum": ["eu-central-1", "us-east-1"]},
                            "autoscaling": {"type": "boolean"},
                        },
                        "required": ["service_name", "replicas", "region"],
                    },
                },
            }
        ],
        "response_format": {"type": "json_object"},
    }

    lru_msgs = [
        {
            "role": "user",
            "content": (
                "Write a clean Python class `LRUCache(capacity: int)` with `get(self, key: int) -> int` "
                "and `put(self, key: int, value: int) -> None` using `OrderedDict`. Output Python code only."
            ),
        }
    ]
    trie_msgs = [
        {
            "role": "user",
            "content": (
                "Write a clean Python `PrefixTrie` class with `insert(self, word: str) -> None` "
                "and `starts_with(self, prefix: str) -> bool`. Output Python code only."
            ),
        }
    ]
    json_msgs = [
        {
            "role": "user",
            "content": (
                "Emit a single JSON list of 3 deployment tool calls matching the schema for services "
                "`auth-gateway`, `billing-worker`, and `search-index` in `eu-central-1` with replicas 3 and autoscaling true."
            ),
        }
    ]

    all_results: Dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "models": {},
    }

    # --- 1. Meta-Llama-3-8B-Instruct (CPU) ---
    print("[SWEEP v2.2] Loading Meta-Llama-3-8B-Instruct (CPU, 8 threads)...", flush=True)
    l8_k1 = SweepEngine("llama3:latest", n_gpu_layers=0, n_threads=8, n_ctx=2048, wavefront_k=1, backend="cpu")
    l8_k6 = SweepEngine("llama3:latest", n_gpu_layers=0, n_threads=8, n_ctx=2048, wavefront_k=6, backend="cpu")
    try:
        l8_runs = [
            _run_pair(l8_k1, l8_k6, "code_lru_cache", lru_msgs, max_tokens=96, temperature=0.0),
            _run_pair(l8_k1, l8_k6, "code_prefix_trie", trie_msgs, max_tokens=96, temperature=0.0),
            _run_pair(l8_k1, l8_k6, "json_tool_schema", json_msgs, max_tokens=96, temperature=0.0, structured_schema=tool_schema),
            _run_pair(l8_k1, l8_k6, "code_lru_cache_temp0.6", lru_msgs, max_tokens=96, temperature=0.6, seed=42),
            _run_pair(l8_k1, l8_k6, "json_tool_schema_temp0.6", json_msgs, max_tokens=96, temperature=0.6, seed=42, structured_schema=tool_schema),
        ]
        l8_kv = _run_multiturn_kv_bench(l8_k6)
        all_results["models"]["Meta-Llama-3-8B-Instruct (Q4_0, CPU 8T)"] = {
            "runs": l8_runs,
            "multiturn_kv": l8_kv,
        }
    finally:
        l8_k1.close()
        l8_k6.close()

    # --- 2. Qwen2.5-14B-Instruct (CPU) ---
    print("\n[SWEEP v2.2] Loading Qwen2.5-14B-Instruct (CPU, 8 threads)...", flush=True)
    q14_k1 = SweepEngine("qwen2.5:14b", n_gpu_layers=0, n_threads=8, n_ctx=1536, wavefront_k=1, backend="cpu")
    q14_k6 = SweepEngine("qwen2.5:14b", n_gpu_layers=0, n_threads=8, n_ctx=1536, wavefront_k=6, backend="cpu")
    try:
        q14_runs = [
            _run_pair(q14_k1, q14_k6, "code_lru_cache", lru_msgs, max_tokens=64, temperature=0.0),
            _run_pair(q14_k1, q14_k6, "json_tool_schema", json_msgs, max_tokens=64, temperature=0.0, structured_schema=tool_schema),
        ]
        all_results["models"]["Qwen2.5-14B-Instruct (CPU 8T)"] = {
            "runs": q14_runs,
        }
    finally:
        q14_k1.close()
        q14_k6.close()

    OUT_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved SWEEP v2.2 benchmark results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
