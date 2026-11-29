"""
Cross-Hardware & Cross-Model Performance Benchmark for SWEEP v2.1.0.
Evaluates full >=7B foundation models across CUDA (Blackwell), EPYC CPU,
mobile APU CPU (Ryzen 7 7730U), and Vulkan iGPU with bit-exact verification.
"""

import argparse
import ctypes
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from sweep import SweepEngine


TASKS = [
    (
        "code_python",
        "Write a clean Python function named fibonacci_list(n) that computes the first n Fibonacci numbers iteratively and returns them in a list, followed by two unit tests.",
    ),
    (
        "structured_repeat",
        "Repeat the exact sequence four times without commentary: alpha beta gamma delta epsilon zeta. 1: alpha beta gamma delta epsilon zeta. 2: alpha beta gamma delta epsilon zeta. 3:",
    ),
    (
        "reasoning_arch",
        "Explain in three concise paragraphs why autoregressive LLM decoding is memory-bandwidth bound on both multi-core CPUs and discrete GPUs.",
    ),
]


def bench_python_engine(model_spec: str, backend: str, ngl: int, threads: int, k_values, max_tokens: int):
    eng = SweepEngine(
        model_spec,
        n_gpu_layers=ngl,
        n_threads=threads,
        n_ctx=1024,
        wavefront_k=max(k_values),
        backend=backend,
    )
    info = eng.get_info()
    # Warmup context & kernels
    eng.wavefront_k = 1
    list(eng.generate("Warmup:", max_tokens=8, temperature=0.0))

    records = []
    try:
        for task_name, prompt_body in TASKS:
            prompt = eng.format_chat([{"role": "user", "content": prompt_body}]) if task_name != "structured_repeat" else prompt_body
            baseline_text = None
            for k in k_values:
                if info["model"].get("is_hybrid_recurrent") and k > 1:
                    continue
                eng.wavefront_k = k
                t0 = time.perf_counter()
                out = "".join(eng.generate(prompt, max_tokens=max_tokens, temperature=0.0))
                wall_s = time.perf_counter() - t0
                st = eng.get_stats()
                if k == 1:
                    baseline_text = out
                    bit_exact = True
                else:
                    bit_exact = (out == baseline_text)
                records.append({
                    "task": task_name,
                    "k": k,
                    "tokens": st.get("total_tokens_generated", 0),
                    "sweeps": st.get("total_wavefront_sweeps", 0),
                    "accepted": st.get("speculative_accepted", 0),
                    "proposed": st.get("speculative_proposed", 0),
                    "acceptance_rate": round(float(st.get("acceptance_rate", 0.0)), 4),
                    "tps": round(float(st.get("tokens_per_second", 0.0)), 2),
                    "wall_tps": round(st.get("total_tokens_generated", 0) / wall_s, 2) if wall_s > 0 else 0.0,
                    "elapsed_s": round(float(st.get("elapsed_seconds", wall_s)), 4),
                    "bit_exact": bit_exact,
                })
    finally:
        eng.close()

    return {"model": info["model"], "backend": backend, "n_gpu_layers": ngl, "n_threads": threads, "runs": records}


def bench_c_api(lib_path: str, model_path: str, ngl: int, threads: int, k_values, max_tokens: int):
    lib = ctypes.CDLL(lib_path)

    class Cfg(ctypes.Structure):
        _fields_ = [
            ("model_path", ctypes.c_char_p),
            ("n_gpu_layers", ctypes.c_int32),
            ("n_threads", ctypes.c_int32),
            ("n_ctx", ctypes.c_int32),
            ("wavefront_k", ctypes.c_int32),
            ("entropy_threshold", ctypes.c_float),
            ("margin_threshold", ctypes.c_float),
            ("verbose", ctypes.c_bool),
        ]

    class Stats(ctypes.Structure):
        _fields_ = [
            ("tokens_per_second", ctypes.c_double),
            ("acceptance_rate", ctypes.c_double),
            ("total_tokens_generated", ctypes.c_int32),
            ("total_wavefront_sweeps", ctypes.c_int32),
            ("speculative_accepted", ctypes.c_int32),
            ("speculative_proposed", ctypes.c_int32),
            ("elapsed_seconds", ctypes.c_double),
        ]

    lib.sweep_default_config.restype = Cfg
    lib.sweep_create.argtypes = [ctypes.POINTER(Cfg)]
    lib.sweep_create.restype = ctypes.c_void_p
    lib.sweep_generate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    lib.sweep_generate.restype = ctypes.c_int32
    lib.sweep_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Stats)]
    lib.sweep_free.argtypes = [ctypes.c_void_p]

    results = []
    for k in k_values:
        cfg = lib.sweep_default_config()
        cfg.model_path = model_path.encode("utf-8")
        cfg.n_gpu_layers = ngl
        cfg.n_threads = threads
        cfg.n_ctx = 1024
        cfg.wavefront_k = k
        eng = lib.sweep_create(ctypes.byref(cfg))
        if not eng:
            continue
        try:
            lib.sweep_generate(eng, b"Warmup:", 8, None, None)
            for task_name, prompt_body in TASKS[:2]:
                p_bytes = f"[INST] {prompt_body} [/INST]".encode("utf-8") if task_name != "structured_repeat" else prompt_body.encode("utf-8")
                n = lib.sweep_generate(eng, p_bytes, max_tokens, None, None)
                st = Stats()
                lib.sweep_get_stats(eng, ctypes.byref(st))
                results.append({
                    "task": task_name,
                    "k": k,
                    "tokens": int(n),
                    "sweeps": int(st.total_wavefront_sweeps),
                    "accepted": int(st.speculative_accepted),
                    "proposed": int(st.speculative_proposed),
                    "acceptance_rate": round(float(st.acceptance_rate), 4),
                    "tps": round(float(st.tokens_per_second), 2),
                    "elapsed_s": round(float(st.elapsed_seconds), 4),
                })
        finally:
            lib.sweep_free(eng)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vm", "local"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payload = {"mode": args.mode, "suites": []}
    if args.mode == "vm":
        os.environ["SWEEP_LLAMA_LIB"] = "/root/llama.cpp/build/bin/libllama.so"
        payload["suites"].append(bench_python_engine("/root/models/mistral-7b-v0.3.gguf", "cuda", 99, 16, [1, 2, 4, 6], 160))
        payload["suites"].append(bench_python_engine("/root/models/mistral-7b-v0.3.gguf", "cpu", 0, 16, [1, 4, 6], 96))
        payload["suites"].append(bench_python_engine("/root/models/qwen3.5-9b.gguf", "cuda", 99, 16, [1], 128))
        payload["suites"].append(bench_python_engine("/root/models/qwen3.5-9b.gguf", "cpu", 0, 16, [1], 64))
        payload["c_api_cuda_mistral7b"] = bench_c_api("/root/sweep-infer/build/libsweep.so", "/root/models/mistral-7b-v0.3.gguf", 99, 16, [1, 4, 6], 160)
    else:
        payload["suites"].append(bench_python_engine("llama3:latest", "cpu", 0, 8, [1, 4], 64))
        payload["suites"].append(bench_python_engine("llama3:latest", "vulkan", 99, 8, [1, 4], 48))
        payload["suites"].append(bench_python_engine("qwen2.5:14b", "cpu", 0, 8, [1, 4], 32))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
