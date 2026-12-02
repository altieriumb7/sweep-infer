#!/usr/bin/env python3
"""
SWEEP Side-by-Side Live Generation Showcase
Author: Umberto Altieri
Project: SWEEP (Single-pass Wavefront Entropy-gated Execution Pipeline)

Supports:
- Live side-by-side comparison on any local GGUF or Ollama >=7B model tag (--model llama3:latest)
- Fast offline simulated preview when no local GGUF model is targeted (--simulate)
"""

import argparse
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if os.name == "nt":
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        hOut = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        kernel32.GetConsoleMode(hOut, ctypes.byref(mode))
        mode.value |= 0x0004
        kernel32.SetConsoleMode(hOut, mode)
    except Exception:
        pass


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    BG_GREEN = "\033[42m"


DEFAULT_PROMPT = (
    "Write a clean Python class `LRUCache(capacity: int)` with `get(self, key: int) -> int` "
    "and `put(self, key: int, value: int) -> None` using `OrderedDict`. Output Python code only."
)

SAMPLE_TOKENS = [
    "```python", "\n",
    "from", " collections", " import", " OrderedDict", "\n\n",
    "class", " LRUCache", ":", "\n",
    "    def", " __init__", "(self", ",", " capacity", ": int", "):", "\n",
    "        self", ".capacity", " = capacity", "\n",
    "        self", ".cache", " = OrderedDict", "()", "\n\n",
    "    def", " get", "(self", ",", " key", ": int", ") -> int:", "\n",
    "        if", " key", " not in", " self.cache", ":", "\n",
    "            return", " -1", "\n",
    "        self.cache.move_to_end", "(key", ")", "\n",
    "        return", " self.cache[key]", "\n",
    "```",
]


def make_speedometer(tps: float, max_tps: float = 12.0, width: int = 10) -> str:
    filled = int((tps / max(max_tps, 0.1)) * width)
    filled = min(max(filled, 0), width)
    empty = width - filled
    bar_color = Colors.YELLOW if tps < 4.5 else (Colors.GREEN + Colors.BOLD)
    return f"{bar_color}[{'#' * filled}{'.' * empty}]{Colors.RESET}"


def run_live_benchmark(args):
    from sweep.engine import SweepEngine

    print("\n" + "=" * 86)
    print(f" {Colors.BOLD}{Colors.CYAN}SWEEP LIVE SIDE-BY-SIDE: Autoregressive K=1 vs Wavefront K={args.wavefront_k}{Colors.RESET}")
    print(f" {Colors.DIM}Model: {args.model} | Max Tokens: {args.max_tokens} | Temp: {args.temperature} | GPU Layers: {args.gpu_layers}{Colors.RESET}")
    print("=" * 86)
    print(f"{Colors.BOLD}Prompt:{Colors.RESET} {Colors.WHITE}{args.prompt}{Colors.RESET}\n")

    msgs = [{"role": "user", "content": args.prompt}]

    print(f"{Colors.YELLOW}>>> [1/2] Running Baseline (K=1, sequential autoregression)...{Colors.RESET}", flush=True)
    eng_base = SweepEngine(
        args.model,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
        n_ctx=1536,
        wavefront_k=1,
        backend=args.backend,
    )
    try:
        out_base = []
        for piece in eng_base.generate_chat(msgs, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed):
            out_base.append(piece)
            print(piece, end="", flush=True)
        print()
        st_base = eng_base.get_stats()
    finally:
        eng_base.close()

    print(f"\n{Colors.GREEN}{Colors.BOLD}>>> [2/2] Running SWEEP Wavefront (K={args.wavefront_k}, zero-VRAM router)...{Colors.RESET}", flush=True)
    eng_swp = SweepEngine(
        args.model,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
        n_ctx=1536,
        wavefront_k=args.wavefront_k,
        backend=args.backend,
    )
    try:
        out_swp = []
        for piece in eng_swp.generate_chat(msgs, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed):
            out_swp.append(piece)
            print(piece, end="", flush=True)
        print()
        st_swp = eng_swp.get_stats()
    finally:
        eng_swp.close()

    txt_base = "".join(out_base)
    txt_swp = "".join(out_swp)
    tps1 = float(st_base.get("tokens_per_second", 0.0))
    tps_k = float(st_swp.get("tokens_per_second", 0.0))
    speedup = (tps_k / tps1) if tps1 > 0 else 0.0
    acc = int(st_swp.get("speculative_accepted", 0))
    prop = int(st_swp.get("speculative_proposed", 0))
    alpha = (acc / prop * 100.0) if prop > 0 else 0.0
    parity = (
        f"{Colors.GREEN}{Colors.BOLD}100.0% BIT-EXACT (K=1 == K={args.wavefront_k}){Colors.RESET}"
        if (args.temperature <= 0.0 and txt_base == txt_swp)
        else (f"{Colors.RED}DIVERGED{Colors.RESET}" if args.temperature <= 0.0 else f"{Colors.CYAN}Lossless T={args.temperature} Marginal Sampling{Colors.RESET}")
    )

    print("\n" + "=" * 86)
    print(f" {Colors.BOLD}{Colors.CYAN}LIVE BENCHMARK TELEMETRY{Colors.RESET}")
    print("=" * 86)
    print(f" |-- Baseline (K=1):       {Colors.YELLOW}{tps1:6.2f} tok/s{Colors.RESET} ({st_base.get('elapsed_seconds', 0):.2f}s wall, {st_base.get('total_tokens_generated', 0)} toks)")
    print(f" |-- SWEEP    (K={args.wavefront_k}):       {Colors.GREEN}{Colors.BOLD}{tps_k:6.2f} tok/s{Colors.RESET} ({st_swp.get('elapsed_seconds', 0):.2f}s wall, {st_swp.get('total_tokens_generated', 0)} toks)")
    print(f" |-- Measured Speedup:     {Colors.GREEN}{Colors.BOLD}{speedup:.2f}x{Colors.RESET}")
    print(f" |-- Speculative Accepted: {Colors.CYAN}{acc}/{prop} ({alpha:.1f}%){Colors.RESET}")
    print(f" '-- Output Equivalence:   {parity}")
    print("=" * 86 + "\n")


def run_stream_simulation(args):
    print("\n" + "=" * 86)
    print(f" {Colors.BOLD}{Colors.CYAN}SWEEP vs BASELINE: Simulated Dual-Stream Preview (pass --model <tag> for live run){Colors.RESET}")
    print(f" {Colors.DIM}Reference Metrics: Meta-Llama-3-8B-Instruct (Q4_K_M) | Intel i5-14600KF (4.19 -> 10.58 tok/s){Colors.RESET}")
    print("=" * 86)
    print(f"{Colors.BOLD}Prompt:{Colors.RESET} {Colors.WHITE}{args.prompt}{Colors.RESET}\n")

    tokens = SAMPLE_TOKENS[: args.max_tokens]
    total_tokens = len(tokens)
    baseline_tok_delay = (1.0 / 4.19) / args.speed_multiplier
    sweep_tok_delay = (1.0 / 10.58) / args.speed_multiplier

    t_start = time.time()
    next_baseline_time = t_start + baseline_tok_delay
    next_sweep_time = t_start + sweep_tok_delay
    base_idx = 0
    sweep_idx = 0
    sweep_wavefront_events = {2, 5, 8, 12, 16, 20, 24}

    while base_idx < total_tokens or sweep_idx < total_tokens:
        now = time.time()
        elapsed = (now - t_start) * args.speed_multiplier

        if sweep_idx < total_tokens and now >= next_sweep_time:
            tok = tokens[sweep_idx]
            sweep_idx += 1
            is_wf = sweep_idx in sweep_wavefront_events
            badge = f"{Colors.BG_GREEN}{Colors.WHITE} [WF ACC] {Colors.RESET}" if is_wf else f"{Colors.DIM} [VERIFIED]{Colors.RESET}"
            print(f" [{elapsed:5.2f}s] {Colors.GREEN}SWEEP   {Colors.RESET} {make_speedometer(10.58)} 10.58 tok/s ({sweep_idx:2d}/{total_tokens}) {badge} {repr(tok)}")
            if is_wf and sweep_idx < total_tokens:
                tok2 = tokens[sweep_idx]
                sweep_idx += 1
                print(f" [{elapsed:5.2f}s] {Colors.GREEN}SWEEP   {Colors.RESET} {make_speedometer(10.58)} 10.58 tok/s ({sweep_idx:2d}/{total_tokens}) {Colors.BG_GREEN}{Colors.WHITE} [ZERO-DR]{Colors.RESET} {repr(tok2)}")
            next_sweep_time = now + sweep_tok_delay

        if base_idx < total_tokens and now >= next_baseline_time:
            tok = tokens[base_idx]
            base_idx += 1
            print(f" [{elapsed:5.2f}s] {Colors.YELLOW}BASELINE{Colors.RESET} {make_speedometer(4.19)}  4.19 tok/s ({base_idx:2d}/{total_tokens}) {Colors.RED}[DRAM WAIT]{Colors.RESET} {repr(tok)}")
            next_baseline_time = now + baseline_tok_delay

        time.sleep(0.004)

    print("\n" + "=" * 86)
    print(f" Simulation complete ({total_tokens} tokens). Run with `--model llama3:latest` for live execution.")
    print("=" * 86 + "\n")


def main():
    parser = argparse.ArgumentParser(description="SWEEP Side-by-Side Live Terminal Demonstration")
    parser.add_argument("--model", "-m", type=str, default=None, help="GGUF path or Ollama model tag for live execution")
    parser.add_argument("--gpu-layers", "-ngl", type=int, default=0, help="GPU layers (0=CPU, -1=auto, 99=full)")
    parser.add_argument("--threads", "-t", type=int, default=0, help="CPU threads (0=auto)")
    parser.add_argument("--wavefront-k", "-k", type=int, default=6, help="Wavefront K depth (default: 6)")
    parser.add_argument("--backend", type=str, default="cpu", help="Backend (auto, cpu, cuda, vulkan, rocm, metal)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy bit-exact)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed when temperature > 0")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt text")
    parser.add_argument("--speed-multiplier", "-s", type=float, default=1.0, help="Simulation playback speed multiplier")
    parser.add_argument("--max-tokens", "-n", type=int, default=48, help="Max tokens to generate")
    parser.add_argument("--simulate", action="store_true", help="Force offline simulated preview")
    args = parser.parse_args()

    if args.model and not args.simulate:
        run_live_benchmark(args)
    else:
        run_stream_simulation(args)


if __name__ == "__main__":
    main()
