"""
SWEEP Command-Line Interface (CLI)
Author: Umberto Altieri
License: MIT
"""

import argparse
import json

from .engine import SweepEngine
from .hardware import detect_hardware


def cmd_chat(args):
    engine = SweepEngine(
        args.model,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
        n_ctx=args.ctx,
        wavefront_k=args.wavefront_k,
        backend=args.backend,
    )
    info = engine.get_info()
    print("=" * 65)
    print("  SWEEP Interactive Terminal Chat")
    print(f"  Model: {info['model']['name']} ({info['model']['architecture']})")
    print(f"  GPU Layers: {info['n_gpu_layers']} | Threads: {info['n_threads']} | K: {info['wavefront_k']}")
    print("  Type 'exit' or 'quit' to terminate.")
    print("=" * 65)

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    try:
        while True:
            try:
                user_input = input("\nUser > ").strip()
            except EOFError:
                break
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break

            messages.append({"role": "user", "content": user_input})
            print("\nSWEEP > ", end="", flush=True)

            bot_response = []
            for token_piece in engine.generate_chat(
                messages, max_tokens=args.max_tokens, temperature=args.temperature
            ):
                print(token_piece, end="", flush=True)
                bot_response.append(token_piece)
            print()

            messages.append({"role": "assistant", "content": "".join(bot_response)})
    except KeyboardInterrupt:
        print("\nExiting chat...")
    finally:
        engine.close()


def cmd_serve(args):
    from .server import run_server

    run_server(
        args.model,
        host=args.host,
        port=args.port,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
        n_ctx=args.ctx,
        wavefront_k=args.wavefront_k,
        backend=args.backend,
    )


def cmd_info(args):
    payload = {"hardware": detect_hardware()}
    if args.model:
        from .models import get_model_summary, read_gguf_metadata, resolve_model_path

        p, resolved = resolve_model_path(args.model)
        meta = read_gguf_metadata(p)
        payload["model_path"] = p
        payload["model"] = get_model_summary(meta, resolved.get("display_name", ""))
    print(json.dumps(payload, indent=2))


def main():
    parser = argparse.ArgumentParser(
        prog="sweep", description="SWEEP: Universal High-Performance Inference Engine for LLMs"
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_chat = subparsers.add_parser("chat", help="Interactive terminal chat")
    p_chat.add_argument("--model", "-m", type=str, required=True, help="GGUF path or Ollama model tag")
    p_chat.add_argument("--gpu-layers", "-ngl", type=int, default=0, help="GPU layers (0=CPU, -1=auto all, 99=full)")
    p_chat.add_argument("--threads", "-t", type=int, default=0, help="CPU threads (0=auto)")
    p_chat.add_argument("--ctx", "-c", type=int, default=2048, help="Context size")
    p_chat.add_argument("--wavefront-k", "-k", type=int, default=4, help="Max wavefront batch size (1-8)")
    p_chat.add_argument("--backend", type=str, default="auto", choices=["auto", "cpu", "cuda", "vulkan", "rocm", "metal"])
    p_chat.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0=greedy)")
    p_chat.add_argument("--max-tokens", "-n", type=int, default=256, help="Max tokens per turn")
    p_chat.add_argument("--system", type=str, default="", help="Optional system prompt")
    p_chat.set_defaults(func=cmd_chat)

    p_serve = subparsers.add_parser("serve", help="Launch Ollama/OpenAI drop-in server")
    p_serve.add_argument("--model", "-m", type=str, required=True, help="GGUF path or Ollama model tag")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    p_serve.add_argument("--port", "-p", type=int, default=11434, help="Port (default: 11434)")
    p_serve.add_argument("--gpu-layers", "-ngl", type=int, default=0, help="GPU layers (0=CPU, -1=auto all, 99=full)")
    p_serve.add_argument("--threads", "-t", type=int, default=0, help="CPU threads (0=auto)")
    p_serve.add_argument("--ctx", "-c", type=int, default=2048, help="Context size")
    p_serve.add_argument("--wavefront-k", "-k", type=int, default=4, help="Max wavefront batch size (1-8)")
    p_serve.add_argument("--backend", type=str, default="auto", choices=["auto", "cpu", "cuda", "vulkan", "rocm", "metal"])
    p_serve.set_defaults(func=cmd_serve)

    p_info = subparsers.add_parser("info", help="Inspect detected hardware and optional model metadata")
    p_info.add_argument("--model", "-m", type=str, default=None, help="Optional GGUF path or Ollama tag")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
