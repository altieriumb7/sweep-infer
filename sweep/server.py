"""
SWEEP Ollama & OpenAI Drop-In API Server
Author: Umberto Altieri
License: MIT
"""

import argparse
import datetime
import inspect
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

from .engine import SweepEngine

GLOBAL_ENGINE: SweepEngine = None
GLOBAL_MODEL_NAME = "sweep-model"


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class SweepAPIHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _model_tag_entry(self) -> dict:
        info = GLOBAL_ENGINE.get_info() if GLOBAL_ENGINE else {}
        m = info.get("model", {})
        return {
            "name": GLOBAL_MODEL_NAME,
            "model": GLOBAL_MODEL_NAME,
            "modified_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "size": m.get("file_size_bytes", 0),
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": m.get("architecture", "llama"),
                "parameter_size": m.get("size_label", ""),
                "quantization_level": "GGUF",
            },
        }

    def do_GET(self):
        if self.path in ("/api/version", "/version"):
            self._send_json(200, {"version": "0.5.0-sweep"})
        elif self.path in ("/api/tags", "/v1/models"):
            entry = self._model_tag_entry()
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": GLOBAL_MODEL_NAME, "object": "model", "owned_by": "sweep"}]})
            else:
                self._send_json(200, {"models": [entry]})
        else:
            self._send_json(200, {"status": "SWEEP Inference Engine Online", "engine": GLOBAL_ENGINE.get_info() if GLOBAL_ENGINE else {}})

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len).decode("utf-8")
        try:
            req = json.loads(post_data) if post_data else {}
        except Exception:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if self.path == "/api/show":
            self._send_json(200, self._model_tag_entry())
            return

        opts = req.get("options", {}) or {}
        stream = bool(req.get("stream", False))
        temperature = float(req.get("temperature", opts.get("temperature", 0.0)))
        top_p = float(req.get("top_p", opts.get("top_p", 1.0)))
        seed = req.get("seed", opts.get("seed"))
        if seed is not None:
            seed = int(seed)
        stop = req.get("stop") or opts.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        code_context = req.get("code_context")

        if self.path == "/api/generate":
            prompt = req.get("prompt", "")
            sys_msg = req.get("system")
            if sys_msg and not req.get("raw", False):
                prompt = self._format_chat_messages([
                    {"role": "system", "content": str(sys_msg)},
                    {"role": "user", "content": str(prompt)},
                ])
            max_tokens = int(opts.get("num_predict", req.get("max_tokens", 512)))
            self._handle_generate(
                prompt, stream, max_tokens, temperature, stop,
                seed=seed, top_p=top_p, code_context=code_context,
            )
        elif self.path == "/api/chat":
            messages = req.get("messages", [])
            max_tokens = int(opts.get("num_predict", req.get("max_tokens", 128)))
            tools = req.get("tools")
            response_format = req.get("response_format") or (
                {"type": "json_schema", "json_schema": {"schema": req["format"]}}
                if isinstance(req.get("format"), dict)
                else None
            )
            prompt, schema_obj = self._prepare_chat_prompt(messages, tools, response_format)
            self._handle_chat(
                prompt, stream, max_tokens, temperature, stop,
                seed=seed, top_p=top_p, code_context=code_context, structured_schema=schema_obj,
            )
        elif self.path == "/v1/chat/completions":
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 128)
            tools = req.get("tools")
            response_format = req.get("response_format")
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))
            prompt, schema_obj = self._prepare_chat_prompt(messages, tools, response_format)
            self._handle_openai(
                prompt, stream, max_tokens, temperature, stop,
                seed=seed, top_p=top_p, code_context=code_context,
                structured_schema=schema_obj, include_usage=include_usage,
            )
        else:
            self._send_json(404, {"error": f"Endpoint {self.path} not found"})

    def _format_chat_messages(self, messages: list) -> str:
        return GLOBAL_ENGINE.format_chat(messages)

    def _prepare_chat_prompt(self, messages: list, tools=None, response_format=None):
        """Builds formatted chat prompt and structured schema seed without mutating caller messages."""
        schema_obj = None
        hints = []
        if tools:
            schema_obj = schema_obj or {}
            schema_obj["tools"] = tools
            hints.append(
                "Available tools (respond using JSON matching tool schemas when invoking tools): "
                + json.dumps(tools, ensure_ascii=False)
            )
        if response_format:
            schema_obj = schema_obj or {}
            schema_obj["response_format"] = response_format
            if isinstance(response_format, dict):
                rtype = response_format.get("type")
                if rtype == "json_schema":
                    js = response_format.get("json_schema", {})
                    hints.append(
                        "Respond strictly with valid JSON conforming to this schema: "
                        + json.dumps(js.get("schema", js), ensure_ascii=False)
                    )
                elif rtype == "json_object":
                    hints.append("Respond strictly with a valid JSON object.")

        if not hints:
            return self._format_chat_messages(messages), schema_obj

        msgs = [dict(m) for m in messages]
        hint_block = "\n".join(hints)
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = f"{msgs[0].get('content', '')}\n\n{hint_block}".strip()
        else:
            msgs.insert(0, {"role": "system", "content": hint_block})
        return self._format_chat_messages(msgs), schema_obj

    def _call_generate(self, prompt: str, max_tokens: int, temperature: float, stop, **extra):
        """Calls GLOBAL_ENGINE.generate forwarding optional kwargs supported by the engine."""
        gen_fn = GLOBAL_ENGINE.generate
        try:
            params = inspect.signature(gen_fn).parameters
            accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except Exception:
            params = {}
            accepts_varkw = False
        kw = {"max_tokens": max_tokens, "temperature": temperature, "stop": stop}
        for k, v in extra.items():
            if v is None:
                continue
            if k == "top_p" and v == 1.0:
                continue
            if accepts_varkw or k in params:
                kw[k] = v
        return gen_fn(prompt, **kw)

    def _get_engine_stats(self) -> dict:
        if GLOBAL_ENGINE and hasattr(GLOBAL_ENGINE, "get_stats"):
            return GLOBAL_ENGINE.get_stats() or {}
        return {}

    def _build_openai_usage(self, fallback_completion_count: int) -> dict:
        stats = self._get_engine_stats()
        ptoks = int(stats.get("prompt_tokens", 0))
        ctoks = int(stats.get("total_tokens_generated", fallback_completion_count))
        reused = int(stats.get("kv_prefix_reused_tokens", 0))
        usage = {
            "prompt_tokens": ptoks,
            "completion_tokens": ctoks,
            "total_tokens": ptoks + ctoks,
        }
        if reused > 0:
            usage["prompt_tokens_details"] = {"cached_tokens": reused}
        return usage

    def _handle_generate(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop, seed=None, top_p: float = 1.0, code_context=None):
        t0 = time.time()
        extra = dict(seed=seed, top_p=top_p, code_context=code_context)
        if not stream:
            tokens_text = list(self._call_generate(prompt, max_tokens, temperature, stop, **extra))
            dt = time.time() - t0
            stats = self._get_engine_stats()
            eval_cnt = int(stats.get("total_tokens_generated", len(tokens_text)))
            self._send_json(200, {
                "model": GLOBAL_MODEL_NAME,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "response": "".join(tokens_text),
                "done": True,
                "total_duration": int(dt * 1e9),
                "prompt_eval_count": int(stats.get("kv_prefill_tokens", 0)),
                "eval_count": eval_cnt,
                "eval_duration": int(dt * 1e9),
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            count = 0
            for piece in self._call_generate(prompt, max_tokens, temperature, stop, **extra):
                count += 1
                line = json.dumps({"model": GLOBAL_MODEL_NAME, "response": piece, "done": False}) + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            dt = time.time() - t0
            stats = self._get_engine_stats()
            line = json.dumps({
                "model": GLOBAL_MODEL_NAME,
                "response": "",
                "done": True,
                "prompt_eval_count": int(stats.get("kv_prefill_tokens", 0)),
                "eval_count": int(stats.get("total_tokens_generated", count)),
                "eval_duration": int(dt * 1e9),
            }) + "\n"
            self.wfile.write(line.encode("utf-8"))

    def _handle_chat(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop, seed=None, top_p: float = 1.0, code_context=None, structured_schema=None):
        t0 = time.time()
        extra = dict(seed=seed, top_p=top_p, code_context=code_context, structured_schema=structured_schema)
        if not stream:
            tokens_text = list(self._call_generate(prompt, max_tokens, temperature, stop, **extra))
            dt = time.time() - t0
            stats = self._get_engine_stats()
            self._send_json(200, {
                "model": GLOBAL_MODEL_NAME,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "message": {"role": "assistant", "content": "".join(tokens_text)},
                "done": True,
                "total_duration": int(dt * 1e9),
                "prompt_eval_count": int(stats.get("kv_prefill_tokens", 0)),
                "eval_count": int(stats.get("total_tokens_generated", len(tokens_text))),
                "eval_duration": int(dt * 1e9),
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            count = 0
            for piece in self._call_generate(prompt, max_tokens, temperature, stop, **extra):
                count += 1
                line = json.dumps({"model": GLOBAL_MODEL_NAME, "message": {"role": "assistant", "content": piece}, "done": False}) + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            stats = self._get_engine_stats()
            line = json.dumps({
                "model": GLOBAL_MODEL_NAME,
                "done": True,
                "prompt_eval_count": int(stats.get("kv_prefill_tokens", 0)),
                "eval_count": int(stats.get("total_tokens_generated", count)),
            }) + "\n"
            self.wfile.write(line.encode("utf-8"))

    def _handle_openai(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop, seed=None, top_p: float = 1.0, code_context=None, structured_schema=None, include_usage: bool = False):
        req_id = f"chatcmpl-{int(time.time())}"
        created = int(time.time())
        extra = dict(seed=seed, top_p=top_p, code_context=code_context, structured_schema=structured_schema)
        if not stream:
            tokens_text = list(self._call_generate(prompt, max_tokens, temperature, stop, **extra))
            usage = self._build_openai_usage(len(tokens_text))
            self._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": GLOBAL_MODEL_NAME,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(tokens_text)},
                    "finish_reason": "stop",
                }],
                "usage": usage,
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            count = 0
            for piece in self._call_generate(prompt, max_tokens, temperature, stop, **extra):
                count += 1
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": GLOBAL_MODEL_NAME,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            done_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": GLOBAL_MODEL_NAME,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
            if include_usage:
                usage_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": GLOBAL_MODEL_NAME,
                    "choices": [],
                    "usage": self._build_openai_usage(count),
                }
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()


def run_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 11434,
    n_gpu_layers: int = 0,
    n_threads: int = 0,
    n_ctx: int = 2048,
    wavefront_k: int = 4,
    backend: str = "auto",
):
    global GLOBAL_ENGINE, GLOBAL_MODEL_NAME
    print(f"[SWEEP] Loading model {model_path} (GPU layers: {n_gpu_layers}, backend: {backend})...")
    GLOBAL_ENGINE = SweepEngine(
        model_path,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        n_ctx=n_ctx,
        wavefront_k=wavefront_k,
        backend=backend,
    )
    GLOBAL_MODEL_NAME = GLOBAL_ENGINE.model_display_name
    print(f"[SWEEP] Server online at http://{host}:{port}")
    server = ThreadedHTTPServer((host, port), SweepAPIHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SWEEP] Shutting down server...")
        GLOBAL_ENGINE.close()
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="SWEEP Ollama & OpenAI Drop-In API Server")
    parser.add_argument("--model", "-m", type=str, required=True, help="GGUF path or Ollama model tag")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", "-p", type=int, default=11434)
    parser.add_argument("--gpu-layers", "-ngl", type=int, default=0)
    parser.add_argument("--threads", "-t", type=int, default=0)
    parser.add_argument("--ctx", "-c", type=int, default=2048)
    parser.add_argument("--wavefront-k", "-k", type=int, default=4)
    parser.add_argument("--backend", type=str, default="auto")
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    main()
