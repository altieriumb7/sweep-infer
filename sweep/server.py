"""
SWEEP Ollama & OpenAI Drop-In API Server
Author: Umberto Altieri
License: MIT
"""

import argparse
import datetime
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
        stop = req.get("stop") or opts.get("stop")
        if isinstance(stop, str):
            stop = [stop]

        if self.path == "/api/generate":
            prompt = req.get("prompt", "")
            max_tokens = int(opts.get("num_predict", req.get("max_tokens", 128)))
            self._handle_generate(prompt, stream, max_tokens, temperature, stop)
        elif self.path == "/api/chat":
            messages = req.get("messages", [])
            max_tokens = int(opts.get("num_predict", req.get("max_tokens", 128)))
            prompt = self._format_chat_messages(messages)
            self._handle_chat(prompt, stream, max_tokens, temperature, stop)
        elif self.path == "/v1/chat/completions":
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens", 128))
            prompt = self._format_chat_messages(messages)
            self._handle_openai(prompt, stream, max_tokens, temperature, stop)
        else:
            self._send_json(404, {"error": f"Endpoint {self.path} not found"})

    def _format_chat_messages(self, messages: list) -> str:
        return GLOBAL_ENGINE.format_chat(messages)

    def _handle_generate(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop):
        t0 = time.time()
        if not stream:
            tokens_text = list(GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop))
            dt = time.time() - t0
            self._send_json(200, {
                "model": GLOBAL_MODEL_NAME,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "response": "".join(tokens_text),
                "done": True,
                "total_duration": int(dt * 1e9),
                "eval_count": len(tokens_text),
                "eval_duration": int(dt * 1e9),
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            count = 0
            for piece in GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop):
                count += 1
                line = json.dumps({"model": GLOBAL_MODEL_NAME, "response": piece, "done": False}) + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            dt = time.time() - t0
            line = json.dumps({
                "model": GLOBAL_MODEL_NAME,
                "response": "",
                "done": True,
                "eval_count": count,
                "eval_duration": int(dt * 1e9),
            }) + "\n"
            self.wfile.write(line.encode("utf-8"))

    def _handle_chat(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop):
        t0 = time.time()
        if not stream:
            tokens_text = list(GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop))
            dt = time.time() - t0
            self._send_json(200, {
                "model": GLOBAL_MODEL_NAME,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "message": {"role": "assistant", "content": "".join(tokens_text)},
                "done": True,
                "total_duration": int(dt * 1e9),
                "eval_count": len(tokens_text),
                "eval_duration": int(dt * 1e9),
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            count = 0
            for piece in GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop):
                count += 1
                line = json.dumps({"model": GLOBAL_MODEL_NAME, "message": {"role": "assistant", "content": piece}, "done": False}) + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            line = json.dumps({"model": GLOBAL_MODEL_NAME, "done": True, "eval_count": count}) + "\n"
            self.wfile.write(line.encode("utf-8"))

    def _handle_openai(self, prompt: str, stream: bool, max_tokens: int, temperature: float, stop):
        req_id = f"chatcmpl-{int(time.time())}"
        created = int(time.time())
        if not stream:
            tokens_text = list(GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop))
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
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": len(tokens_text),
                    "total_tokens": len(tokens_text),
                },
            })
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            for piece in GLOBAL_ENGINE.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop):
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
            self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWEEP Ollama & OpenAI Drop-In API Server")
    parser.add_argument("--model", "-m", type=str, required=True, help="GGUF path or Ollama model tag")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", "-p", type=int, default=11434)
    parser.add_argument("--gpu-layers", "-ngl", type=int, default=0)
    parser.add_argument("--threads", "-t", type=int, default=0)
    parser.add_argument("--ctx", "-c", type=int, default=2048)
    parser.add_argument("--wavefront-k", "-k", type=int, default=4)
    parser.add_argument("--backend", type=str, default="auto")
    args = parser.parse_args()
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
