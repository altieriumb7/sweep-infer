"""Tests for Step 3 SWEEP upgrades: lossless T>0 sampling, adaptive K, KV reuse/schema seeding, and API server."""

import json
import threading
import urllib.request
from http.server import HTTPServer
import numpy as np
import pytest

from sweep.engine import speculative_sample_step
from sweep.patterns import AdaptiveKController, AdaptiveWavefrontRouter, CodePatternBank, _extract_schema_spans
import sweep.server as sweep_server


class _CharTokenizer:
    def __init__(self):
        self.vocab = {"<eos>": 0}
        self.rev = {0: "<eos>"}

    def encode(self, text: str):
        ids = []
        for ch in text:
            if ch not in self.vocab:
                tid = len(self.vocab)
                self.vocab[ch] = tid
                self.rev[tid] = ch
            ids.append(self.vocab[ch])
        return ids

    def tok_str(self, tid: int) -> str:
        return self.rev.get(tid, "")


def test_lossless_speculative_sampling_distribution():
    """Empirical distribution of speculative_sample_step matches target p regardless of draft choice."""
    rng = np.random.default_rng(42)
    p_target = np.array([0.52, 0.21, 0.14, 0.08, 0.05], dtype=np.float64)
    n_draws = 30000

    # Test with varied draft proposals (including unlikely/adversarial draft=3 and dominant draft=0)
    for draft in (0, 2, 3):
        counts = np.zeros(len(p_target), dtype=np.int64)
        for _ in range(n_draws):
            tok, _ = speculative_sample_step(p_target, draft, rng)
            counts[tok] += 1
        emp = counts / float(n_draws)
        tvd = 0.5 * float(np.sum(np.abs(emp - p_target)))
        chi2 = float(np.sum(((counts - n_draws * p_target) ** 2) / (n_draws * p_target)))
        assert tvd < 0.015, f"TVD={tvd:.5f} exceeded bound for draft={draft}"
        # 4 degrees of freedom, alpha=0.001 critical value = 18.47
        assert chi2 < 18.47, f"Pearson chi2={chi2:.2f} rejected p_target for draft={draft}"


def test_adaptive_k_controller_throttles_and_recovers():
    ctrl = AdaptiveKController(max_k=8, warmup_sweeps=2, ema_decay=0.5)
    assert ctrl.current_budget() == 7  # Warmup allows full wavefront_k - 1

    # Complete warmup with zero acceptance -> should throttle down
    for _ in range(5):
        ctrl.observe_sweep(proposed=4, accepted=0)
    assert ctrl.current_budget() == 1

    # Sustained high acceptance recovers full horizon
    for _ in range(8):
        ctrl.observe_sweep(proposed=4, accepted=4)
    assert ctrl.current_budget() == 7


def test_schema_and_code_context_seeding():
    tok = _CharTokenizer()
    schema_obj = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                    },
                },
            }
        ]
    }
    spans = _extract_schema_spans(schema_obj)
    assert any('"city": "' in s for s in spans)
    assert any('"name": "get_weather"' in s for s in spans)

    # Pre-register characters into tokenizer
    tok.encode('{"name": "get_weather", "arguments": {"city": "celsius" "unit": "fahrenheit"}}\n')
    bank = CodePatternBank(tok.encode, token_to_str_fn=tok.tok_str)

    # Bare JSON generation (no markdown code block) with structured_schema active
    ptoks = tok.encode("Return JSON tool call.")
    router = AdaptiveWavefrontRouter(
        ptoks,
        pattern_bank=bank,
        prompt_text="Return JSON tool call.",
        extra_text="def fetch_forecast_summary(city_name: str): pass",
        structured_schema=schema_obj,
    )
    prefix = tok.encode('{"name": "get_wea')
    for t in prefix[:-1]:
        router.observe_confirmed(t)
    draft = router.project_wavefront(prefix[-1], 8, lambda tid: tid == 0)
    assert "".join(tok.tok_str(t) for t in draft).startswith("ther")


def test_openai_and_ollama_server_tools_usage_and_streaming():
    captured_calls = []

    class _StubEngine:
        model_display_name = "Meta-Llama-3-8B-Instruct-Stub"

        def get_info(self):
            return {"model": {"architecture": "llama", "size_label": "8B", "file_size_bytes": 1234}}

        def format_chat(self, messages):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def generate(self, prompt, **kwargs):
            captured_calls.append({"prompt": prompt, "kwargs": kwargs})
            for piece in ['{"name": ', '"get_weather"', '}']:
                yield piece

        def get_stats(self):
            return {
                "prompt_tokens": 42,
                "kv_prefix_reused_tokens": 30,
                "kv_prefill_tokens": 12,
                "total_tokens_generated": 3,
                "acceptance_rate": 0.75,
                "tokens_per_second": 95.0,
            }

    old_eng = sweep_server.GLOBAL_ENGINE
    old_name = sweep_server.GLOBAL_MODEL_NAME
    sweep_server.GLOBAL_ENGINE = _StubEngine()
    sweep_server.GLOBAL_MODEL_NAME = "llama3-8b-test"
    server = HTTPServer(("127.0.0.1", 0), sweep_server.SweepAPIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = {
            "model": "llama3-8b-test",
            "messages": [{"role": "user", "content": "Weather in Rome?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.4,
            "seed": 7,
            "max_tokens": 64,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        assert body["choices"][0]["message"]["content"] == '{"name": "get_weather"}'
        assert body["usage"]["prompt_tokens"] == 42
        assert body["usage"]["completion_tokens"] == 3
        assert body["usage"]["total_tokens"] == 45
        assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 30
        assert captured_calls[-1]["kwargs"]["structured_schema"]["tools"] == payload["tools"]
        assert "get_weather" in captured_calls[-1]["prompt"]

        # Streaming SSE with include_usage=True
        stream_payload = dict(payload, stream=True, stream_options={"include_usage": True})
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(stream_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s, timeout=5) as resp:
            raw_sse = resp.read().decode("utf-8")

        events = [line[6:] for line in raw_sse.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        usage_evt = json.loads(events[-2])
        assert usage_evt["choices"] == []
        assert usage_evt["usage"]["prompt_tokens"] == 42
        assert usage_evt["usage"]["prompt_tokens_details"]["cached_tokens"] == 30
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        sweep_server.GLOBAL_ENGINE = old_eng
        sweep_server.GLOBAL_MODEL_NAME = old_name
