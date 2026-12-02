import ctypes
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from http.server import HTTPServer
import threading
import urllib.request

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from synaptic_fold.kernels.native_router import (
    NativeNgramRouter,
    compute_column_potentials_avx2,
    compute_topk_entropy_avx2,
    evaluate_speculative_tree_avx2,
    get_kernel_capabilities,
)
from sweep.hardware import detect_hardware, find_llama_library
from sweep.models import (
    detect_template_family,
    format_chat_messages,
    get_model_summary,
    get_stop_strings,
    read_gguf_metadata,
    resolve_model_path,
)
from sweep.engine import (
    CtxBuf,
    ModelParamsBuf,
    _set_ctx_params_abi_safe,
    _set_model_gpu_layers_abi_safe,
)


def _build_synthetic_gguf(path: str, kv_pairs: dict) -> None:
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kv_pairs)))
        for k, v in kv_pairs.items():
            f.write(_pack_str(k))
            if isinstance(v, bool):
                f.write(struct.pack("<IB", 7, int(v)))
            elif isinstance(v, int):
                f.write(struct.pack("<II", 4, v))
            elif isinstance(v, str):
                f.write(struct.pack("<I", 8))
                f.write(_pack_str(v))


def test_kernel_parity_avx2_and_scalar():
    rng = np.random.default_rng(42)
    logits = rng.standard_normal(32000).astype(np.float32) * 3.0
    logits[1234] = 18.5
    logits[5678] = 16.0

    idx_c, prob_c, h_c, m_c = compute_topk_entropy_avx2(logits, len(logits), k=5)
    assert idx_c[0] == 1234
    assert idx_c[1] == 5678
    assert abs(np.sum(prob_c) - 1.0) < 1e-5
    assert h_c >= 0.0 and m_c > 0.5

    # Verify scalar DLL build gives identical outputs
    scalar_topk_dll = os.path.join(ROOT, "build", "bin", "test_scalar_topk.dll")
    if os.path.exists(scalar_topk_dll):
        lib = ctypes.CDLL(scalar_topk_dll)
        lib.synaptic_topk_entropy_avx2.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        out_i = np.zeros(5, dtype=np.int32)
        out_p = np.zeros(5, dtype=np.float32)
        out_h, out_m = ctypes.c_float(), ctypes.c_float()
        lib.synaptic_topk_entropy_avx2(
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(logits), 5,
            out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_h), ctypes.byref(out_m),
        )
        assert np.array_equal(out_i, idx_c)
        assert np.allclose(out_p, prob_c, atol=1e-5)
        assert abs(out_h.value - h_c) < 1e-4

    # Verify column & tree kernels
    x = rng.standard_normal(128).astype(np.float32)
    W = rng.standard_normal((16, 128)).astype(np.float32)
    b = np.zeros(16, dtype=np.float32)
    out = compute_column_potentials_avx2(x, W, b, v_threshold=0.0)
    ref = np.maximum(np.dot(W, x), 0.0)
    assert np.allclose(out, ref, atol=1e-4)

    lat = rng.standard_normal((4, 64)).astype(np.float32)
    bw = rng.standard_normal((4, 64)).astype(np.float32)
    bb = np.zeros(4, dtype=np.float32)
    parents = np.array([-1, 0, 1, 1], dtype=np.int32)
    scores, sel, mask, nsel = evaluate_speculative_tree_avx2(lat, bw, bb, parents, prob_threshold=0.01)
    assert nsel >= 1 and sel[0] == 0 and mask[0, 0] == 1.0


def test_native_ngram_router_isolation():
    r1 = NativeNgramRouter()
    r2 = NativeNgramRouter()
    r1.seed([10, 20, 30, 40])
    r2.seed([10, 20, 99, 100])
    assert r1.query(10, 20) == 30
    assert r2.query(10, 20) == 99
    r1.close()
    r2.close()


def test_libsweep_c_api():
    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    prefix = "" if sys.platform == "win32" else "lib"
    candidates = [
        os.path.join(ROOT, "build", "bin", f"{prefix}sweep{ext}"),
        os.path.join(ROOT, "build", f"{prefix}sweep{ext}"),
    ]
    sweep_lib = next((p for p in candidates if os.path.exists(p)), None)
    if not sweep_lib:
        pytest.skip("libsweep not built")
    lib = ctypes.CDLL(sweep_lib)
    lib.sweep_version.restype = ctypes.c_char_p
    lib.sweep_isa.restype = ctypes.c_char_p
    assert b"SWEEP" in lib.sweep_version()
    assert len(lib.sweep_isa()) > 0


def test_cuda_topk_kernel_if_present():
    ext = ".dll" if sys.platform == "win32" else ".so"
    prefix = "" if sys.platform == "win32" else "lib"
    candidates = [
        os.path.join(ROOT, "build", "bin", f"{prefix}sweep_cuda_kernels{ext}"),
        os.path.join(ROOT, "build", f"{prefix}sweep_cuda_kernels{ext}"),
    ]
    cuda_lib = next((p for p in candidates if os.path.exists(p)), None)
    if not cuda_lib:
        pytest.skip("sweep_cuda_kernels not built")
    lib = ctypes.CDLL(cuda_lib)
    lib.sweep_topk_entropy_cuda_host.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.sweep_topk_entropy_cuda_host.restype = ctypes.c_int32
    rng = np.random.default_rng(7)
    logits = rng.standard_normal(128256).astype(np.float32)
    logits[4242] = 22.0
    logits[9999] = 19.0
    out_i = np.zeros(5, dtype=np.int32)
    out_p = np.zeros(5, dtype=np.float32)
    out_h, out_m = ctypes.c_float(), ctypes.c_float()
    rc = lib.sweep_topk_entropy_cuda_host(
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(logits), 5,
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out_h), ctypes.byref(out_m),
    )
    assert rc == 0
    assert out_i[0] == 4242 and out_i[1] == 9999
    assert out_h.value >= 0.0 and out_m.value > 0.5


def test_hardware_detection_and_library_discovery():
    hw = detect_hardware()
    assert hw["physical_cores"] >= 1
    assert hw["logical_cores"] >= hw["physical_cores"]
    assert "preferred_backend" in hw
    caps = get_kernel_capabilities()
    assert "os" in caps and "machine" in caps
    ll, gg, info = find_llama_library(backend="auto")
    if ll is not None:
        assert info["ggml_device_count"] >= 1


def test_gguf_metadata_and_universal_chat_templates():
    with tempfile.TemporaryDirectory() as td:
        cases = [
            ("qwen2moe", 151645, "<|im_start|>user\n{{ content }}<|im_end|>", "chatml", "<|im_start|>assistant"),
            ("gemma2", 1, "<start_of_turn>user\n", "gemma", "<start_of_turn>model"),
            ("mistral", 2, "[INST] ", "mistral", "[/INST]"),
            ("phi3", 32007, "<|user|>\n", "phi3", "<|assistant|>"),
            ("deepseek2", 100001, "<｜begin▁of▁sentence｜>", "deepseek", "Assistant:"),
            ("llama", 128009, "<|start_header_id|>user<|end_header_id|>", "llama3", "<|start_header_id|>assistant"),
            ("qwen35", 248044, "<|im_start|>user\n", "chatml", "<|im_start|>assistant"),
            ("qwen35moe", 248044, "<|im_start|>user\n", "chatml", "<|im_start|>assistant"),
        ]
        for idx, (arch, eos, tmpl, exp_family, exp_marker) in enumerate(cases):
            p = os.path.join(td, f"model_{idx}.gguf")
            _build_synthetic_gguf(p, {
                "general.architecture": arch,
                "general.name": f"test-{arch}-8b",
                "general.size_label": "8B",
                "tokenizer.ggml.eos_token_id": eos,
                "tokenizer.chat_template": tmpl,
                f"{arch}.context_length": 32768,
                f"{arch}.expert_count": 8 if "moe" in arch else 0,
            })
            meta = read_gguf_metadata(p)
            assert meta["general.architecture"] == arch
            summary = get_model_summary(meta)
            assert summary["context_length_train"] == 32768
            assert summary["is_moe"] == ("moe" in arch)
            assert summary["is_hybrid_recurrent"] == arch.startswith("qwen35")
            assert detect_template_family(meta) == exp_family
            rendered = format_chat_messages(
                [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi"}],
                meta=meta,
            )
            assert exp_marker in rendered
            assert len(get_stop_strings(meta)) >= 1


def test_abi_safe_param_patching():
    # Modern layout (2 pointers + n_gpu_layers at ints[4], split_mode=1 at ints[5])
    mp = ModelParamsBuf()
    ints = ctypes.cast(ctypes.byref(mp), ctypes.POINTER(ctypes.c_int32))
    ints[4] = -1
    ints[5] = 1
    _set_model_gpu_layers_abi_safe(mp, 0)
    assert ints[4] == 0
    _set_model_gpu_layers_abi_safe(mp, 99)
    assert ints[4] == 99

    # Legacy layout (n_gpu_layers at ints[0], split_mode=1 at ints[1])
    mp_old = ModelParamsBuf()
    ints_old = ctypes.cast(ctypes.byref(mp_old), ctypes.POINTER(ctypes.c_int32))
    ints_old[0] = -1
    ints_old[1] = 1
    _set_model_gpu_layers_abi_safe(mp_old, 24)
    assert ints_old[0] == 24

    cp = CtxBuf()
    cp.ints[0] = 512
    cp.ints[1] = 2048
    cp.ints[3] = 1
    cp.ints[4] = 0
    cp.ints[7] = 4
    cp.ints[8] = 4
    _set_ctx_params_abi_safe(cp, 4096, 12, n_rs_seq=8)
    assert cp.ints[0] == 4096
    assert cp.ints[4] == 8
    assert cp.ints[7] == 12 and cp.ints[8] == 12


def test_server_endpoints_with_mock_engine():
    import sweep.server as srv

    class MockEngine:
        model_display_name = "qwen2.5:7b"
        def get_info(self):
            return {"model": {"name": "qwen2.5:7b", "architecture": "qwen2", "size_label": "7B", "file_size_bytes": 4600000000}}
        def format_chat(self, msgs):
            return format_chat_messages(msgs, meta={"general.architecture": "qwen2"})
        def generate(self, prompt, max_tokens=16, temperature=0.0, stop=None):
            for tok in ["Hello", " world", "!"]:
                yield tok

    srv.GLOBAL_ENGINE = MockEngine()
    srv.GLOBAL_MODEL_NAME = "qwen2.5:7b"
    httpd = srv.ThreadedHTTPServer(("127.0.0.1", 0), srv.SweepAPIHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags") as r:
            tags = json.loads(r.read().decode())
            assert tags["models"][0]["details"]["family"] == "qwen2"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            sse = r.read().decode()
            assert "data: [DONE]" in sse
            assert "Hello" in sse
    finally:
        httpd.shutdown()
        httpd.server_close()
