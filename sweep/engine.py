"""
SWEEP High-Level Universal Python Engine API
Supports GGUF & Ollama models across x86_64 (AVX2/SSE4.2), ARM64 (NEON),
NVIDIA CUDA, AMD ROCm, Vulkan, and Apple Metal.

Author: Umberto Altieri
License: MIT
"""

import codecs
import ctypes
import os
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple
import numpy as np

from .hardware import detect_hardware, find_llama_library
from .models import (
    collect_eog_tokens,
    format_chat_messages,
    get_model_summary,
    get_stop_strings,
    is_recurrent_or_hybrid,
    read_gguf_metadata,
    resolve_model_path,
)


class ModelParamsBuf(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * 512)]


class CtxBuf(ctypes.Structure):
    _fields_ = [("ints", ctypes.c_int32 * 128)]


class llama_batch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class WavefrontRouter:
    """Hybrid order-2 (CRC32/SplitMix native) + order-1 fallback associative router."""

    def __init__(self, prompt_tokens: List[int]):
        self.bigram: Dict[int, Dict[int, int]] = {}
        self.native = None
        try:
            from synaptic_fold.kernels.native_router import NativeNgramRouter
            self.native = NativeNgramRouter()
            if len(prompt_tokens) >= 3:
                self.native.seed(prompt_tokens)
        except Exception:
            self.native = None

        self.trigram: Dict[Tuple[int, int], int] = {}
        for i in range(len(prompt_tokens) - 1):
            self.observe_bigram(prompt_tokens[i], prompt_tokens[i + 1])
            if self.native is None and i + 2 < len(prompt_tokens):
                self.trigram[(prompt_tokens[i], prompt_tokens[i + 1])] = prompt_tokens[i + 2]

    def observe_bigram(self, t1: int, t2: int) -> None:
        m = self.bigram.get(t1)
        if m is None:
            self.bigram[t1] = {t2: 1}
        else:
            m[t2] = m.get(t2, 0) + 1

    def observe(self, t_prev: Optional[int], t_curr: int, t_next: int) -> None:
        self.observe_bigram(t_curr, t_next)
        if t_prev is not None:
            if self.native is not None:
                self.native.insert(t_prev, t_curr, t_next)
            else:
                self.trigram[(t_prev, t_curr)] = t_next

    def query(self, t_prev: Optional[int], t_curr: int, min_dominance: float = 0.55, min_count: int = 2) -> int:
        if t_prev is not None:
            if self.native is not None:
                cand = self.native.query(t_prev, t_curr)
            else:
                cand = self.trigram.get((t_prev, t_curr), -1)
            if cand >= 0:
                return cand
        m = self.bigram.get(t_curr)
        if m:
            best_tok, count = max(m.items(), key=lambda x: x[1])
            tot = sum(m.values())
            if count >= min_count and (count / tot) >= min_dominance:
                return best_tok
        return -1

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
            self.native = None


def _set_model_gpu_layers_abi_safe(mparams: ModelParamsBuf, ngl: int) -> None:
    ints = ctypes.cast(ctypes.byref(mparams), ctypes.POINTER(ctypes.c_int32))
    # Modern llama.cpp: 2 pointers (16 bytes -> ints[4]), split_mode at ints[5] == 1
    if ints[0] == 0 and ints[1] == 0 and ints[2] == 0 and ints[3] == 0 and ints[5] in (0, 1, 2):
        ints[4] = int(ngl)
    elif ints[1] in (0, 1, 2):
        ints[0] = int(ngl)
    else:
        ints[4] = int(ngl)


def _set_ctx_params_abi_safe(
    cparams: CtxBuf,
    n_ctx: int,
    n_threads: int,
    n_batch: int = 512,
    n_gpu_layers: int = 0,
    n_rs_seq: int = 0,
) -> None:
    ints = cparams.ints
    ints[0] = int(n_ctx)
    if ints[1] in (512, 1024, 2048):
        ints[1] = int(min(n_batch, n_ctx))
    # Modern llama.cpp exposes n_rs_seq at ints[4] (0 by default)
    if n_rs_seq > 0 and ints[3] == 1 and ints[4] == 0:
        ints[4] = int(n_rs_seq)
    # Locate paired (n_threads, n_threads_batch) defaults
    for i in range(4, 20):
        if 0 < ints[i] <= 256 and ints[i] == ints[i + 1]:
            ints[i] = int(n_threads)
            ints[i + 1] = int(n_threads)
            break
    else:
        ints[7] = int(n_threads)
        ints[8] = int(n_threads)

    # When CPU-only is requested in a process where GPU backends were already loaded,
    # clear offload_kqv and op_offload bools if the modern bool tail signature matches.
    if n_gpu_layers == 0:
        raw = ctypes.cast(ctypes.byref(cparams), ctypes.POINTER(ctypes.c_uint8))
        for off in range(120, 168):
            if raw[off] == 0 and raw[off + 1] == 1 and raw[off + 3] == 1 and raw[off + 4] == 1:
                raw[off + 1] = 0  # offload_kqv = false
                raw[off + 3] = 0  # op_offload = false
                break


class SweepEngine:
    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = 0,
        n_threads: Optional[int] = None,
        n_ctx: int = 2048,
        wavefront_k: int = 4,
        entropy_threshold: float = 0.55,
        margin_threshold: float = 0.60,
        backend: str = "auto",
    ):
        resolved_path, resolved_meta = resolve_model_path(model_path)
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(f"Model not found: {model_path} (resolved: {resolved_path})")

        self.model_path = resolved_path
        self.model_display_name = resolved_meta.get("display_name", os.path.basename(resolved_path))
        self.gguf_meta = read_gguf_metadata(self.model_path)
        self.backend = backend

        self.libllama, self.libggml, self.backend_info = find_llama_library(backend=backend)
        if not self.libllama:
            raise RuntimeError("Could not find or load libllama dynamic library. Set SWEEP_LLAMA_LIB or install llama.cpp/Ollama.")

        hw = self.backend_info.get("hardware") or detect_hardware()
        if n_threads is None or n_threads <= 0:
            n_threads = int(hw.get("physical_cores", 4))
        self.n_threads = max(1, int(n_threads))

        # Support -1 as "offload all layers if GPU backend is available"
        self._auto_gpu = n_gpu_layers < 0
        if n_gpu_layers < 0:
            self.n_gpu_layers = 999 if self.backend_info.get("gpu_available") else 0
        else:
            self.n_gpu_layers = int(n_gpu_layers)

        self.n_ctx = max(256, int(n_ctx))
        self.wavefront_k = max(1, min(8, int(wavefront_k)))
        self.entropy_threshold = float(entropy_threshold)
        self.margin_threshold = float(margin_threshold)
        self.is_hybrid_recurrent = is_recurrent_or_hybrid(self.gguf_meta)

        self._lock = threading.Lock()
        self._last_stats: Dict[str, Any] = {}
        self._init_c_bindings()

        mparams = self.libllama.llama_model_default_params()
        _set_model_gpu_layers_abi_safe(mparams, self.n_gpu_layers)

        self.model = self.libllama.llama_model_load_from_file(self.model_path.encode("utf-8"), mparams)
        if not self.model and self._auto_gpu and self.n_gpu_layers > 0:
            # Automatic fallback to CPU when model weights exceed available GPU VRAM
            self.n_gpu_layers = 0
            mparams_cpu = self.libllama.llama_model_default_params()
            _set_model_gpu_layers_abi_safe(mparams_cpu, 0)
            self.model = self.libllama.llama_model_load_from_file(self.model_path.encode("utf-8"), mparams_cpu)
        if not self.model:
            raise RuntimeError(f"Failed to load model from path: {self.model_path}")

        self.vocab = (
            self.libllama.llama_model_get_vocab(self.model)
            if hasattr(self.libllama, "llama_model_get_vocab")
            else self.model
        )
        self.vocab_size = int(self.libllama.llama_vocab_n_tokens(self.vocab))
        self.eos_tokens = collect_eog_tokens(self.libllama, self.vocab, self.gguf_meta)
        self.stop_strings = get_stop_strings(self.gguf_meta)
        self.native_topk = self._load_native_topk()

    def _init_c_bindings(self) -> None:
        ll = self.libllama
        ll.llama_model_default_params.restype = ModelParamsBuf
        ll.llama_context_default_params.restype = CtxBuf
        ll.llama_model_load_from_file.argtypes = [ctypes.c_char_p, ModelParamsBuf]
        ll.llama_model_load_from_file.restype = ctypes.c_void_p
        if hasattr(ll, "llama_model_get_vocab"):
            ll.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
            ll.llama_model_get_vocab.restype = ctypes.c_void_p
        ll.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        ll.llama_vocab_n_tokens.restype = ctypes.c_int32
        if hasattr(ll, "llama_vocab_is_eog"):
            ll.llama_vocab_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            ll.llama_vocab_is_eog.restype = ctypes.c_bool
        if hasattr(ll, "llama_vocab_eos"):
            ll.llama_vocab_eos.argtypes = [ctypes.c_void_p]
            ll.llama_vocab_eos.restype = ctypes.c_int32
        if hasattr(ll, "llama_vocab_eot"):
            ll.llama_vocab_eot.argtypes = [ctypes.c_void_p]
            ll.llama_vocab_eot.restype = ctypes.c_int32
        ll.llama_init_from_model.argtypes = [ctypes.c_void_p, CtxBuf]
        ll.llama_init_from_model.restype = ctypes.c_void_p
        ll.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        ll.llama_batch_init.restype = llama_batch
        ll.llama_batch_free.argtypes = [llama_batch]
        ll.llama_batch_free.restype = None
        ll.llama_decode.argtypes = [ctypes.c_void_p, llama_batch]
        ll.llama_decode.restype = ctypes.c_int32
        ll.llama_get_logits.argtypes = [ctypes.c_void_p]
        ll.llama_get_logits.restype = ctypes.POINTER(ctypes.c_float)
        ll.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        ll.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)

        if hasattr(ll, "llama_get_memory") and hasattr(ll, "llama_memory_seq_rm"):
            ll.llama_get_memory.argtypes = [ctypes.c_void_p]
            ll.llama_get_memory.restype = ctypes.c_void_p
            ll.llama_memory_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            ll.llama_memory_seq_rm.restype = ctypes.c_bool
        if hasattr(ll, "llama_kv_self_seq_rm"):
            ll.llama_kv_self_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            ll.llama_kv_self_seq_rm.restype = ctypes.c_bool
        if hasattr(ll, "llama_kv_cache_seq_rm"):
            ll.llama_kv_cache_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            ll.llama_kv_cache_seq_rm.restype = ctypes.c_bool
        if hasattr(ll, "llama_n_rs_seq"):
            ll.llama_n_rs_seq.argtypes = [ctypes.c_void_p]
            ll.llama_n_rs_seq.restype = ctypes.c_uint32

        ll.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
        ]
        ll.llama_tokenize.restype = ctypes.c_int32
        ll.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
        ]
        ll.llama_token_to_piece.restype = ctypes.c_int32
        ll.llama_free.argtypes = [ctypes.c_void_p]
        ll.llama_model_free.argtypes = [ctypes.c_void_p]

    def _load_native_topk(self):
        try:
            from synaptic_fold.kernels.native_router import compute_topk_entropy_avx2
            return compute_topk_entropy_avx2
        except Exception:
            return None

    def _is_eog(self, token: int) -> bool:
        if token < 0 or token in self.eos_tokens:
            return True
        if hasattr(self.libllama, "llama_vocab_is_eog"):
            if bool(self.libllama.llama_vocab_is_eog(self.vocab, int(token))):
                self.eos_tokens.add(int(token))
                return True
        return False

    def _kv_rollback(self, ctx: ctypes.c_void_p, mem: Optional[ctypes.c_void_p], p0: int) -> bool:
        if mem and hasattr(self.libllama, "llama_memory_seq_rm"):
            return bool(self.libllama.llama_memory_seq_rm(mem, 0, p0, -1))
        if hasattr(self.libllama, "llama_kv_self_seq_rm"):
            return bool(self.libllama.llama_kv_self_seq_rm(ctx, 0, p0, -1))
        if hasattr(self.libllama, "llama_kv_cache_seq_rm"):
            return bool(self.libllama.llama_kv_cache_seq_rm(ctx, 0, p0, -1))
        return False

    def get_info(self) -> Dict[str, Any]:
        return {
            "model": get_model_summary(self.gguf_meta, self.model_display_name),
            "vocab_size": self.vocab_size,
            "n_gpu_layers": self.n_gpu_layers,
            "n_threads": self.n_threads,
            "n_ctx": self.n_ctx,
            "wavefront_k": self.wavefront_k,
            "backend": self.backend_info,
        }

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._last_stats)

    def format_chat(self, messages: List[Dict[str, str]]) -> str:
        return format_chat_messages(messages, meta=self.gguf_meta, libllama=self.libllama, model=self.model)

    def tokenize(self, text: str, add_special: Optional[bool] = None) -> List[int]:
        b = text.encode("utf-8")
        if add_special is None:
            # Avoid double-BOS when prompt already starts with an explicit template BOS marker
            has_explicit_bos = text.startswith(("<|begin_of_text|>", "<s>", "<bos>", "<｜begin▁of▁sentence｜>"))
            add_special = not has_explicit_bos
        cap = max(len(b) + 64, 256)
        buf = (ctypes.c_int32 * cap)()
        n = self.libllama.llama_tokenize(self.vocab, b, len(b), buf, cap, bool(add_special), True)
        if n < 0:
            cap = -n + 16
            buf = (ctypes.c_int32 * cap)()
            n = self.libllama.llama_tokenize(self.vocab, b, len(b), buf, cap, bool(add_special), True)
        return [int(buf[i]) for i in range(max(0, n))]

    def token_to_bytes(self, token: int) -> bytes:
        buf = ctypes.create_string_buffer(256)
        rlen = self.libllama.llama_token_to_piece(self.vocab, int(token), buf, 256, 0, False)
        if rlen > 0:
            return buf.raw[:rlen]
        if rlen < 0:
            big_buf = ctypes.create_string_buffer(-rlen + 8)
            rlen2 = self.libllama.llama_token_to_piece(self.vocab, int(token), big_buf, -rlen + 8, 0, False)
            if rlen2 > 0:
                return big_buf.raw[:rlen2]
        return b""

    def token_to_str(self, token: int) -> str:
        return self.token_to_bytes(token).decode("utf-8", errors="replace")

    def _compute_entropy(self, l_ptr, k: int = 5):
        if self.native_topk:
            return self.native_topk(l_ptr, self.vocab_size, k)
        logits = np.ctypeslib.as_array(l_ptr, shape=(self.vocab_size,))
        k_eff = max(1, min(k, self.vocab_size))
        top_idx = np.argpartition(logits, -k_eff)[-k_eff:]
        top_idx = top_idx[np.argsort(-logits[top_idx])]
        top_vals = logits[top_idx]
        exp_v = np.exp(top_vals - np.max(top_vals))
        probs = exp_v / np.sum(exp_v)
        H = float(-np.sum(probs * np.log2(probs + 1e-12)))
        margin = float(probs[0] - (probs[1] if k_eff > 1 else 0.0))
        return top_idx, probs, H, margin

    def _select_token(self, idx: np.ndarray, probs: np.ndarray, temperature: float, rng: Optional[np.random.Generator]) -> int:
        if temperature <= 0.0 or len(idx) == 1:
            return int(idx[0])
        scaled = np.log(np.maximum(probs, 1e-12)) / float(temperature)
        scaled -= np.max(scaled)
        p = np.exp(scaled)
        p /= np.sum(p)
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.choice(idx, p=p))

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> Generator[str, None, None]:
        with self._lock:
            t0 = time.perf_counter()
            prompt_tokens = self.tokenize(prompt)
            if not prompt_tokens:
                return

            # Truncate left if prompt exceeds context budget
            if len(prompt_tokens) >= self.n_ctx - 4:
                prompt_tokens = prompt_tokens[-(self.n_ctx - 8):]

            has_rs_api = hasattr(self.libllama, "llama_n_rs_seq")
            req_rs_seq = max(self.wavefront_k, 8) if (self.is_hybrid_recurrent and self.wavefront_k > 1 and has_rs_api) else 0
            batch_size = 512 if self.n_gpu_layers > 0 else 2048
            cparams = self.libllama.llama_context_default_params()
            _set_ctx_params_abi_safe(cparams, self.n_ctx, self.n_threads, batch_size, self.n_gpu_layers, req_rs_seq)

            ctx = self.libllama.llama_init_from_model(self.model, cparams)
            if not ctx and self.n_gpu_layers > 0:
                # Retry with smaller batch / CPU offload fallback if VRAM was exhausted
                _set_ctx_params_abi_safe(cparams, self.n_ctx, self.n_threads, 256, 0, req_rs_seq)
                ctx = self.libllama.llama_init_from_model(self.model, cparams)
            if not ctx and self._auto_gpu and self.n_gpu_layers > 0:
                self.libllama.llama_model_free(self.model)
                mparams = self.libllama.llama_model_default_params()
                _set_model_gpu_layers_abi_safe(mparams, 0)
                self.n_gpu_layers = 0
                self.model = self.libllama.llama_model_load_from_file(self.model_path.encode("utf-8"), mparams)
                if self.model:
                    cparams = self.libllama.llama_context_default_params()
                    _set_ctx_params_abi_safe(cparams, self.n_ctx, self.n_threads, 2048, 0, req_rs_seq)
                    ctx = self.libllama.llama_init_from_model(self.model, cparams)
            if not ctx:
                raise RuntimeError("Failed to initialize llama_context.")
            mem = self.libllama.llama_get_memory(ctx) if hasattr(self.libllama, "llama_get_memory") else None
            router = WavefrontRouter(prompt_tokens)
            utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
            rng = np.random.default_rng(seed) if temperature > 0.0 else None
            if self.is_hybrid_recurrent:
                can_speculate = bool(has_rs_api and self.libllama.llama_n_rs_seq(ctx) > 0)
            else:
                can_speculate = True

            stop_list = list(self.stop_strings)
            if stop:
                stop_list.extend(stop)

            sweeps = 0
            proposed = 0
            accepted = 0
            generated = 0
            batch = None

            try:
                CHUNK = 512
                for offset in range(0, len(prompt_tokens), CHUNK):
                    chunk = prompt_tokens[offset:offset + CHUNK]
                    batch_p = self.libllama.llama_batch_init(len(chunk) + 16, 0, 1)
                    try:
                        for i, tok in enumerate(chunk):
                            batch_p.token[i] = tok
                            batch_p.pos[i] = offset + i
                            batch_p.n_seq_id[i] = 1
                            batch_p.seq_id[i][0] = 0
                            batch_p.logits[i] = 1 if (offset + i == len(prompt_tokens) - 1) else 0
                        batch_p.n_tokens = len(chunk)
                        if self.libllama.llama_decode(ctx, batch_p) != 0:
                            raise RuntimeError("llama_decode failed during prompt prefill.")
                    finally:
                        self.libllama.llama_batch_free(batch_p)

                l_ptr = self.libllama.llama_get_logits(ctx)
                idx, p, H_local, margin = self._compute_entropy(l_ptr, 5)
                prev_token: Optional[int] = prompt_tokens[-1]
                next_token = self._select_token(idx, p, temperature, rng)

                curr_pos = len(prompt_tokens)
                batch = self.libllama.llama_batch_init(self.wavefront_k + 4, 0, 1)
                tail_text = ""

                while generated < max_tokens and curr_pos < self.n_ctx:
                    if self._is_eog(next_token):
                        break

                    # Speculative multi-token wavefront (K = 2..wavefront_k) when greedy & confident
                    draft_tokens: List[int] = []
                    gate_open = (
                        can_speculate
                        and temperature <= 0.0
                        and self.wavefront_k > 1
                        and H_local < self.entropy_threshold
                        and margin >= self.margin_threshold
                        and (generated + 2 <= max_tokens)
                        and (curr_pos + 2 < self.n_ctx)
                    )
                    if gate_open:
                        p0, p1 = prev_token, next_token
                        while (
                            len(draft_tokens) < (self.wavefront_k - 1)
                            and (generated + 1 + len(draft_tokens) < max_tokens)
                            and (curr_pos + 1 + len(draft_tokens) < self.n_ctx)
                        ):
                            cand = router.query(p0, p1)
                            if cand < 0 or self._is_eog(cand):
                                break
                            draft_tokens.append(cand)
                            p0, p1 = p1, cand

                    batch.token[0] = next_token
                    batch.pos[0] = curr_pos
                    batch.n_seq_id[0] = 1
                    batch.seq_id[0][0] = 0
                    batch.logits[0] = 1
                    for j, dt in enumerate(draft_tokens):
                        batch.token[1 + j] = dt
                        batch.pos[1 + j] = curr_pos + 1 + j
                        batch.n_seq_id[1 + j] = 1
                        batch.seq_id[1 + j][0] = 0
                        batch.logits[1 + j] = 1
                    batch.n_tokens = 1 + len(draft_tokens)

                    if self.libllama.llama_decode(ctx, batch) != 0:
                        break
                    sweeps += 1
                    proposed += len(draft_tokens)

                    piece = utf8_dec.decode(self.token_to_bytes(next_token), final=False)
                    generated += 1
                    if piece:
                        tail_text = (tail_text + piece)[-64:]
                        if any(s and s in tail_text for s in stop_list):
                            break
                        yield piece

                    matched = 0
                    hist_prev, hist_curr = prev_token, next_token
                    hit_stop = False

                    for j in range(len(draft_tokens) + 1):
                        lj_ptr = self.libllama.llama_get_logits_ith(ctx, j)
                        idxj, pj, Hj, mj = self._compute_entropy(lj_ptr, 5)
                        pred_tok = self._select_token(idxj, pj, temperature, rng)
                        router.observe(hist_prev, hist_curr, pred_tok)

                        if j < len(draft_tokens) and pred_tok == draft_tokens[j] and generated < max_tokens:
                            accepted += 1
                            matched += 1
                            d_piece = utf8_dec.decode(self.token_to_bytes(pred_tok), final=False)
                            generated += 1
                            if d_piece:
                                tail_text = (tail_text + d_piece)[-64:]
                                if any(s and s in tail_text for s in stop_list):
                                    hit_stop = True
                                    break
                                yield d_piece
                            hist_prev, hist_curr = hist_curr, pred_tok
                        else:
                            if j < len(draft_tokens):
                                if not self._kv_rollback(ctx, mem, curr_pos + 1 + matched):
                                    can_speculate = False
                            prev_token = hist_curr
                            next_token = pred_tok
                            H_local, margin = Hj, mj
                            break

                    if hit_stop:
                        break
                    curr_pos += 1 + matched

                rem = utf8_dec.decode(b"", final=True)
                if rem:
                    yield rem
            finally:
                dt = time.perf_counter() - t0
                self._last_stats = {
                    "tokens_per_second": (generated / dt) if dt > 0 else 0.0,
                    "acceptance_rate": (accepted / proposed) if proposed > 0 else 0.0,
                    "total_tokens_generated": generated,
                    "total_wavefront_sweeps": sweeps,
                    "speculative_accepted": accepted,
                    "speculative_proposed": proposed,
                    "elapsed_seconds": dt,
                }
                if batch is not None:
                    self.libllama.llama_batch_free(batch)
                router.close()
                self.libllama.llama_free(ctx)

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> Generator[str, None, None]:
        prompt = self.format_chat(messages)
        yield from self.generate(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop, seed=seed)

    def close(self) -> None:
        if getattr(self, "model", None):
            self.libllama.llama_model_free(self.model)
            self.model = None
