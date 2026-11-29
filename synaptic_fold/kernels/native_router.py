"""
SynapticFold / SWEEP: Cross-Platform Native Kernel Router.

Supports Windows (.dll), Linux/BSD (.so), and macOS (.dylib) across
x86_64 (AVX2/SSE4.2/scalar), ARM64 (NEON/CRC32), CUDA, and NumPy fallback.
"""

import ctypes
import os
import platform
from typing import Dict, List, Optional, Tuple
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_DIR, "..", ".."))


def _shared_lib_exts() -> List[str]:
    sys_name = platform.system()
    if sys_name == "Windows":
        return [".dll"]
    if sys_name == "Darwin":
        return [".dylib", ".so"]
    return [".so"]


def _find_kernel_lib(base_name: str) -> Optional[ctypes.CDLL]:
    search_dirs = [
        _DIR,
        os.path.join(_ROOT, "build"),
        os.path.join(_ROOT, "build", "Release"),
        os.path.join(_ROOT, "build", "bin"),
        os.path.join(_ROOT, "lib"),
    ]
    exts = _shared_lib_exts()
    prefixes = ["", "lib"] if platform.system() != "Windows" else ["", "lib"]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for pref in prefixes:
            for ext in exts:
                path = os.path.join(d, f"{pref}{base_name}{ext}")
                if os.path.exists(path):
                    try:
                        return ctypes.CDLL(path)
                    except OSError:
                        continue
    return None


_KERNEL_LIB = _find_kernel_lib("synaptic_column_avx2")
_TREE_LIB = _find_kernel_lib("synaptic_tree_avx2")
_TOPK_LIB = _find_kernel_lib("synaptic_entropy_topk_avx2")
_ROUTER_LIB = _find_kernel_lib("synaptic_ngram_router_avx2")
_CUDA_TOPK_LIB = _find_kernel_lib("sweep_cuda_kernels")

# Also check unified libsweep shared library if built via CMake
_UNIFIED_LIB = _find_kernel_lib("sweep")
if _UNIFIED_LIB is not None:
    if _KERNEL_LIB is None and hasattr(_UNIFIED_LIB, "synaptic_column_avx2_forward"):
        _KERNEL_LIB = _UNIFIED_LIB
    if _TREE_LIB is None and hasattr(_UNIFIED_LIB, "synaptic_tree_avx2_forward"):
        _TREE_LIB = _UNIFIED_LIB
    if _TOPK_LIB is None and hasattr(_UNIFIED_LIB, "synaptic_topk_entropy_avx2"):
        _TOPK_LIB = _UNIFIED_LIB
    if _ROUTER_LIB is None and hasattr(_UNIFIED_LIB, "synaptic_ngram_router_init"):
        _ROUTER_LIB = _UNIFIED_LIB

if _KERNEL_LIB is not None:
    try:
        _KERNEL_LIB.synaptic_column_avx2_forward.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ]
        _KERNEL_LIB.synaptic_column_avx2_forward.restype = None
    except Exception:
        _KERNEL_LIB = None

if _TREE_LIB is not None:
    try:
        _TREE_LIB.synaptic_tree_avx2_forward.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
        ]
        _TREE_LIB.synaptic_tree_avx2_forward.restype = None
    except Exception:
        _TREE_LIB = None

if _TOPK_LIB is not None:
    try:
        _TOPK_LIB.synaptic_topk_entropy_avx2.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        _TOPK_LIB.synaptic_topk_entropy_avx2.restype = None
    except Exception:
        _TOPK_LIB = None

if _ROUTER_LIB is not None:
    try:
        _ROUTER_LIB.synaptic_ngram_router_init.argtypes = []
        _ROUTER_LIB.synaptic_ngram_router_init.restype = None
        _ROUTER_LIB.synaptic_ngram_router_insert.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        _ROUTER_LIB.synaptic_ngram_router_insert.restype = None
        _ROUTER_LIB.synaptic_ngram_router_query.argtypes = [ctypes.c_int32, ctypes.c_int32]
        _ROUTER_LIB.synaptic_ngram_router_query.restype = ctypes.c_int32
        _ROUTER_LIB.synaptic_ngram_router_seed.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        _ROUTER_LIB.synaptic_ngram_router_seed.restype = None

        if hasattr(_ROUTER_LIB, "sweep_ngram_create"):
            _ROUTER_LIB.sweep_ngram_create.argtypes = []
            _ROUTER_LIB.sweep_ngram_create.restype = ctypes.c_void_p
            _ROUTER_LIB.sweep_ngram_free.argtypes = [ctypes.c_void_p]
            _ROUTER_LIB.sweep_ngram_free.restype = None
            _ROUTER_LIB.sweep_ngram_reset.argtypes = [ctypes.c_void_p]
            _ROUTER_LIB.sweep_ngram_reset.restype = None
            _ROUTER_LIB.sweep_ngram_insert.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            _ROUTER_LIB.sweep_ngram_insert.restype = None
            _ROUTER_LIB.sweep_ngram_query.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
            _ROUTER_LIB.sweep_ngram_query.restype = ctypes.c_int32
            _ROUTER_LIB.sweep_ngram_seed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
            _ROUTER_LIB.sweep_ngram_seed.restype = None
    except Exception:
        _ROUTER_LIB = None

if _CUDA_TOPK_LIB is not None:
    try:
        _CUDA_TOPK_LIB.sweep_topk_entropy_cuda_host.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        _CUDA_TOPK_LIB.sweep_topk_entropy_cuda_host.restype = ctypes.c_int32
    except Exception:
        _CUDA_TOPK_LIB = None


def is_native_avx2_available() -> bool:
    return _KERNEL_LIB is not None


def is_native_tree_avx2_available() -> bool:
    return _TREE_LIB is not None


def is_native_topk_avx2_available() -> bool:
    return _TOPK_LIB is not None


def is_native_router_avx2_available() -> bool:
    return _ROUTER_LIB is not None


def is_native_cuda_topk_available() -> bool:
    return _CUDA_TOPK_LIB is not None


def get_kernel_capabilities() -> Dict[str, object]:
    return {
        "os": platform.system(),
        "machine": platform.machine(),
        "column_kernel": _KERNEL_LIB is not None,
        "tree_kernel": _TREE_LIB is not None,
        "topk_kernel": _TOPK_LIB is not None,
        "ngram_router_kernel": _ROUTER_LIB is not None,
        "cuda_topk_kernel": _CUDA_TOPK_LIB is not None,
        "unified_libsweep": _UNIFIED_LIB is not None,
    }


class NativeNgramRouter:
    """Thread-safe, per-instance native n-gram router with pure-Python fallback."""

    def __init__(self):
        self._handle = None
        self._py_table: Dict[Tuple[int, int], int] = {}
        if _ROUTER_LIB is not None and hasattr(_ROUTER_LIB, "sweep_ngram_create"):
            self._handle = _ROUTER_LIB.sweep_ngram_create()

    def seed(self, tokens: List[int]) -> None:
        if len(tokens) < 3:
            return
        if self._handle:
            arr = (ctypes.c_int32 * len(tokens))(*tokens)
            _ROUTER_LIB.sweep_ngram_seed(self._handle, arr, len(tokens))
        else:
            for i in range(len(tokens) - 2):
                self._py_table[(tokens[i], tokens[i + 1])] = tokens[i + 2]

    def insert(self, t_prev: int, t_curr: int, t_target: int) -> None:
        if self._handle:
            _ROUTER_LIB.sweep_ngram_insert(self._handle, t_prev, t_curr, t_target)
        else:
            self._py_table[(t_prev, t_curr)] = t_target

    def query(self, t_prev: int, t_curr: int) -> int:
        if self._handle:
            return int(_ROUTER_LIB.sweep_ngram_query(self._handle, t_prev, t_curr))
        return self._py_table.get((t_prev, t_curr), -1)

    def reset(self) -> None:
        if self._handle:
            _ROUTER_LIB.sweep_ngram_reset(self._handle)
        else:
            self._py_table.clear()

    def close(self) -> None:
        if self._handle and _ROUTER_LIB is not None:
            _ROUTER_LIB.sweep_ngram_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


def init_ngram_router_avx2():
    if _ROUTER_LIB is not None:
        _ROUTER_LIB.synaptic_ngram_router_init()


def seed_ngram_router_avx2(tokens: list):
    if _ROUTER_LIB is not None and len(tokens) >= 3:
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        _ROUTER_LIB.synaptic_ngram_router_seed(arr, len(tokens))


def insert_ngram_router_avx2(t_prev: int, t_curr: int, t_next: int):
    if _ROUTER_LIB is not None:
        _ROUTER_LIB.synaptic_ngram_router_insert(t_prev, t_curr, t_next)


def query_ngram_router_avx2(t_prev: int, t_curr: int) -> int:
    if _ROUTER_LIB is not None:
        return _ROUTER_LIB.synaptic_ngram_router_query(t_prev, t_curr)
    return -1


def compute_column_potentials_avx2(
    x: np.ndarray,
    W_centroids: np.ndarray,
    b_resting: np.ndarray,
    v_threshold: float = 0.0,
) -> np.ndarray:
    assert x.dtype == np.float32 and W_centroids.dtype == np.float32
    num_columns, D = W_centroids.shape

    if _KERNEL_LIB is not None:
        out = np.zeros(num_columns, dtype=np.float32)
        _KERNEL_LIB.synaptic_column_avx2_forward(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W_centroids.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_resting.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            D,
            num_columns,
            ctypes.c_float(v_threshold),
        )
        return out
    dot = np.dot(W_centroids, x) + b_resting
    return np.where(dot >= v_threshold, dot, 0.0).astype(np.float32)


def evaluate_speculative_tree_avx2(
    node_latents: np.ndarray,
    branch_weights: np.ndarray,
    branch_biases: np.ndarray,
    parent_indices: np.ndarray,
    prob_threshold: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    assert node_latents.dtype == np.float32 and branch_weights.dtype == np.float32
    num_nodes, D = node_latents.shape
    parent_indices = parent_indices.astype(np.int32)
    branch_biases = branch_biases.astype(np.float32)

    out_scores = np.zeros(num_nodes, dtype=np.float32)
    out_selected = np.full(4, -1, dtype=np.int32)
    out_mask = np.zeros((4, 4), dtype=np.float32)
    out_num_sel = ctypes.c_int(0)

    if _TREE_LIB is not None:
        _TREE_LIB.synaptic_tree_avx2_forward(
            node_latents.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            branch_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            branch_biases.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            parent_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            num_nodes,
            D,
            ctypes.c_float(prob_threshold),
            out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_selected.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_num_sel),
        )
        return out_scores, out_selected, out_mask, out_num_sel.value

    logits = np.sum(node_latents * branch_weights, axis=-1) + branch_biases
    scores = np.zeros(num_nodes, dtype=np.float32)
    scores[0] = 1.0

    for i in range(1, num_nodes):
        P = int(parent_indices[i])
        if P < 0 or scores[P] <= 0.0:
            scores[i] = 0.0
            continue
        siblings = [k for k in range(1, num_nodes) if parent_indices[k] == P]
        if len(siblings) > 1:
            sib_logits = logits[siblings]
            max_z = np.max(sib_logits)
            exp_z = np.exp(sib_logits - max_z)
            p_i = exp_z[siblings.index(i)] / np.sum(exp_z)
        else:
            p_i = 1.0 / (1.0 + np.exp(-logits[i]))
        scores[i] = scores[P] * p_i

    scores = np.where(scores >= prob_threshold, scores, 0.0).astype(np.float32)
    for i in range(1, num_nodes):
        P = int(parent_indices[i])
        if P >= 0 and scores[P] == 0.0:
            scores[i] = 0.0

    num_sel = 0
    if scores[0] > 0.0:
        out_selected[0] = 0
        num_sel = 1
    rem = [(k, scores[k]) for k in range(1, num_nodes) if scores[k] > 0.0]
    rem.sort(key=lambda x: x[1], reverse=True)
    for k, _ in rem:
        if num_sel >= 4:
            break
        out_selected[num_sel] = k
        num_sel += 1

    for r in range(num_sel):
        u = out_selected[r]
        for c in range(num_sel):
            v = out_selected[c]
            curr = u
            is_anc = False
            while curr >= 0:
                if curr == v:
                    is_anc = True
                    break
                if curr == 0:
                    break
                curr = parent_indices[curr]
            if is_anc:
                out_mask[r, c] = 1.0

    return scores, out_selected, out_mask, num_sel


def compute_topk_entropy_avx2(
    logits_ptr_or_arr,
    vocab_size: int = 128256,
    k: int = 5
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    k_eff = max(1, min(int(k), int(vocab_size)))
    out_indices = np.zeros(k_eff, dtype=np.int32)
    out_probs = np.zeros(k_eff, dtype=np.float32)
    out_h = ctypes.c_float(0.0)
    out_m = ctypes.c_float(0.0)

    if _TOPK_LIB is not None:
        if isinstance(logits_ptr_or_arr, np.ndarray):
            arr = np.ascontiguousarray(logits_ptr_or_arr, dtype=np.float32)
            p_logits = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        elif isinstance(logits_ptr_or_arr, ctypes.POINTER(ctypes.c_float)):
            p_logits = logits_ptr_or_arr
        else:
            p_logits = ctypes.cast(logits_ptr_or_arr, ctypes.POINTER(ctypes.c_float))

        _TOPK_LIB.synaptic_topk_entropy_avx2(
            p_logits,
            vocab_size,
            k_eff,
            out_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_h),
            ctypes.byref(out_m),
        )
        return out_indices, out_probs, float(out_h.value), float(out_m.value)

    if not isinstance(logits_ptr_or_arr, np.ndarray):
        arr = np.ctypeslib.as_array(logits_ptr_or_arr, shape=(vocab_size,))
    else:
        arr = logits_ptr_or_arr
    if k_eff == vocab_size:
        top_k_idx = np.argsort(-arr)
    else:
        top_k_idx = np.argpartition(arr, -k_eff)[-k_eff:]
        top_k_idx = top_k_idx[np.argsort(-arr[top_k_idx])]
    top_l = arr[top_k_idx]
    shift_l = top_l - np.max(top_l)
    exp_l = np.exp(shift_l)
    probs = exp_l / np.sum(exp_l)
    H = float(-np.sum(probs * np.log2(probs + 1e-12)))
    margin = float(probs[0] - probs[1]) if k_eff > 1 else 1.0
    return top_k_idx.astype(np.int32), probs.astype(np.float32), H, margin
