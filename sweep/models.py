"""
SWEEP Universal Model Resolver, GGUF Metadata Inspector, & Chat Formatter.

Supports Llama (2/3/4), Qwen (2/2.5/3/MoE), Mistral/Mixtral, Gemma (1/2/3),
Phi (2/3/4), DeepSeek (V2/V3/R1), Command-R, Falcon, Yi, Granite, OLMo, etc.
"""

import ctypes
import json
import os
import struct
from typing import Any, Dict, List, Optional, Set, Tuple

# GGUF scalar types
_GGUF_TYPE_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

_GGUF_READ_KEYS = {
    "general.architecture",
    "general.name",
    "general.size_label",
    "general.file_type",
    "tokenizer.chat_template",
    "tokenizer.ggml.model",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
}


_RECURRENT_OR_HYBRID_ARCHS = {
    "qwen35",
    "qwen35moe",
    "mamba",
    "mamba2",
    "rwkv6",
    "rwkv6qwen2",
    "rwkv7",
    "jamba",
    "lfm2",
    "granitehybrid",
    "nemotron_h",
    "plamo2",
    "kimi_linear",
}


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    if n > 1024 * 1024:
        raise ValueError("GGUF string exceeds 1MB safety bound")
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_val(f, vtype: int) -> None:
    if vtype in _GGUF_TYPE_SIZES:
        f.seek(_GGUF_TYPE_SIZES[vtype], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_TYPE_SIZES:
            f.seek(count * _GGUF_TYPE_SIZES[elem_type], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(f, elem_type)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_gguf_scalar_or_str(f, vtype: int) -> Any:
    if vtype == 0: return struct.unpack("<B", f.read(1))[0]
    if vtype == 1: return struct.unpack("<b", f.read(1))[0]
    if vtype == 2: return struct.unpack("<H", f.read(2))[0]
    if vtype == 3: return struct.unpack("<h", f.read(2))[0]
    if vtype == 4: return struct.unpack("<I", f.read(4))[0]
    if vtype == 5: return struct.unpack("<i", f.read(4))[0]
    if vtype == 6: return struct.unpack("<f", f.read(4))[0]
    if vtype == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == 8: return _read_gguf_str(f)
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    _skip_gguf_val(f, vtype)
    return None


def read_gguf_metadata(model_path: str) -> Dict[str, Any]:
    """Reads lightweight GGUF header metadata without loading model weights."""
    meta: Dict[str, Any] = {}
    if not os.path.isfile(model_path):
        return meta
    try:
        meta["file_size_bytes"] = os.path.getsize(model_path)
        with open(model_path, "rb") as f:
            if f.read(4) != b"GGUF":
                return meta
            version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            meta["gguf_version"] = version
            for _ in range(min(kv_count, 4096)):
                key = _read_gguf_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                is_wanted = (
                    key in _GGUF_READ_KEYS
                    or key.endswith(".context_length")
                    or key.endswith(".embedding_length")
                    or key.endswith(".block_count")
                    or key.endswith(".expert_count")
                    or ".ssm." in key
                    or "full_attention_interval" in key
                )
                if is_wanted and vtype != 9:
                    meta[key] = _read_gguf_scalar_or_str(f, vtype)
                else:
                    _skip_gguf_val(f, vtype)
    except Exception:
        pass
    return meta


def resolve_model_path(model_spec: str) -> Tuple[str, Dict[str, Any]]:
    """
    Resolves either a GGUF file path or an Ollama model tag (e.g. 'llama3:latest',
    'qwen2.5:14b') to an actual GGUF file path on disk.
    """
    if os.path.isfile(model_spec):
        return os.path.abspath(model_spec), {"source": "file", "display_name": os.path.basename(model_spec)}

    # Try Ollama manifests directory
    ollama_root = os.environ.get("OLLAMA_MODELS") or os.path.join(os.path.expanduser("~"), ".ollama", "models")
    manifests_base = os.path.join(ollama_root, "manifests", "registry.ollama.ai")
    if os.path.isdir(manifests_base):
        name_part, tag_part = (model_spec.split(":", 1) + ["latest"])[:2]
        if "/" in name_part:
            ns, repo = name_part.split("/", 1)
        else:
            ns, repo = "library", name_part
        manifest_file = os.path.join(manifests_base, ns, repo, tag_part)
        if os.path.isfile(manifest_file):
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                for layer in manifest.get("layers", []):
                    if layer.get("mediaType") == "application/vnd.ollama.image.model":
                        digest = layer["digest"].replace(":", "-")
                        blob_path = os.path.join(ollama_root, "blobs", digest)
                        if os.path.isfile(blob_path):
                            return blob_path, {
                                "source": "ollama",
                                "display_name": f"{name_part}:{tag_part}",
                                "size": layer.get("size", 0),
                            }
            except Exception:
                pass

    return os.path.abspath(model_spec), {"source": "path", "display_name": os.path.basename(model_spec)}


def is_recurrent_or_hybrid(meta: Dict[str, Any]) -> bool:
    """Returns True for hybrid DeltaNet/SSM/Mamba/RWKV models where partial KV rollback may not apply."""
    arch = str(meta.get("general.architecture", "")).lower()
    if arch in _RECURRENT_OR_HYBRID_ARCHS:
        return True
    return any(
        ".ssm." in k or "full_attention_interval" in k
        for k in meta.keys()
    )


def get_mtp_layers(meta: Dict[str, Any]) -> int:
    """Returns the number of Multi-Token Prediction (MTP / nextn) layers in GGUF metadata, or 0."""
    arch = str(meta.get("general.architecture", "llama")).lower()
    val = (
        meta.get(f"{arch}.nextn_predict_layers")
        or meta.get("nextn_predict_layers")
        or meta.get(f"{arch}.mtp_layers")
        or 0
    )
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return 0


def get_model_summary(meta: Dict[str, Any], display_name: str = "") -> Dict[str, Any]:
    arch = str(meta.get("general.architecture", "llama")).lower()
    ctx_train = meta.get(f"{arch}.context_length") or meta.get("llama.context_length") or 4096
    n_layers = meta.get(f"{arch}.block_count") or 0
    n_experts = meta.get(f"{arch}.expert_count") or 0
    mtp_layers = get_mtp_layers(meta)
    return {
        "name": display_name or meta.get("general.name") or "sweep-model",
        "architecture": arch,
        "size_label": meta.get("general.size_label", ""),
        "file_size_bytes": meta.get("file_size_bytes", 0),
        "context_length_train": int(ctx_train),
        "n_layers": int(n_layers),
        "is_moe": int(n_experts) > 0,
        "n_experts": int(n_experts),
        "is_hybrid_recurrent": is_recurrent_or_hybrid(meta),
        "mtp_layers": mtp_layers,
        "has_mtp": mtp_layers > 0,
        "has_chat_template": bool(meta.get("tokenizer.chat_template")),
    }


def detect_template_family(meta: Dict[str, Any]) -> str:
    """Identifies chat template family from GGUF chat_template and architecture."""
    tmpl = str(meta.get("tokenizer.chat_template", ""))
    arch = str(meta.get("general.architecture", "")).lower()

    if "<|start_header_id|>" in tmpl or arch in ("llama4",):
        return "llama3"
    if "<|im_start|>" in tmpl or arch.startswith("qwen") or arch in ("yi", "internlm2", "smollm"):
        return "chatml"
    if "<start_of_turn>" in tmpl or arch.startswith("gemma"):
        return "gemma"
    if "[INST]" in tmpl or arch in ("mistral", "mixtral"):
        return "mistral"
    if "<|user|>" in tmpl or "<|end|>" in tmpl or arch.startswith("phi"):
        return "phi3"
    if "<｜User｜>" in tmpl or "<｜begin▁of▁sentence｜>" in tmpl or "deepseek" in arch:
        return "deepseek"
    if "<|START_OF_TURN_TOKEN|>" in tmpl or "command" in arch:
        return "command-r"
    if "llama" in arch:
        # Check if Llama-3 vocab size (>= 128000) vs Llama-2
        if meta.get("tokenizer.ggml.eos_token_id") in (128001, 128009):
            return "llama3"
        return "mistral"
    return "chatml"


class _LlamaChatMessage(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p),
    ]


def apply_native_llama_chat_template(
    libllama: ctypes.CDLL,
    model: ctypes.c_void_p,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True,
) -> Optional[str]:
    """Attempts to format messages using llama.cpp's native llama_chat_apply_template."""
    if not libllama or not model or not hasattr(libllama, "llama_chat_apply_template"):
        return None
    try:
        tmpl_ptr = None
        if hasattr(libllama, "llama_model_chat_template"):
            libllama.llama_model_chat_template.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            libllama.llama_model_chat_template.restype = ctypes.c_char_p
            tmpl_ptr = libllama.llama_model_chat_template(model, None)
        if not tmpl_ptr:
            return None

        libllama.llama_chat_apply_template.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_LlamaChatMessage),
            ctypes.c_size_t,
            ctypes.c_bool,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        libllama.llama_chat_apply_template.restype = ctypes.c_int32

        arr = (_LlamaChatMessage * len(messages))()
        for i, m in enumerate(messages):
            arr[i].role = m.get("role", "user").encode("utf-8")
            arr[i].content = m.get("content", "").encode("utf-8")

        buf_size = sum(len(m.get("content", "")) for m in messages) * 2 + 1024
        buf = ctypes.create_string_buffer(buf_size)
        needed = libllama.llama_chat_apply_template(tmpl_ptr, arr, len(messages), add_generation_prompt, buf, buf_size)
        if needed < 0:
            return None
        if needed >= buf_size:
            buf = ctypes.create_string_buffer(needed + 16)
            needed = libllama.llama_chat_apply_template(tmpl_ptr, arr, len(messages), add_generation_prompt, buf, needed + 16)
        if needed > 0:
            return buf.raw[:needed].decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


def format_chat_messages(
    messages: List[Dict[str, str]],
    meta: Optional[Dict[str, Any]] = None,
    libllama: Optional[ctypes.CDLL] = None,
    model: Optional[ctypes.c_void_p] = None,
) -> str:
    """Formats OpenAI/Ollama chat messages for any supported LLM architecture."""
    if libllama is not None and model is not None:
        native = apply_native_llama_chat_template(libllama, model, messages, True)
        if native:
            return native

    family = detect_template_family(meta or {})
    if family == "llama3":
        out = "<|begin_of_text|>"
        for m in messages:
            out += f"<|start_header_id|>{m.get('role', 'user')}<|end_header_id|>\n\n{m.get('content', '')}<|eot_id|>"
        return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"

    if family == "chatml":
        out = ""
        for m in messages:
            out += f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n"
        return out + "<|im_start|>assistant\n"

    if family == "gemma":
        out = ""
        sys_prefix = ""
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                sys_prefix += content + "\n\n"
                continue
            g_role = "model" if role == "assistant" else "user"
            if g_role == "user" and sys_prefix:
                content = sys_prefix + content
                sys_prefix = ""
            out += f"<start_of_turn>{g_role}\n{content}<end_of_turn>\n"
        return out + "<start_of_turn>model\n"

    if family == "phi3":
        out = ""
        for m in messages:
            out += f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}<|end|>\n"
        return out + "<|assistant|>\n"

    if family == "mistral":
        sys_prompt = ""
        out = ""
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                sys_prompt = content + "\n\n"
            elif role == "user":
                out += f"[INST] {sys_prompt}{content} [/INST]"
                sys_prompt = ""
            elif role == "assistant":
                out += f" {content}</s>"
        return out

    if family == "deepseek":
        out = ""
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                out += content + "\n\n"
            elif role == "user":
                out += f"User: {content}\n\n"
            elif role == "assistant":
                out += f"Assistant: {content}<｜end▁of▁sentence｜>"
        return out + "Assistant:"

    if family == "command-r":
        out = ""
        for m in messages:
            role = m.get("role", "user").upper()
            tok = "CHATBOT" if role == "ASSISTANT" else role
            out += f"<|START_OF_TURN_TOKEN|><|{tok}_TOKEN|>{m.get('content', '')}<|END_OF_TURN_TOKEN|>"
        return out + "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"

    # Generic fallback
    return "\n".join(f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in messages) + "\nAssistant:"


def get_stop_strings(meta: Optional[Dict[str, Any]] = None) -> List[str]:
    """Returns canonical stop strings for the detected template family."""
    family = detect_template_family(meta or {})
    mapping = {
        "llama3": ["<|eot_id|>", "<|end_of_text|>"],
        "chatml": ["<|im_end|>", "<|endoftext|>"],
        "gemma": ["<end_of_turn>", "<eos>"],
        "phi3": ["<|end|>", "<|endoftext|>"],
        "mistral": ["</s>"],
        "deepseek": ["<｜end▁of▁sentence｜>", "<|EOT|>"],
        "command-r": ["<|END_OF_TURN_TOKEN|>"],
    }
    return mapping.get(family, ["</s>", "<|endoftext|>"])


def collect_eog_tokens(libllama: Optional[ctypes.CDLL], vocab: Optional[ctypes.c_void_p], meta: Dict[str, Any]) -> Set[int]:
    """Collects end-of-generation token IDs dynamically from libllama + GGUF metadata."""
    eog: Set[int] = set()
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        val = meta.get(key)
        if isinstance(val, int) and val >= 0:
            eog.add(val)

    if libllama and vocab:
        for fn in ("llama_vocab_eos", "llama_vocab_eot"):
            if hasattr(libllama, fn):
                try:
                    t = int(getattr(libllama, fn)(vocab))
                    if t >= 0:
                        eog.add(t)
                except Exception:
                    pass
    if not eog:
        eog.update({1, 2, 128001, 128008, 128009, 151643, 151644, 151645})
    return eog
