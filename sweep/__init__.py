"""
SWEEP: Single-pass Wavefront Entropy-gated Execution Pipeline
Universal Cross-Architecture Inference Engine for LLMs (GGUF).

Author: Umberto Altieri
License: MIT
"""

__version__ = "2.1.0"
__author__ = "Umberto Altieri"

from .engine import SweepEngine
from .hardware import detect_hardware, find_llama_library
from .models import (
    detect_template_family,
    format_chat_messages,
    get_model_summary,
    read_gguf_metadata,
    resolve_model_path,
)

__all__ = [
    "SweepEngine",
    "detect_hardware",
    "find_llama_library",
    "resolve_model_path",
    "read_gguf_metadata",
    "get_model_summary",
    "detect_template_family",
    "format_chat_messages",
    "__version__",
    "__author__",
]
