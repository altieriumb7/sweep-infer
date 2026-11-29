"""
SWEEP Hardware Discovery & Cross-Backend Loader.

Detects CPU architecture, SIMD ISA features (AVX-512, AVX2, SSE4.2, NEON),
and GPU accelerators (CUDA, ROCm, Vulkan, Metal), and locates llama.cpp/ggml
shared libraries across Windows, Linux, and macOS.
"""

import ctypes
import glob
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


def _detect_cpu_simd(arch: str) -> Dict[str, bool]:
    features = {
        "avx512f": False,
        "avx2": False,
        "fma": False,
        "sse4_2": False,
        "neon": False,
        "arm_crc32": False,
    }
    sys_name = platform.system()
    norm = arch.lower()

    if norm in ("arm64", "aarch64"):
        features["neon"] = True
        if sys_name == "Linux" and os.path.exists("/proc/cpuinfo"):
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read().lower()
                features["arm_crc32"] = "crc32" in txt
            except OSError:
                pass
        elif sys_name == "Darwin":
            features["arm_crc32"] = True
        elif sys_name == "Windows":
            try:
                k32 = ctypes.windll.kernel32
                features["arm_crc32"] = bool(k32.IsProcessorFeaturePresent(31))
            except Exception:
                pass
        return features

    if norm in ("x86_64", "amd64", "x64", "i386", "i686"):
        if sys_name == "Windows":
            try:
                k32 = ctypes.windll.kernel32
                features["sse4_2"] = bool(k32.IsProcessorFeaturePresent(38))
                features["avx2"] = bool(k32.IsProcessorFeaturePresent(40))
                features["avx512f"] = bool(k32.IsProcessorFeaturePresent(41))
                features["fma"] = features["avx2"]
            except Exception:
                pass
        elif sys_name == "Linux" and os.path.exists("/proc/cpuinfo"):
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lower().startswith("flags"):
                            flags = set(line.split(":", 1)[1].strip().split())
                            features["avx512f"] = "avx512f" in flags
                            features["avx2"] = "avx2" in flags
                            features["fma"] = "fma" in flags
                            features["sse4_2"] = "sse4_2" in flags
                            break
            except OSError:
                pass
        elif sys_name == "Darwin":
            try:
                out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.leaf7_features"], text=True, timeout=2)
                flags = set(out.upper().split())
                features["avx2"] = "AVX2" in flags
                features["avx512f"] = "AVX512F" in flags
                features["fma"] = features["avx2"]
                features["sse4_2"] = True
            except Exception:
                pass
    return features


def _has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3)
            if r.returncode == 0 and "GPU" in r.stdout:
                return True
        except Exception:
            pass
    if platform.system() == "Linux" and os.path.exists("/dev/nvidia0"):
        return True
    return False


def _has_rocm_gpu() -> bool:
    if shutil.which("rocminfo") or os.path.exists("/dev/kfd"):
        return True
    return False


def _has_vulkan_runtime() -> bool:
    sys_name = platform.system()
    if sys_name == "Windows":
        return os.path.exists(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll"))
    if sys_name == "Linux":
        return bool(shutil.which("vulkaninfo") or glob.glob("/usr/lib*/libvulkan.so*") or glob.glob("/usr/lib/*-linux-gnu/libvulkan.so*"))
    return False


def detect_hardware() -> Dict[str, Any]:
    """Detects host CPU architecture, SIMD ISA, cores, and GPU accelerators."""
    sys_name = platform.system()
    arch = platform.machine() or "unknown"
    logical_cores = os.cpu_count() or 4
    physical_cores = max(1, logical_cores // 2) if arch.lower() in ("x86_64", "amd64") else logical_cores

    try:
        import psutil
        p_cnt = psutil.cpu_count(logical=False)
        if p_cnt:
            physical_cores = p_cnt
    except ImportError:
        pass

    simd = _detect_cpu_simd(arch)
    cuda_avail = _has_nvidia_gpu()
    rocm_avail = _has_rocm_gpu()
    metal_avail = (sys_name == "Darwin" and arch.lower() in ("arm64", "aarch64"))
    vulkan_avail = _has_vulkan_runtime()

    preferred_backend = "cpu"
    if cuda_avail:
        preferred_backend = "cuda"
    elif metal_avail:
        preferred_backend = "metal"
    elif rocm_avail:
        preferred_backend = "rocm"
    elif vulkan_avail:
        preferred_backend = "vulkan"

    return {
        "os": sys_name,
        "arch": arch,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "simd": simd,
        "accelerators": {
            "cuda": cuda_avail,
            "rocm": rocm_avail,
            "metal": metal_avail,
            "vulkan": vulkan_avail,
        },
        "preferred_backend": preferred_backend,
    }


def _candidate_library_dirs() -> List[str]:
    dirs: List[str] = []
    for env_var in ("SWEEP_LLAMA_DIR", "LLAMA_CPP_DIR"):
        val = os.environ.get(env_var)
        if val:
            dirs.append(val)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    dirs.extend([
        os.path.join(here, "lib"),
        os.path.join(root, "build", "bin"),
        os.path.join(root, "build", "Release"),
        os.path.join(root, "build"),
        os.path.join(root, "lib"),
    ])

    # Check llama-cpp-python package if installed
    spec = importlib.util.find_spec("llama_cpp")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            dirs.append(os.path.join(loc, "lib"))
            dirs.append(loc)

    sys_name = platform.system()
    if sys_name == "Windows":
        local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        dirs.extend([
            os.path.join(local_app, "Programs", "Ollama", "lib", "ollama"),
            r"C:\Program Files\Ollama\lib\ollama",
            r"C:\llama.cpp\build\bin\Release",
            r"C:\llama.cpp\build\bin",
        ])
    elif sys_name == "Darwin":
        dirs.extend([
            "/Applications/Ollama.app/Contents/Resources",
            "/opt/homebrew/lib",
            "/usr/local/lib",
            os.path.expanduser("~/llama.cpp/build/bin"),
        ])
    else:
        dirs.extend([
            "/usr/local/lib/ollama",
            "/usr/lib/ollama",
            "/opt/ollama/lib/ollama",
            "/workspace/llama.cpp/build-cuda/bin",
            "/workspace/llama.cpp/build-cpu/bin",
            "/workspace/llama.cpp/build/bin",
            os.path.expanduser("~/llama.cpp/build/bin"),
            "/usr/local/lib",
            "/usr/lib",
        ])

    for path_var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PATH"):
        raw = os.environ.get(path_var, "")
        for entry in raw.split(os.pathsep):
            if entry:
                dirs.append(entry)

    # Deduplicate preserving order
    seen = set()
    unique: List[str] = []
    for d in dirs:
        norm = os.path.normpath(d)
        if norm not in seen and os.path.isdir(norm):
            seen.add(norm)
            unique.append(norm)
    return unique


def _load_ggml_backends(libggml: ctypes.CDLL, base_dir: str, backend: str, hw: Dict[str, Any]) -> None:
    if not hasattr(libggml, "ggml_backend_load_all_from_path"):
        if hasattr(libggml, "ggml_backend_load_all"):
            libggml.ggml_backend_load_all()
        return

    libggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    libggml.ggml_backend_load_all_from_path(base_dir.encode("utf-8"))

    if backend == "cpu":
        return

    acc = hw["accelerators"]
    subdirs_to_probe: List[str] = []
    if backend in ("cuda", "auto") and (backend == "cuda" or acc["cuda"]):
        subdirs_to_probe.extend(sorted(glob.glob(os.path.join(base_dir, "cuda*")), reverse=True))
    if backend in ("rocm", "auto") and (backend == "rocm" or acc["rocm"]):
        subdirs_to_probe.extend(sorted(glob.glob(os.path.join(base_dir, "rocm*")), reverse=True))
    if backend in ("vulkan", "auto") and (backend == "vulkan" or acc["vulkan"]):
        vk_dir = os.path.join(base_dir, "vulkan")
        if os.path.isdir(vk_dir):
            subdirs_to_probe.append(vk_dir)

    for sub in subdirs_to_probe:
        if os.path.isdir(sub):
            try:
                if hasattr(os, "add_dll_directory") and platform.system() == "Windows":
                    os.add_dll_directory(sub)
                libggml.ggml_backend_load_all_from_path(sub.encode("utf-8"))
            except Exception:
                continue


def find_llama_library(backend: str = "auto") -> Tuple[Optional[ctypes.CDLL], Optional[ctypes.CDLL], Dict[str, Any]]:
    """
    Locates and initializes libllama and libggml across OSes and GPU backends.
    Returns (libllama, libggml, backend_info).
    """
    hw = detect_hardware()
    backend = (backend or "auto").lower()

    # Allow explicit shared library path override
    explicit = os.environ.get("SWEEP_LLAMA_LIB") or os.environ.get("LLAMA_CPP_LIB")
    search_files: List[Tuple[str, str]] = []
    if explicit and os.path.isfile(explicit):
        search_files.append((os.path.dirname(explicit), explicit))

    lib_names = ["libllama.so", "llama.dll", "libllama.dll", "libllama.dylib"]
    ggml_names = ["libggml.so", "ggml.dll", "libggml.dll", "libggml.dylib"]

    for d in _candidate_library_dirs():
        for l_name in lib_names:
            p_llama = os.path.join(d, l_name)
            if os.path.isfile(p_llama):
                search_files.append((d, p_llama))
                break

    for d, p_llama in search_files:
        try:
            if hasattr(os, "add_dll_directory") and platform.system() == "Windows":
                os.add_dll_directory(d)

            libggml = None
            for g_name in ggml_names:
                p_ggml = os.path.join(d, g_name)
                if os.path.isfile(p_ggml):
                    libggml = ctypes.CDLL(p_ggml)
                    _load_ggml_backends(libggml, d, backend, hw)
                    break

            libllama = ctypes.CDLL(p_llama)
            if hasattr(libllama, "llama_backend_init"):
                libllama.llama_backend_init()

            dev_count = 1
            if libggml is not None and hasattr(libggml, "ggml_backend_dev_count"):
                libggml.ggml_backend_dev_count.restype = ctypes.c_size_t
                dev_count = int(libggml.ggml_backend_dev_count())

            info = {
                "library_path": p_llama,
                "library_dir": d,
                "backend_requested": backend,
                "ggml_device_count": dev_count,
                "gpu_available": dev_count > 1 or hw["accelerators"]["metal"],
                "hardware": hw,
            }
            return libllama, libggml, info
        except Exception:
            continue

    return None, None, {"hardware": hw, "backend_requested": backend, "error": "libllama not found"}
