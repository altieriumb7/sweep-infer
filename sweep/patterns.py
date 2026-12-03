"""
SWEEP Code-Pattern, AST-Lite Indentation & Multi-Order Suffix Speculation Router.

Zero-VRAM, model-agnostic speculative router combining:
1. Separated Prompt vs. Generated History Suffix Matching (L=16 -> 2) with
   whitespace-boundary guard (prevents cross-line order-2 mispredictions).
2. Clean Prompt Code-Signature Extractor (extracts function/method signatures,
   class declarations, and identifiers in real code context).
3. Live Compound-Symbol Trie (`_LiveSymbolTrie`) with strict uniqueness guard
   for instant multi-token identifier & dotted-member completion (`LRUCache`,
   `merge_intervals`, `starts_with`, `.move_to_end`, `._find_node`).
4. BPE-Aware Stateful Indentation & Bracket Tracker (probes the target model's
   tokenizer once at load to handle GPT2/Qwen/Llama (4*d - 1) vs (4*d) spaces).
5. Context-Tokenized Multi-Language Code Idiom Trie & Structural Skip-1 Templates.
"""

import math
import re
from typing import Callable, Dict, List, Optional, Set, Tuple


# Clean, self-contained, general-purpose coding idioms (zero task-specific overfitting).
_CODE_IDIOMS = [
    "from collections import OrderedDict\n",
    "from collections import defaultdict\n",
    "from collections import deque\n",
    "from collections import Counter\n",
    "from typing import Any, Dict, List, Optional, Set, Tuple\n",
    "from dataclasses import dataclass\n",
    "import numpy as np\n",
    "import json\n",
    "import math\n",
    "import heapq\n",
    "    def __init__(self, ",
    "    def __repr__(self) -> str:\n",
    "    def __len__(self) -> int:\n",
    "    for i in range(",
    "    for idx, val in enumerate(",
    "    while left <= right:\n        mid = (left + right) // 2\n",
    "        if val is None:\n            return None\n",
    "        if val is not None:\n",
    "        if isinstance(",
    "    with open(path, \"r\", encoding=\"utf-8\") as f:\n",
    "    try:\n",
    "    except Exception as e:\n",
    "        raise ValueError(",
    "if __name__ == \"__main__\":\n",
    "    return True\n",
    "    return False\n",
    "    return None\n",
    "    return []\n",
    "    return -1\n",
    "    return 0\n",
    "#include <iostream>\n#include <vector>\n",
    "int main(int argc, char** argv) {\n    return 0;\n}\n",
    "console.log(",
    "SELECT ",
    " FROM ",
    " WHERE ",
]

# Universal natural-language collocations & structural prose/dialogue frames (zero task-specific overfitting).
_PROSE_COLLOCATIONS = [
    ".\n\n",
    ":\n\n",
    "?\n\n",
    "!\n\n",
    "in the middle of the ",
    "for the first time in ",
    "at the edge of the ",
    "at the end of the ",
    "on the other hand, ",
    "at the same time, ",
    "in front of the ",
    "out of the ",
    "one of the most ",
    "as a result of ",
    "in order to ",
    "as well as ",
    "such as ",
    "for example, ",
    "in other words, ",
    "however, ",
    "therefore, ",
    "furthermore, ",
    "moreover, ",
    "nevertheless, ",
    "could not help but ",
    "had never seen ",
    "there was no ",
    "there was a ",
    "it was a ",
    "it was as if ",
    "as soon as ",
    "more than ever",
    "without a word",
    "for a moment, ",
    "I don't know ",
    "I don't think ",
    "you don't have to ",
    "what do you mean",
    "nel mezzo del ",
    "per la prima volta ",
    "allo stesso tempo, ",
    "d'altra parte, ",
    "in altre parole, ",
    "tuttavia, ",
    "inoltre, ",
    "per esempio, ",
]

_INDENT_PROBE_SPACE_PREFIX = (
    "class _P:\n"
    "    def _m(self):\n"
    "        if True:\n"
    "            return 1\n"
    "                return 2\n"
)

_INDENT_PROBE_EXACT = (
    "class _P:\n"
    "    # a\n"
    "        # b\n"
    "            # c\n"
    "                # d\n"
)

_GLUE_WORDS = {
    "with", "and", "or", "plus", "using", "followed", "by", "the", "a", "an",
    "to", "of", "for", "that", "which", "returns", "computes", "write", "clean",
}

_DEDENT_STARTERS = ("return", "break", "continue", "raise", "pass")
_IDENT_PIECE_RE = re.compile(r"^[ .]?[A-Za-z_][A-Za-z0-9_]*$")


def _extract_prompt_code_spans(prompt_text: str) -> List[str]:
    """Extracts clean code signatures, fenced blocks, and identifiers from prompt prose."""
    spans: List[str] = []
    seen: Set[str] = set()

    def _add(s: str) -> None:
        if s and s.strip() and s not in seen:
            seen.add(s)
            spans.append(s)

    for m in re.finditer(r"```(?:\w+)?\n([\s\S]*?)```", prompt_text):
        _add(m.group(1).strip())

    clean = re.sub(r"<\|[^|>]+\|>", "\n", prompt_text)
    clean = re.sub(r"</?think>", "\n", clean)

    for m in re.finditer(r"`([^`\n]{2,120})`", clean):
        _add(m.group(1).strip())

    sig_pat = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*\([^()\n]{0,120}\)(?:\s*->\s*[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?(?:\s*\|\s*[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?)*)?)"
    )
    for m in sig_pat.finditer(clean):
        sig = m.group(1).strip()
        if "self" in sig:
            _add("    def " + sig + ":")
        else:
            _add("def " + sig + ":")
        _add(" " + sig + ":")
        _add(" " + sig)
        _add(sig)

    for m in re.finditer(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)", clean):
        cname = m.group(1)
        _add("class " + cname + ":")
        _add(" " + cname + "(")

    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b", clean):
        sym = m.group(1)
        _add(" " + sym)
        _add(sym)

    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|[A-Z][A-Za-z0-9]*[a-z0-9]+[A-Z][A-Za-z0-9]+)\b",
        clean,
    ):
        sym = m.group(1)
        _add(" " + sym)
        _add(sym)

    return spans


def _extract_schema_spans(schema_obj, _depth: int = 0) -> List[str]:
    """Extracts high-confidence JSON keys, enums, and tool-call scaffolding from schemas/tools."""
    if schema_obj is None or _depth > 6:
        return []
    spans: List[str] = []
    seen: Set[str] = set()

    def _add(s: str) -> None:
        if s and s not in seen:
            seen.add(s)
            spans.append(s)

    if isinstance(schema_obj, list):
        for item in schema_obj:
            for sp in _extract_schema_spans(item, _depth + 1):
                _add(sp)
        return spans

    if not isinstance(schema_obj, dict):
        return spans

    # OpenAI tool wrapper: {"type": "function", "function": {"name": ..., "parameters": ...}}
    if "tools" in schema_obj and isinstance(schema_obj["tools"], list):
        _add('{"name": "')
        _add('", "arguments": {')
        for tool in schema_obj["tools"]:
            if isinstance(tool, dict):
                fn = tool.get("function", tool)
                if isinstance(fn, dict):
                    tname = fn.get("name")
                    if isinstance(tname, str) and tname:
                        _add(f'{{"name": "{tname}", "arguments": {{')
                        _add(f'"{tname}"')
                    for sp in _extract_schema_spans(fn.get("parameters"), _depth + 1):
                        _add(sp)

    if "response_format" in schema_obj and isinstance(schema_obj["response_format"], dict):
        rf = schema_obj["response_format"]
        js = rf.get("json_schema")
        if isinstance(js, dict):
            for sp in _extract_schema_spans(js.get("schema", js), _depth + 1):
                _add(sp)

    props = schema_obj.get("properties")
    if isinstance(props, dict):
        keys = list(props.keys())
        for idx, k in enumerate(keys):
            if not isinstance(k, str) or not k:
                continue
            spec = props[k] if isinstance(props[k], dict) else {}
            ptype = spec.get("type")
            _add(f'"{k}": ')
            if idx == 0:
                _add(f'{{"{k}": ')
            else:
                _add(f', "{k}": ')
            if ptype == "string":
                _add(f'"{k}": "')
            elif ptype == "array":
                _add(f'"{k}": [')
            elif ptype == "object":
                _add(f'"{k}": {{')
            enum_vals = spec.get("enum")
            if isinstance(enum_vals, list):
                for ev in enum_vals[:16]:
                    if isinstance(ev, str) and ev:
                        _add(f'"{k}": "{ev}"')
            for sp in _extract_schema_spans(spec, _depth + 1):
                _add(sp)

    for sub_k in ("items", "schema", "parameters", "$defs", "definitions"):
        sub_v = schema_obj.get(sub_k)
        if isinstance(sub_v, (dict, list)):
            for sp in _extract_schema_spans(sub_v, _depth + 1):
                _add(sp)

    if "$defs" in schema_obj or "definitions" in schema_obj:
        defs = schema_obj.get("$defs") or schema_obj.get("definitions")
        if isinstance(defs, dict):
            for v in defs.values():
                for sp in _extract_schema_spans(v, _depth + 1):
                    _add(sp)

    return spans


class AdaptiveKController:
    """
    Online EMA acceptance-rate controller tuning effective draft horizon K
    to maximize net speedup and avoid verification waste on noisy turns.
    """

    def __init__(self, max_k: int, warmup_sweeps: int = 2, ema_decay: float = 0.85, hybrid_gpu: bool = False):
        self.max_draft = max(0, int(max_k) - 1)
        self.warmup_sweeps = max(0, int(warmup_sweeps))
        self.ema_decay = float(ema_decay)
        self.hybrid_gpu = bool(hybrid_gpu)
        self.sweeps = 0
        self.alpha_ema = 0.50

    def current_budget(self) -> int:
        if self.max_draft <= 0:
            return 0
        if self.sweeps < self.warmup_sweeps:
            return self.max_draft
        if self.hybrid_gpu:
            if self.alpha_ema < 0.32:
                return 1
            if self.alpha_ema < 0.50:
                return min(self.max_draft, 2)
            if self.alpha_ema < 0.70:
                return min(self.max_draft, 3)
            return self.max_draft
        if self.alpha_ema < 0.20:
            return 1
        if self.alpha_ema < 0.40:
            return min(self.max_draft, 2)
        if self.alpha_ema < 0.65:
            return min(self.max_draft, 3)
        return self.max_draft

    def observe_sweep(self, proposed: int, accepted: int) -> None:
        self.sweeps += 1
        if proposed > 0:
            ratio = accepted / float(proposed)
            self.alpha_ema = self.ema_decay * self.alpha_ema + (1.0 - self.ema_decay) * ratio


class EntropyTrajectoryController:
    """
    Tracks temporal entropy derivative (dH = H_t - H_{t-1}) and confirmed-token
    surprisal loss (-log2 p) to anticipate converging vs. diverging regimes.
    """

    def __init__(self, ema_decay: float = 0.70):
        self.ema_decay = float(ema_decay)
        self.prev_h: Optional[float] = None
        self.dh_ema: float = 0.0
        self.loss_ema: float = 0.5
        self.steps: int = 0

    def observe(self, entropy_bits: float, token_prob: Optional[float] = None) -> None:
        h = float(entropy_bits)
        if self.prev_h is not None:
            dh = h - self.prev_h
            self.dh_ema = self.ema_decay * self.dh_ema + (1.0 - self.ema_decay) * dh
        self.prev_h = h
        if token_prob is not None and token_prob > 0.0:
            surprisal = -math.log2(max(float(token_prob), 1e-12))
            self.loss_ema = self.ema_decay * self.loss_ema + (1.0 - self.ema_decay) * surprisal
        self.steps += 1

    def gate_adjustments(
        self,
        base_h_thr: float,
        base_mod_cap: float,
        base_budget: int,
    ) -> Tuple[float, float, int]:
        """Returns (effective_h_thr, effective_mod_cap, adjusted_budget)."""
        if self.steps < 2 or base_budget <= 0:
            return base_h_thr, base_mod_cap, base_budget

        # Converging regime (entropy dropping + low surprisal): open earlier
        if self.dh_ema < -0.10 and self.loss_ema < 1.20:
            return base_h_thr + 0.25, base_mod_cap + 0.25, base_budget

        # Diverging creative bifurcation (entropy rising + high surprisal): throttle early
        if self.dh_ema > 0.18 or self.loss_ema > 2.20:
            return max(0.35, base_h_thr - 0.15), max(base_h_thr, base_mod_cap - 0.20), min(base_budget, 2)

        return base_h_thr, base_mod_cap, base_budget


class _LiveSymbolTrie:
    """Tracks compound multi-token identifiers/attributes with strict ambiguity guarding."""

    def __init__(self, tok_str_fn: Callable[[int], str]):
        self._tok_str = tok_str_fn
        self._pending: List[int] = []
        self._map1: Dict[int, Optional[Tuple[int, ...]]] = {}
        self._map2: Dict[Tuple[int, int], Optional[Tuple[int, ...]]] = {}

    def _register_chain(self, toks: List[int]) -> None:
        if len(toks) < 2:
            return
        full = "".join(self._tok_str(t) for t in toks)
        bare = full.lstrip(" .")
        if len(bare) < 5:
            return
        t0 = toks[0]
        s0 = self._tok_str(t0).strip()
        cont1 = tuple(toks[1:])
        # Only register 1-token prefix if prefix itself has >=2 non-space chars (e.g. ' LR', '.move', ' merge')
        if len(s0) >= 2:
            if t0 not in self._map1:
                self._map1[t0] = cont1
            elif self._map1[t0] != cont1:
                self._map1[t0] = None  # Ambiguous prefix -> disable

        if len(toks) >= 3:
            k2 = (toks[0], toks[1])
            cont2 = tuple(toks[2:])
            if k2 not in self._map2:
                self._map2[k2] = cont2
            elif self._map2[k2] != cont2:
                self._map2[k2] = None

    def seed_tokens(self, toks: List[int]) -> None:
        """Seeds symbols from clean code spans without corrupting live pending state."""
        saved = self._pending
        self._pending = []
        for t in toks:
            self.observe(int(t))
        self._flush()
        self._pending = saved

    def _flush(self) -> None:
        if len(self._pending) >= 2:
            self._register_chain(self._pending)
        self._pending = []

    def observe(self, tok: int) -> None:
        s = self._tok_str(tok)
        if s and _IDENT_PIECE_RE.fullmatch(s):
            if s[0] in (" ", "."):
                self._flush()
                self._pending = [tok]
            else:
                self._pending.append(tok)
        else:
            self._flush()

    def query(self, seq: List[int]) -> Tuple[int, ...]:
        if len(seq) >= 2:
            hit2 = self._map2.get((seq[-2], seq[-1]))
            if hit2:
                return hit2
        if len(seq) >= 1:
            hit1 = self._map1.get(seq[-1])
            if hit1:
                return hit1
        return ()


class _LiveEntityTrie:
    """Tracks multi-token capitalized entities (e.g. 'Dr. Elena Vance') and hyphenated compounds."""

    def __init__(self, tok_str_fn: Callable[[int], str]):
        self._tok_str = tok_str_fn
        self._pending: List[int] = []
        self._map1: Dict[int, Optional[Tuple[int, ...]]] = {}
        self._map2: Dict[Tuple[int, int], Optional[Tuple[int, ...]]] = {}

    def _register(self, toks: List[int]) -> None:
        if len(toks) < 2 or len(toks) > 6:
            return
        full = "".join(self._tok_str(t) for t in toks).strip()
        if len(full) < 6:
            return
        t0 = toks[0]
        s0 = self._tok_str(t0).strip()
        cont1 = tuple(toks[1:])
        if len(s0) >= 2:
            if t0 not in self._map1:
                self._map1[t0] = cont1
            elif self._map1[t0] != cont1:
                self._map1[t0] = None
        if len(toks) >= 3:
            k2 = (toks[0], toks[1])
            cont2 = tuple(toks[2:])
            if k2 not in self._map2:
                self._map2[k2] = cont2
            elif self._map2[k2] != cont2:
                self._map2[k2] = None

    def _flush(self) -> None:
        if len(self._pending) >= 2:
            self._register(self._pending)
        self._pending = []

    def observe(self, tok: int) -> None:
        s = self._tok_str(tok)
        if not s:
            self._flush()
            return
        st = s.strip()
        if not st or "\n" in s:
            self._flush()
            return
        # Title/Name word or hyphenated segment
        is_cap = st[0].isupper() and any(c.isalpha() for c in st)
        is_hyphen_part = st.startswith("-") or (self._pending and self._tok_str(self._pending[-1]).endswith("-"))
        is_subword = (not s[0].isspace()) and st.isalpha() and bool(self._pending)
        if is_cap or is_hyphen_part or is_subword:
            self._pending.append(tok)
            if len(self._pending) >= 6:
                self._flush()
        else:
            self._flush()

    def seed_tokens(self, toks: List[int]) -> None:
        saved = self._pending
        self._pending = []
        for t in toks:
            self.observe(int(t))
        self._flush()
        self._pending = saved

    def query(self, seq: List[int]) -> Tuple[int, ...]:
        if len(seq) >= 2:
            hit2 = self._map2.get((seq[-2], seq[-1]))
            if hit2:
                return hit2
        if len(seq) >= 1:
            hit1 = self._map1.get(seq[-1])
            if hit1:
                return hit1
        return ()


class CodePatternBank:
    """Model-specific pre-tokenized idiom trie and BPE indentation table."""

    def __init__(
        self,
        tokenize_fn: Callable[[str], List[int]],
        token_to_str_fn: Optional[Callable[[int], str]] = None,
    ):
        self.transitions: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self.prose_transitions: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self.indent_before_space: Dict[int, int] = {}
        self.indent_tokens: Dict[int, int] = {}
        self.nl_indent_merged: Dict[int, int] = {}
        self.newline_tokens: Set[int] = set()
        self._tok_str_cache: Dict[int, str] = {}
        self._tokenize_fn = tokenize_fn
        self._token_to_str_fn = token_to_str_fn
        self._build(tokenize_fn, token_to_str_fn)

    def tok_str(self, tok: int) -> str:
        s = self._tok_str_cache.get(tok)
        if s is not None:
            return s
        if self._token_to_str_fn is not None:
            try:
                s = self._token_to_str_fn(tok)
            except Exception:
                s = ""
        else:
            s = ""
        self._tok_str_cache[tok] = s
        return s

    def _probe_indentation(
        self,
        tokenize_fn: Callable[[str], List[int]],
        token_to_str_fn: Optional[Callable[[int], str]],
    ) -> None:
        for nl in ("\n", "\n\n", "    \n"):
            try:
                t = tokenize_fn(nl)
                if t:
                    self.newline_tokens.add(int(t[-1]))
            except Exception:
                pass

        if token_to_str_fn is not None:
            try:
                toks = tokenize_fn(_INDENT_PROBE_SPACE_PREFIX)
                for i in range(len(toks) - 1):
                    s_cur = self.tok_str(int(toks[i]))
                    s_nxt = self.tok_str(int(toks[i + 1]))
                    if s_cur.endswith("\n") and s_nxt and set(s_nxt) == {" "}:
                        nxt2 = self.tok_str(int(toks[i + 2])) if (i + 2) < len(toks) else ""
                        logical = len(s_nxt) + (1 if nxt2.startswith(" ") else 0)
                        if logical in (4, 8, 12, 16) and logical not in self.indent_before_space:
                            self.indent_before_space[logical] = int(toks[i + 1])
                    elif "\n" in s_cur and s_cur.endswith(" "):
                        after_nl = s_cur.rsplit("\n", 1)[-1]
                        if after_nl and set(after_nl) == {" "}:
                            logical = len(after_nl) + (1 if s_nxt.startswith(" ") else 0)
                            if logical in (4, 8, 12, 16) and logical not in self.nl_indent_merged:
                                self.nl_indent_merged[logical] = int(toks[i])
            except Exception:
                pass

            try:
                toks = tokenize_fn(_INDENT_PROBE_EXACT)
                for i in range(len(toks) - 1):
                    s_cur = self.tok_str(int(toks[i]))
                    s_nxt = self.tok_str(int(toks[i + 1]))
                    if s_cur.endswith("\n") and s_nxt and set(s_nxt) == {" "}:
                        if len(s_nxt) in (4, 8, 12, 16):
                            self.indent_tokens[len(s_nxt)] = int(toks[i + 1])
            except Exception:
                pass

        for spaces in (3, 7, 11, 15):
            logical = spaces + 1
            if logical not in self.indent_before_space:
                try:
                    t = tokenize_fn(" " * spaces)
                    if len(t) == 1:
                        self.indent_before_space[logical] = int(t[0])
                except Exception:
                    pass
        for spaces in (4, 8, 12, 16):
            if spaces not in self.indent_tokens:
                try:
                    t = tokenize_fn(" " * spaces)
                    if len(t) == 1:
                        self.indent_tokens[spaces] = int(t[0])
                except Exception:
                    pass

    def _build(
        self,
        tokenize_fn: Callable[[str], List[int]],
        token_to_str_fn: Optional[Callable[[int], str]],
    ) -> None:
        self._probe_indentation(tokenize_fn, token_to_str_fn)

        freq: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
        for snippet in _CODE_IDIOMS:
            try:
                toks = tokenize_fn(snippet)
            except Exception:
                continue
            if len(toks) < 3:
                continue
            for n in (4, 3, 2):
                for i in range(len(toks) - n):
                    prefix = tuple(int(x) for x in toks[i : i + n])
                    cont_list: List[int] = []
                    for nxt in toks[i + n : i + n + 3]:
                        nxt_i = int(nxt)
                        cont_list.append(nxt_i)
                        if self.tok_str(nxt_i).endswith("\n"):
                            break
                    if not cont_list:
                        continue
                    cont = tuple(cont_list)
                    bucket = freq.setdefault(prefix, {})
                    bucket[cont] = bucket.get(cont, 0) + 1

        for prefix, counts in freq.items():
            if all(self.tok_str(t).strip() in ("", ":", ",", "(", "[", "{") for t in prefix):
                continue
            best_cont, best_cnt = max(counts.items(), key=lambda x: x[1])
            tot = sum(counts.values())
            if len(prefix) >= 3 and (best_cnt / tot) >= 0.80:
                self.transitions[prefix] = best_cont
            elif len(prefix) == 2 and (best_cnt / tot) >= 0.92:
                p_txt = "".join(self.tok_str(t) for t in prefix).strip()
                if len(p_txt) >= 4:
                    self.transitions[prefix] = best_cont

        prose_freq: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
        for snippet in _PROSE_COLLOCATIONS:
            try:
                toks = tokenize_fn(snippet)
            except Exception:
                continue
            if len(toks) < 3:
                continue
            for n in (3, 2):
                for i in range(len(toks) - n):
                    prefix = tuple(int(x) for x in toks[i : i + n])
                    cont = tuple(int(x) for x in toks[i + n : i + n + 2])
                    if not cont:
                        continue
                    bucket = prose_freq.setdefault(prefix, {})
                    bucket[cont] = bucket.get(cont, 0) + 1

        for prefix, counts in prose_freq.items():
            best_cont, best_cnt = max(counts.items(), key=lambda x: x[1])
            tot = sum(counts.values())
            p_txt = "".join(self.tok_str(t) for t in prefix).strip()
            if len(prefix) >= 3 and (best_cnt / tot) >= 0.85 and len(p_txt) >= 5:
                self.prose_transitions[prefix] = best_cont
            elif len(prefix) == 2 and (best_cnt / tot) >= 0.90 and len(p_txt) >= 6:
                self.prose_transitions[prefix] = best_cont

    def query(self, recent: List[int]) -> Tuple[int, ...]:
        for n in (4, 3, 2):
            if len(recent) >= n:
                hit = self.transitions.get(tuple(recent[-n:]))
                if hit:
                    return hit
        return ()

    def query_prose(self, recent: List[int]) -> Tuple[int, ...]:
        for n in (3, 2):
            if len(recent) >= n:
                hit = self.prose_transitions.get(tuple(recent[-n:]))
                if hit:
                    return hit
        return ()

    def build_prompt_code_structures(
        self,
        prompt_text: str,
        symbol_trie: Optional[_LiveSymbolTrie] = None,
        extra_text: str = "",
        structured_schema=None,
    ) -> Dict[Tuple[int, ...], Tuple[int, ...]]:
        """Tokenizes clean prompt/context code signatures and JSON/tool schemas into a transition trie."""
        combined_text = f"{prompt_text}\n{extra_text}" if extra_text else prompt_text
        spans = _extract_prompt_code_spans(combined_text)
        if structured_schema is not None:
            for sp in _extract_schema_spans(structured_schema):
                if sp not in spans:
                    spans.append(sp)
        if not spans:
            return {}
        freq: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
        for sp in spans:
            try:
                toks = self._tokenize_fn(sp)
            except Exception:
                continue
            if symbol_trie is not None and len(toks) >= 2:
                symbol_trie.seed_tokens(toks)
            if len(toks) < 3:
                continue
            for n in (4, 3, 2):
                for i in range(len(toks) - n):
                    prefix = tuple(int(x) for x in toks[i : i + n])
                    cont = tuple(int(x) for x in toks[i + n : i + n + 4])
                    if not cont:
                        continue
                    bucket = freq.setdefault(prefix, {})
                    bucket[cont] = bucket.get(cont, 0) + 1

        out: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        for prefix, counts in freq.items():
            best_cont, best_cnt = max(counts.items(), key=lambda x: x[1])
            tot = sum(counts.values())
            if len(prefix) >= 3 and (best_cnt / tot) >= 0.75:
                out[prefix] = best_cont
            elif len(prefix) == 2 and (best_cnt / tot) >= 0.85:
                out[prefix] = best_cont
        return out


class _CodeStateTracker:
    """Lightweight AST-lite state tracker for indentation depth, brackets, and code mode."""

    def __init__(self, initial_in_code: bool = False):
        self.in_code: bool = initial_in_code
        self.in_think: bool = False
        self.paren_depth: int = 0
        self.cur_line: str = ""
        self.last_code_indent: int = 0
        self.last_ended_colon: bool = False
        self.last_is_dedent: bool = False
        self.tail_text: str = ""

    def update(self, piece: str) -> None:
        if not piece:
            return
        self.tail_text = (self.tail_text + piece)[-64:]
        if "<think>" in self.tail_text:
            self.in_think = True
            self.in_code = False
        if "</think>" in self.tail_text:
            self.in_think = False
            self.tail_text = self.tail_text.split("</think>", 1)[-1]

        if not self.in_think and ("`" in piece or "\n" in piece):
            if "```" in piece:
                if piece.rstrip().endswith("```"):
                    self.in_code = not self.in_code
                else:
                    self.in_code = True
            elif "```" in self.tail_text[-16:]:
                if re.search(r"```[a-zA-Z0-9_+\-]*\n$", self.tail_text):
                    self.in_code = True
                elif self.tail_text.rstrip().endswith("```"):
                    self.in_code = not self.in_code
            elif not self.in_code:
                if re.search(r"(?:^|\n)(?:from |import |def |class |#include )", self.tail_text):
                    self.in_code = True

        for ch in piece:
            if ch in "([{":
                self.paren_depth += 1
            elif ch in ")]}":
                if self.paren_depth > 0:
                    self.paren_depth -= 1

            if ch == "\n":
                stripped = self.cur_line.strip()
                if stripped:
                    lead = len(self.cur_line) - len(self.cur_line.lstrip(" "))
                    if lead > 0 and (lead % 4) == 3:
                        lead += 1
                    self.last_code_indent = lead
                    no_comment = stripped.split("#", 1)[0].rstrip()
                    self.last_ended_colon = no_comment.endswith(":")
                    first_word = no_comment.split("(", 1)[0].split(None, 1)[0] if no_comment else ""
                    self.last_is_dedent = (first_word in _DEDENT_STARTERS) and (not self.last_ended_colon)
                self.cur_line = ""
            else:
                self.cur_line += ch

    def expected_indent_spaces(self) -> int:
        if not self.in_code or self.paren_depth > 0:
            return -1
        if self.last_ended_colon:
            return self.last_code_indent + 4
        if self.last_is_dedent:
            return max(0, self.last_code_indent - 4)
        return self.last_code_indent


class _SuffixIndex:
    """Bounded inverted-index suffix matcher (L = 16 -> 2) + structural skip-1 patterns."""

    MAX_OCC = 32
    MAX_ORDER = 16

    def __init__(self):
        self.tokens: List[int] = []
        self.occ: Dict[int, List[int]] = {}
        self.o1: Dict[int, Dict[int, int]] = {}
        self.skip1_after: Dict[Tuple[int, int, int], Dict[int, int]] = {}
        self.skip1_bridge: Dict[Tuple[int, int, int], Dict[int, int]] = {}

    def append(self, tok: int) -> None:
        tok = int(tok)
        idx = len(self.tokens)
        self.tokens.append(tok)

        bucket = self.occ.get(tok)
        if bucket is None:
            self.occ[tok] = [idx]
        else:
            bucket.append(idx)
            if len(bucket) > self.MAX_OCC:
                del bucket[0]

        if idx >= 1:
            d1 = self.o1.setdefault(self.tokens[idx - 1], {})
            d1[tok] = d1.get(tok, 0) + 1

        if idx >= 4:
            k_after = (self.tokens[idx - 4], self.tokens[idx - 3], self.tokens[idx - 2])
            b1 = self.skip1_after.setdefault(k_after, {})
            b1[tok] = b1.get(tok, 0) + 1

            kb = (self.tokens[idx - 4], self.tokens[idx - 3], self.tokens[idx - 1])
            b2 = self.skip1_bridge.setdefault(kb, {})
            b2[tok] = b2.get(tok, 0) + 1

    def query_suffix(
        self,
        seq: List[int],
        min_order: int = 2,
        min_dominance_o2: float = 0.70,
        tok_str_fn: Optional[Callable[[int], str]] = None,
        forbid_ws_o2: bool = False,
    ) -> Tuple[int, int]:
        """
        Finds the longest suffix match (up to MAX_ORDER) ending at seq[-1].
        Returns (candidate_token, matched_length) or (-1, 0).
        """
        if len(seq) < min_order:
            return -1, 0
        positions = self.occ.get(seq[-1])
        if not positions:
            return -1, 0

        hist = self.tokens
        n_hist = len(hist)
        n_seq = len(seq)

        best_len = 0
        cand_counts_by_len: Dict[int, Dict[int, int]] = {}
        best_recent_by_len: Dict[int, int] = {}

        for pos in positions:
            nxt_idx = pos + 1
            if nxt_idx >= n_hist:
                continue
            max_check = min(self.MAX_ORDER, pos + 1, n_seq)
            L = 1
            while L < max_check and hist[pos - L] == seq[n_seq - 1 - L]:
                L += 1
            if L < min_order:
                continue
            nxt_tok = hist[nxt_idx]
            d = cand_counts_by_len.setdefault(L, {})
            d[nxt_tok] = d.get(nxt_tok, 0) + 1
            best_recent_by_len[L] = nxt_tok
            if L > best_len:
                best_len = L

        if best_len == 0:
            return -1, 0

        for L in range(best_len, min_order - 1, -1):
            d = cand_counts_by_len.get(L)
            if not d:
                continue
            tot = sum(d.values())
            best_tok, best_cnt = max(d.items(), key=lambda x: x[1])
            if L >= 4:
                if (best_cnt / tot) >= 0.50:
                    return best_tok, L
                return best_recent_by_len[L], L
            if L == 3:
                if tot == 1 or (best_cnt / tot) >= 0.65:
                    return best_tok, 3
            if L == 2:
                if forbid_ws_o2 and tok_str_fn is not None:
                    if not tok_str_fn(seq[-2]).strip():
                        continue
                if tot == 1 or (best_cnt / tot) >= min_dominance_o2:
                    return best_tok, 2

        return -1, 0

    def query_order1(self, tok: int, min_count: int = 3, min_ratio: float = 0.80) -> int:
        d = self.o1.get(tok)
        if not d:
            return -1
        tot = sum(d.values())
        best_tok, best_cnt = max(d.items(), key=lambda x: x[1])
        if best_cnt >= min_count and (best_cnt / tot) >= min_ratio:
            return best_tok
        return -1

    def query_skip1(self, seq: List[int], tok_str_fn: Callable[[int], str]) -> int:
        """Queries structural skip-1 wildcard patterns (A, B, *, D) and (A, B, C, *)."""
        n = len(seq)
        if n < 4:
            return -1
        cur_s = tok_str_fn(seq[-1]).strip()
        if not cur_s or cur_s in ("=", "+", "-", "*", "/", "(", "[", "{", ",", ":", "in", "not"):
            return -1

        b = self.skip1_bridge.get((seq[-4], seq[-3], seq[-1]))
        if b:
            tot = sum(b.values())
            best_tok, best_cnt = max(b.items(), key=lambda x: x[1])
            if best_tok != seq[-1] and tot >= 1 and (best_cnt / tot) >= 0.85:
                return best_tok

        a = self.skip1_after.get((seq[-4], seq[-3], seq[-2]))
        if a:
            tot = sum(a.values())
            best_tok, best_cnt = max(a.items(), key=lambda x: x[1])
            opener_s = tok_str_fn(seq[-2]).strip()
            if best_tok != seq[-1] and (tot >= 2 or opener_s.endswith(("(", "["))) and (best_cnt / tot) >= 0.85:
                return best_tok

        return -1


class AdaptiveWavefrontRouter:
    """
    Zero-VRAM speculative router combining:
    - Separated generated vs. prompt suffix indices (prevents prose leakage)
    - Clean prompt code-signature table & live compound-symbol completion
    - BPE-exact AST-lite indentation predictor
    - Multi-language context-tokenized code idiom bank & structural skip-1 templates
    """

    def __init__(
        self,
        prompt_tokens: List[int],
        pattern_bank: Optional[CodePatternBank] = None,
        prompt_text: str = "",
        extra_text: str = "",
        structured_schema=None,
    ):
        self.pattern_bank = pattern_bank
        self.gen_index = _SuffixIndex()
        self.prompt_index = _SuffixIndex()
        self.symbol_trie = _LiveSymbolTrie(self._tok_text)
        self.entity_trie = _LiveEntityTrie(self._tok_text)
        self.prompt_code_table: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self._schema_active: bool = structured_schema is not None

        if not prompt_text and pattern_bank is not None and pattern_bank._token_to_str_fn is not None:
            prompt_text = "".join(pattern_bank.tok_str(int(t)) for t in prompt_tokens)

        initial_in_code = False
        if prompt_text or extra_text or structured_schema is not None:
            tail = prompt_text[-64:] if prompt_text else ""
            if tail.rstrip().endswith("```python") or tail.endswith("```python\n") or tail.endswith("```\n") or tail.endswith("```json\n"):
                initial_in_code = True
            if pattern_bank is not None:
                self.prompt_code_table = pattern_bank.build_prompt_code_structures(
                    prompt_text,
                    symbol_trie=self.symbol_trie,
                    extra_text=extra_text,
                    structured_schema=structured_schema,
                )

        self.code_state = _CodeStateTracker(initial_in_code=initial_in_code)

        self.native = None
        try:
            from synaptic_fold.kernels.native_router import NativeNgramRouter
            self.native = NativeNgramRouter()
            if len(prompt_tokens) >= 3:
                self.native.seed(prompt_tokens)
        except Exception:
            self.native = None

        self.history: List[int] = [int(t) for t in prompt_tokens]
        for tok in self.history:
            self.prompt_index.append(tok)
        self.symbol_trie.seed_tokens(self.history)
        self.entity_trie.seed_tokens(self.history)

    def _tok_text(self, tok: int) -> str:
        if self.pattern_bank is not None:
            return self.pattern_bank.tok_str(tok)
        return ""

    def _is_glue_token(self, tok: int) -> bool:
        s = self._tok_text(tok).strip().lower()
        return s in _GLUE_WORDS

    def observe_confirmed(self, tok: int) -> None:
        """Records a confirmed target-model token into generated history, symbols, and AST state."""
        tok = int(tok)
        if self.native is not None and len(self.gen_index.tokens) >= 2:
            self.native.insert(self.gen_index.tokens[-2], self.gen_index.tokens[-1], tok)
        self.gen_index.append(tok)
        self.history.append(tok)
        self.symbol_trie.observe(tok)
        self.entity_trie.observe(tok)
        piece = self._tok_text(tok)
        if piece:
            self.code_state.update(piece)

    def observe(self, t_prev: Optional[int], t_curr: int, t_next: int) -> None:
        """Backward-compatible single transition observer."""
        if not self.gen_index.tokens or self.gen_index.tokens[-1] != t_curr:
            if t_prev is not None and (not self.gen_index.tokens or self.gen_index.tokens[-1] != t_prev):
                self.observe_confirmed(int(t_prev))
            self.observe_confirmed(int(t_curr))
        self.observe_confirmed(int(t_next))

    def _query_prompt_code_table(self, seq: List[int]) -> Tuple[int, ...]:
        if not self.prompt_code_table:
            return ()
        for n in (4, 3, 2):
            if len(seq) >= n:
                hit = self.prompt_code_table.get(tuple(seq[-n:]))
                if hit:
                    return hit
        return ()

    def project_wavefront(
        self,
        next_token: int,
        max_draft: int,
        is_eog_fn: Callable[[int], bool],
        strict_only: bool = False,
    ) -> List[int]:
        """Projects up to max_draft speculative tokens with confidence-calibrated horizons."""
        if max_draft <= 0:
            return []

        nt = int(next_token)
        nt_piece = self._tok_text(nt)
        sim_state = _CodeStateTracker(initial_in_code=self.code_state.in_code)
        sim_state.in_think = self.code_state.in_think
        sim_state.paren_depth = self.code_state.paren_depth
        sim_state.cur_line = self.code_state.cur_line
        sim_state.last_code_indent = self.code_state.last_code_indent
        sim_state.last_ended_colon = self.code_state.last_ended_colon
        sim_state.last_is_dedent = self.code_state.last_is_dedent
        sim_state.tail_text = self.code_state.tail_text
        if nt_piece:
            sim_state.update(nt_piece)

        sim = self.gen_index.tokens + [nt]
        full_sim = self.history + [nt]
        draft: List[int] = []
        allowed_max = max_draft

        while len(draft) < allowed_max:
            added = False
            at_line_start_in_code = (
                sim_state.in_code
                and self.pattern_bank is not None
                and sim_state.cur_line == ""
                and self._tok_text(sim[-1]).endswith("\n")
            )

            # 1. Long exact suffix in generated history (L >= 4 always wins)
            cand_long, _ = self.gen_index.query_suffix(sim, min_order=4)
            if cand_long >= 0 and not is_eog_fn(cand_long):
                draft.append(cand_long)
                sim.append(cand_long)
                full_sim.append(cand_long)
                p = self._tok_text(cand_long)
                if p:
                    sim_state.update(p)
                continue

            # 2. AST-lite BPE indentation right after newline
            if at_line_start_in_code:
                exp_sp = sim_state.expected_indent_spaces()
                if exp_sp > 0:
                    indent_tok = self.pattern_bank.indent_before_space.get(exp_sp)
                    if indent_tok is not None and not is_eog_fn(indent_tok):
                        draft.append(indent_tok)
                        sim.append(indent_tok)
                        full_sim.append(indent_tok)
                        p = self._tok_text(indent_tok)
                        if p:
                            sim_state.update(p)
                        continue

            # 3. Medium/short exact suffix in generated history (order 3 -> 2, guarded against ws L=2)
            if not strict_only:
                cand, mlen = self.gen_index.query_suffix(
                    sim,
                    min_order=2,
                    tok_str_fn=self._tok_text,
                    forbid_ws_o2=sim_state.in_code,
                )
                if cand >= 0 and not is_eog_fn(cand):
                    if mlen == 2 and len(draft) == 0:
                        allowed_max = min(allowed_max, 3)
                    draft.append(cand)
                    sim.append(cand)
                    full_sim.append(cand)
                    p = self._tok_text(cand)
                    if p:
                        sim_state.update(p)
                    continue

            # 4. Clean prompt code-signature & JSON/tool schema table
            if (sim_state.in_code or self._schema_active) and not sim_state.in_think and self.prompt_code_table:
                cont = self._query_prompt_code_table(full_sim)
                if cont:
                    for pt in cont:
                        if len(draft) >= allowed_max or is_eog_fn(pt):
                            break
                        draft.append(pt)
                        sim.append(pt)
                        full_sim.append(pt)
                        p = self._tok_text(pt)
                        if p:
                            sim_state.update(p)
                        added = True
                    if added:
                        continue

            # 5. Raw prompt suffix lookup (L >= 4 in code mode, L >= 2 outside code mode)
            if not strict_only:
                p_min_order = 4 if sim_state.in_code else 2
                pcand, pmlen = self.prompt_index.query_suffix(full_sim, min_order=p_min_order)
                if pcand >= 0 and not is_eog_fn(pcand):
                    if not (sim_state.in_code and self._is_glue_token(pcand)):
                        if pmlen == 2 and len(draft) == 0:
                            allowed_max = min(allowed_max, 3)
                        draft.append(pcand)
                        sim.append(pcand)
                        full_sim.append(pcand)
                        p = self._tok_text(pcand)
                        if p:
                            sim_state.update(p)
                        continue

            # 6. Unique live compound-symbol & narrative entity completion
            scont = self.symbol_trie.query(sim) or self.entity_trie.query(sim)
            if scont:
                for st in scont:
                    if len(draft) >= allowed_max or is_eog_fn(st):
                        break
                    draft.append(st)
                    sim.append(st)
                    full_sim.append(st)
                    p = self._tok_text(st)
                    if p:
                        sim_state.update(p)
                    added = True
                if added:
                    continue

            # 7. Structural Skip-1 Template Matching (code and recurring dialogue/prose patterns)
            if (not strict_only) and len(sim) >= 4:
                scand = self.gen_index.query_skip1(sim, self._tok_text)
                if scand >= 0 and not is_eog_fn(scand):
                    draft.append(scand)
                    sim.append(scand)
                    full_sim.append(scand)
                    p = self._tok_text(scand)
                    if p:
                        sim_state.update(p)
                    if len(draft) == 1:
                        allowed_max = min(allowed_max, 2)
                    continue

            # 8. Pre-tokenized code idiom / natural-language collocation trie
            if self.pattern_bank is not None and len(draft) < min(allowed_max, 3):
                cont = ()
                if (not strict_only) and sim_state.in_code:
                    cont = self.pattern_bank.query(sim)
                elif (not strict_only) and (not sim_state.in_code):
                    cont = self.pattern_bank.query_prose(sim)
                if cont:
                    for pt in cont:
                        if len(draft) >= min(allowed_max, 3) or is_eog_fn(pt):
                            break
                        draft.append(pt)
                        sim.append(pt)
                        full_sim.append(pt)
                        p = self._tok_text(pt)
                        if p:
                            sim_state.update(p)
                        added = True
                    if added:
                        continue

            # 9. Conservative order-1 fallback ONLY outside code mode
            if (not strict_only) and (not sim_state.in_code) and len(draft) < min(allowed_max, 2):
                o1cand = self.gen_index.query_order1(sim[-1], min_count=2, min_ratio=0.75)
                if o1cand >= 0 and not is_eog_fn(o1cand):
                    draft.append(o1cand)
                    sim.append(o1cand)
                    full_sim.append(o1cand)
                    allowed_max = min(allowed_max, 2)
                    continue

            break

        return draft

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
            self.native = None
