"""Tests for the C11 SWEEP code-aware wavefront router (src/sweep_router.c)."""

import ctypes
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _find_sweep_lib():
    for p in [
        ROOT / "build" / "bin" / "sweep.dll",
        ROOT / "build" / "bin" / "libsweep.so",
        ROOT / "build" / "bin" / "libsweep.dylib",
        ROOT / "build" / "libsweep.so",
        ROOT / "build" / "Release" / "sweep.dll",
    ]:
        if p.exists():
            return p
    return None


TOK_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32)
PIECE_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
EOG_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_int32)


class _DummyBPE:
    """Deterministic BPE-like tokenizer with (4*d - 1) space tokens and compound identifiers."""

    def __init__(self):
        self.pieces = {
            0: "<eos>",
            1: "class",
            2: " _",
            3: "P",
            4: ":\n",
            5: "   ",        # 3 spaces before " def" -> logical indent 4
            6: " def",
            7: " _",
            8: "m",
            9: "(self):\n",
            10: "       ",    # 7 spaces -> logical indent 8
            11: " if",
            12: " True:\n",
            13: "           ",  # 11 spaces -> logical indent 12
            14: " return",
            15: " 1\n",
            16: "               ",  # 15 spaces -> logical indent 16
            17: " 2\n",
            22: " #",
            23: " a\n",
            24: " b\n",
            25: " c\n",
            26: " d\n",
            27: " LR",
            28: "UCache",
            29: "(",
            30: "capacity",
            31: ")\n",
            32: " self",
            33: ".",
            34: "cache",
            35: " = ",
            36: "OrderedDict",
            37: "()\n",
            38: "    def",
            39: " get",
            40: " key",
            41: " pass",
            42: "\n",
            43: "    return",
            44: " True\n",
            45: "self",
            46: "val",
            47: " ==",
            48: " None:\n",
            49: "from collections import OrderedDict\n",
            50: "    def __init__(self, ",
            51: "```python\n",
            52: "    def put",
            53: "(self, key",
            54: ", value",
            55: "):",
        }
        # Greedy longest-match tokenizer table sorted descending by length
        self._ordered = sorted(((v, k) for k, v in self.pieces.items() if k != 0), key=lambda x: -len(x[0]))
        self.next_id = 100

    def encode(self, text: str):
        out = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for piece, tid in self._ordered:
                if text.startswith(piece, i):
                    out.append(tid)
                    i += len(piece)
                    matched = tid
                    break
            if matched is None:
                ch = text[i]
                tid = None
                for k, v in self.pieces.items():
                    if v == ch:
                        tid = k
                        break
                if tid is None:
                    tid = self.next_id
                    self.next_id += 1
                    self.pieces[tid] = ch
                    self._ordered.append((ch, tid))
                out.append(tid)
                i += 1
        return out


@pytest.fixture
def c_router_lib():
    lib_path = _find_sweep_lib()
    if lib_path is None:
        pytest.skip("Compiled sweep shared library not built yet")
    lib = ctypes.CDLL(str(lib_path))

    lib.sweep_code_bank_create.argtypes = [TOK_CB, PIECE_CB, ctypes.c_void_p]
    lib.sweep_code_bank_create.restype = ctypes.c_void_p
    lib.sweep_code_bank_free.argtypes = [ctypes.c_void_p]
    lib.sweep_code_bank_indent_token.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sweep_code_bank_indent_token.restype = ctypes.c_int32

    lib.sweep_router_create.argtypes = [
        ctypes.c_void_p,
        TOK_CB,
        PIECE_CB,
        EOG_CB,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_char_p,
    ]
    lib.sweep_router_create.restype = ctypes.c_void_p
    lib.sweep_router_free.argtypes = [ctypes.c_void_p]
    lib.sweep_router_observe.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sweep_router_project.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    lib.sweep_router_project.restype = ctypes.c_int32
    lib.sweep_router_project_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_bool,
    ]
    lib.sweep_router_project_ex.restype = ctypes.c_int32
    lib.sweep_router_project.restype = ctypes.c_int32
    return lib


def test_c11_router_bpe_indentation_and_symbol_completion(c_router_lib):
    tok = _DummyBPE()

    @TOK_CB
    def cb_tok(_ud, text_ptr, out_ptr, max_toks):
        ids = tok.encode(text_ptr.decode("utf-8", errors="ignore"))
        n = min(len(ids), max_toks)
        for i in range(n):
            out_ptr[i] = ids[i]
        return n

    @PIECE_CB
    def cb_piece(_ud, tid, buf_ptr, buf_cap):
        s = tok.pieces.get(tid, "").encode("utf-8")
        n = min(len(s), max(0, buf_cap - 1))
        arr = (ctypes.c_char * buf_cap).from_address(buf_ptr)
        if n > 0:
            ctypes.memmove(buf_ptr, s, n)
        arr[n] = b"\x00"
        return n

    @EOG_CB
    def cb_eog(_ud, tid):
        return tid == 0

    bank = c_router_lib.sweep_code_bank_create(cb_tok, cb_piece, None)
    assert bank
    try:
        # BPE (4*d - 1) space token probes must discover token 5 (3 spaces -> logical 4),
        # token 10 (7 spaces -> logical 8), token 13 (11 spaces -> logical 12), token 16 (15 spaces -> logical 16).
        assert c_router_lib.sweep_code_bank_indent_token(bank, 4) == 5
        assert c_router_lib.sweep_code_bank_indent_token(bank, 8) == 10
        assert c_router_lib.sweep_code_bank_indent_token(bank, 12) == 13
        assert c_router_lib.sweep_code_bank_indent_token(bank, 16) == 16

        prompt_str = "Implement class `LRUCache(capacity)` with OrderedDict\n```python\n"
        ptoks = tok.encode(prompt_str)
        arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
        router = c_router_lib.sweep_router_create(
            bank, cb_tok, cb_piece, cb_eog, None, arr, len(ptoks), prompt_str.encode("utf-8")
        )
        assert router
        try:
            # Feed "class" + " LR" -> should propose "UCache" via prompt code signature / symbol trie
            draft = (ctypes.c_int32 * 8)()
            for tid in [1]:  # "class"
                c_router_lib.sweep_router_observe(router, tid)
            dlen = c_router_lib.sweep_router_project(router, 27, draft, 6)  # 27 = " LR"
            assert dlen >= 1
            assert draft[0] == 28  # "UCache"

            # Feed a colon line ending in newline: "class _P:\n" -> next line must project logical indent 4 (token 5)
            for tid in [27, 28, 29, 30, 31]:
                c_router_lib.sweep_router_observe(router, tid)
            for tid in tok.encode("    def get(self):\n")[:-1]:
                c_router_lib.sweep_router_observe(router, tid)
            nl_tok = tok.encode("    def get(self):\n")[-1]
            dlen2 = c_router_lib.sweep_router_project(router, nl_tok, draft, 4)
            assert dlen2 >= 1
            assert draft[0] == 10  # 8-space indent (7 spaces) after "    def get(self):\n"
        finally:
            c_router_lib.sweep_router_free(router)
    finally:
        c_router_lib.sweep_code_bank_free(bank)


def test_c11_router_separated_history_prevents_prose_leakage(c_router_lib):
    tok = _DummyBPE()

    @TOK_CB
    def cb_tok(_ud, text_ptr, out_ptr, max_toks):
        ids = tok.encode(text_ptr.decode("utf-8", errors="ignore"))
        n = min(len(ids), max_toks)
        for i in range(n):
            out_ptr[i] = ids[i]
        return n

    @PIECE_CB
    def cb_piece(_ud, tid, buf_ptr, buf_cap):
        s = tok.pieces.get(tid, "").encode("utf-8")
        n = min(len(s), max(0, buf_cap - 1))
        arr = (ctypes.c_char * buf_cap).from_address(buf_ptr)
        if n > 0:
            ctypes.memmove(buf_ptr, s, n)
        arr[n] = b"\x00"
        return n

    @EOG_CB
    def cb_eog(_ud, tid):
        return tid == 0

    bank = c_router_lib.sweep_code_bank_create(cb_tok, cb_piece, None)
    assert bank
    try:
        # Prompt repeats short prose 2-gram "with" " a" -> must NOT leak when already in code mode!
        prompt_str = "Write a function with a clean return with a helper\n```python\n"
        ptoks = tok.encode(prompt_str)
        arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
        router = c_router_lib.sweep_router_create(
            bank, cb_tok, cb_piece, cb_eog, None, arr, len(ptoks), prompt_str.encode("utf-8")
        )
        assert router
        try:
            with_tok, a_tok = tok.encode("with")[-1], tok.encode(" a")[-1]
            c_router_lib.sweep_router_observe(router, tok.encode("def ")[0])
            draft = (ctypes.c_int32 * 4)()
            dlen = c_router_lib.sweep_router_project(router, with_tok, draft, 4)
            # In code mode, order-2 prompt match ("def", "with") must NOT leak prose glue word " a"
            assert all(draft[i] != a_tok for i in range(dlen))
        finally:
            c_router_lib.sweep_router_free(router)
    finally:
        c_router_lib.sweep_code_bank_free(bank)


def test_c11_router_entity_trie_and_strict_only(c_router_lib):
    tok = _DummyBPE()
    # Add multi-token proper entity pieces and prose collocation pieces
    for piece in [" New", " York", " City", " on", " the", " other", " hand"]:
        if piece not in [p for p, _ in tok._ordered]:
            tid = tok.next_id
            tok.next_id += 1
            tok.pieces[tid] = piece
            tok._ordered.append((piece, tid))
            tok._ordered.sort(key=lambda kv: -len(kv[0]))

    @TOK_CB
    def cb_tok(_ud, text_ptr, out_ptr, max_toks):
        ids = tok.encode(text_ptr.decode("utf-8", errors="ignore"))
        n = min(len(ids), max_toks)
        for i in range(n):
            out_ptr[i] = ids[i]
        return n

    @PIECE_CB
    def cb_piece(_ud, tid, buf_ptr, buf_cap):
        s = tok.pieces.get(tid, "").encode("utf-8")
        n = min(len(s), max(0, buf_cap - 1))
        arr = (ctypes.c_char * buf_cap).from_address(buf_ptr)
        if n > 0:
            ctypes.memmove(buf_ptr, s, n)
        arr[n] = b"\x00"
        return n

    @EOG_CB
    def cb_eog(_ud, tid):
        return tid == 0

    bank = c_router_lib.sweep_code_bank_create(cb_tok, cb_piece, None)
    assert bank
    try:
        prompt_str = "Travel to New York City."
        ptoks = tok.encode(prompt_str)
        arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
        router = c_router_lib.sweep_router_create(
            bank, cb_tok, cb_piece, cb_eog, None, arr, len(ptoks), prompt_str.encode("utf-8")
        )
        assert router
        try:
            new_tok = tok.encode(" New")[-1]
            york_tok = tok.encode(" York")[-1]
            city_tok = tok.encode(" City")[-1]
            draft = (ctypes.c_int32 * 4)()

            # Standard prose mode should project " York City" from entity_trie
            dlen = c_router_lib.sweep_router_project_ex(router, new_tok, draft, 4, False)
            assert dlen >= 2
            assert draft[0] == york_tok
            assert draft[1] == city_tok

            # strict_only=True must skip Tier 6 entity_trie and Tier 8 prose collocations
            dlen_strict = c_router_lib.sweep_router_project_ex(router, new_tok, draft, 4, True)
            assert dlen_strict == 0
        finally:
            c_router_lib.sweep_router_free(router)
    finally:
        c_router_lib.sweep_code_bank_free(bank)


def test_mtp_metadata_detection():
    from sweep.models import get_model_summary, get_mtp_layers

    assert get_mtp_layers({"general.architecture": "qwen35"}) == 0
    assert get_mtp_layers({"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1}) == 1
    summary = get_model_summary({"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 2})
    assert summary["mtp_layers"] == 2
    assert summary["has_mtp"] is True
