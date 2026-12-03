"""Unit tests for SWEEP BPE-aware code-pattern, AST-lite indentation, and suffix router."""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from sweep.patterns import (
    AdaptiveWavefrontRouter,
    CodePatternBank,
    _CodeStateTracker,
    _SuffixIndex,
    _extract_prompt_code_spans,
)


class _ToyBPETokenizer:
    """Deterministic toy BPE-like tokenizer exhibiting (4*d - 1) space splits."""

    def __init__(self):
        self.vocab = [
            "<unk>", "\n", "   ", "       ", "           ", "    ", "        ",
            " class", " _P", ":", " def", " _m", "(self)", " if", " True",
            " return", " 1", " 2", " #", " a", " b", " c", " d",
            "class", " LR", "UC", "ache", " get", "(", "self", ",", " key",
            " int", ")", " ->", "cache", ".get", "==", " -1", "from",
            " collections", " import", " OrderedDict", "assert", " assert",
        ]
        self.tok2id = {s: i for i, s in enumerate(self.vocab)}

    def tokenize(self, text: str):
        # Greedy longest-match tokenizer preferring space+word merges (like BPE)
        out = []
        i = 0
        while i < len(text):
            # Mimic GPT2/Qwen BPE: if at spaces followed by space+word, leave 1 space for the word
            if text[i] == " ":
                j = i
                while j < len(text) and text[j] == " ":
                    j += 1
                if j < len(text) and (" " + text[j]) in str(self.vocab):
                    # Try matching spaces up to (j - i - 1) if word with leading space exists
                    rest_matches = [w for w in self.vocab if w.startswith(" ") and not w.strip() == "" and text.startswith(w, j - 1)]
                    if rest_matches and (j - i) > 1:
                        sp = " " * (j - i - 1)
                        if sp in self.tok2id:
                            out.append(self.tok2id[sp])
                            i = j - 1
                            continue
            best = None
            for cand in sorted(self.tok2id.keys(), key=len, reverse=True):
                if cand != "<unk>" and text.startswith(cand, i):
                    best = cand
                    break
            if best is not None:
                out.append(self.tok2id[best])
                i += len(best)
            else:
                ch = text[i]
                if ch not in self.tok2id:
                    self.tok2id[ch] = len(self.vocab)
                    self.vocab.append(ch)
                out.append(self.tok2id[ch])
                i += 1
        return out

    def token_to_str(self, tid: int) -> str:
        return self.vocab[tid] if 0 <= tid < len(self.vocab) else ""


class TestCodePatterns(unittest.TestCase):
    def test_extract_prompt_code_spans_ignores_prose(self):
        prompt = (
            "Output only valid Python code. Write a class LRUCache with "
            "__init__(self, capacity: int), get(self, key: int) -> int, "
            "and put(self, key: int, value: int) -> None."
        )
        spans = _extract_prompt_code_spans(prompt)
        joined = "\n".join(spans)
        self.assertIn("get(self, key: int) -> int:", joined)
        self.assertIn("put(self, key: int, value: int) -> None:", joined)
        self.assertIn("LRUCache", joined)
        self.assertNotIn("with __init__", joined)
        self.assertNotIn("and put", joined)

    def test_bpe_indentation_probe_and_tracker(self):
        tok = _ToyBPETokenizer()
        bank = CodePatternBank(tok.tokenize, token_to_str_fn=tok.token_to_str)
        # Logical 4 spaces -> '   ' (3 spaces) before space-prefixed tokens
        self.assertEqual(bank.tok_str(bank.indent_before_space[4]), "   ")
        self.assertEqual(bank.tok_str(bank.indent_before_space[8]), "       ")
        self.assertEqual(bank.tok_str(bank.indent_before_space[12]), "           ")

        st = _CodeStateTracker(initial_in_code=True)
        st.update("class Foo:\n")
        self.assertEqual(st.expected_indent_spaces(), 4)
        st.update("    def bar(self):\n")
        self.assertEqual(st.expected_indent_spaces(), 8)
        st.update("        return 1\n")
        self.assertEqual(st.expected_indent_spaces(), 4)

    def test_think_isolation_and_paren_guard(self):
        st = _CodeStateTracker(initial_in_code=False)
        st.update("<think>\ndef f(x):\n")
        self.assertFalse(st.in_code)
        st.update("</think>\n\n```python\n")
        self.assertTrue(st.in_code)
        st.update("foo(\n")
        self.assertEqual(st.expected_indent_spaces(), -1)
        st.update("x):\n")
        self.assertEqual(st.expected_indent_spaces(), 4)

    def test_suffix_index_and_skip1(self):
        idx = _SuffixIndex()
        tok_map = {10: " assert", 20: " cache", 30: ".get", 40: "(", 101: "1", 102: "2", 50: ")", 60: " =="}
        fn = lambda t: tok_map.get(t, "x")
        # Simulate: assert cache.get(1) == -1 \n assert cache.get(2)
        seq = [10, 20, 30, 40, 101, 50, 60, 70, 10, 20, 30, 40, 102]
        for t in seq[:-1]:
            idx.append(t)
        # At 102, (20, 30, 40, *) should predict 50 via skip1_after
        self.assertEqual(idx.query_skip1(seq, fn), 50)
        # Bridge: (30, 40, *, 50) -> 60
        self.assertEqual(idx.query_skip1(seq + [50], fn), 60)

    def test_router_separates_prompt_prose_from_code(self):
        tok = _ToyBPETokenizer()
        bank = CodePatternBank(tok.tokenize, token_to_str_fn=tok.token_to_str)
        prompt = "Write a class LRUCache with __init__(self) ```python\n"
        ptoks = tok.tokenize(prompt)
        router = AdaptiveWavefrontRouter(ptoks, pattern_bank=bank, prompt_text=prompt)
        # Emit 'class', ' LR', 'UC', 'ache' -> should NOT propose ' with' from prompt prose!
        for s in ("class", " LR", "UC"):
            for tid in tok.tokenize(s):
                router.observe_confirmed(tid)
        ache_id = tok.tokenize("ache")[0]
        draft = router.project_wavefront(ache_id, 4, lambda t: t < 0)
        draft_strs = [tok.token_to_str(t) for t in draft]
        self.assertNotIn(" with", draft_strs)
        router.close()

    def test_live_symbol_trie_completion_and_ambiguity_guard(self):
        from sweep.patterns import _LiveSymbolTrie
        tok = _ToyBPETokenizer()
        trie = _LiveSymbolTrie(tok.token_to_str)
        # Register LRUCache = [' LR', 'UC', 'ache']
        for s in ("class", " LR", "UC", "ache", ":"):
            for tid in tok.tokenize(s):
                trie.observe(tid)
        lr_id = tok.tokenize(" LR")[0]
        self.assertEqual([tok.token_to_str(x) for x in trie.query([lr_id])], ["UC", "ache"])

        # Add conflicting ' LR' + 'Xyz123' (len >= 5) -> ambiguity guard disables 1-token prefix
        for tid in tok.tokenize(" LR"):
            trie.observe(tid)
        for ch in "Xyz123":
            trie.observe(tok.tokenize(ch)[0])
        trie.observe(tok.tokenize(":")[0])
        self.assertEqual(trie.query([lr_id]), ())

    def test_strict_only_filters_noisy_tiers(self):
        tok = _ToyBPETokenizer()
        bank = CodePatternBank(tok.tokenize, token_to_str_fn=tok.token_to_str)
        prompt = "Write a class LRUCache:\n```python\n"
        ptoks = tok.tokenize(prompt)
        router = AdaptiveWavefrontRouter(ptoks, pattern_bank=bank, prompt_text=prompt)
        # Register 'class LRUCache:' in code mode so symbol trie has LR -> UCache
        for s in ("class", " LR", "UC", "ache", ":\n", "    ", "def", " get", "(", "self", ")", ":"):
            for tid in tok.tokenize(s):
                router.observe_confirmed(tid)
        # strict_only=True should still complete live compound symbol ' LR' -> ['UC', 'ache']
        lr_id = tok.tokenize(" LR")[0]
        draft = router.project_wavefront(lr_id, 4, lambda t: t < 0, strict_only=True)
        self.assertEqual([tok.token_to_str(t) for t in draft][:2], ["UC", "ache"])
        router.close()

    def test_entropy_trajectory_controller(self):
        from sweep.patterns import EntropyTrajectoryController
        ctrl = EntropyTrajectoryController()
        # Converging regime: entropy drops from 2.2 -> 1.0 -> 0.4, high prob -> low surprisal
        ctrl.observe(2.2, 0.45)
        ctrl.observe(1.0, 0.75)
        ctrl.observe(0.4, 0.90)
        h_thr, mod_cap, budget = ctrl.gate_adjustments(0.55, 1.00, 5)
        self.assertGreater(h_thr, 0.55)
        self.assertGreater(mod_cap, 1.00)
        self.assertEqual(budget, 5)

        # Diverging creative regime: entropy climbs -> throttles horizon
        ctrl2 = EntropyTrajectoryController()
        ctrl2.observe(0.3, 0.92)
        ctrl2.observe(1.4, 0.35)
        ctrl2.observe(2.6, 0.15)
        h_thr2, mod_cap2, budget2 = ctrl2.gate_adjustments(0.55, 1.00, 5)
        self.assertLess(h_thr2, 0.55)
        self.assertLessEqual(budget2, 2)

    def test_live_entity_trie_narrative_completion(self):
        from sweep.patterns import _LiveEntityTrie
        pieces = {1: "Dr.", 2: " Elena", 3: " Vance", 4: " entered", 5: " the", 6: " room"}
        trie = _LiveEntityTrie(lambda tid: pieces.get(tid, ""))
        trie.seed_tokens([1, 2, 3, 4, 5, 6])
        self.assertEqual(trie.query([1]), (2, 3))
        self.assertEqual(trie.query([1, 2]), (3,))

    def test_prose_collocation_bank(self):
        from sweep.patterns import CodePatternBank
        tok = _ToyBPETokenizer()
        bank = CodePatternBank(tok.tokenize, token_to_str_fn=tok.token_to_str)
        # Ensure prose_transitions populated and query_prose returns tuple
        self.assertIsInstance(bank.prose_transitions, dict)
        self.assertGreater(len(bank.prose_transitions), 0)


if __name__ == "__main__":
    unittest.main()
