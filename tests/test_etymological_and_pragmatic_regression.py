#!/usr/bin/env python3
"""
Comprehensive Regression Test Suite for Project Pulli & ValiMeli
================================================================
Validates:
  1. No regressions on classical benchmark probes (all 8 languages).
  2. Fixed phonological failures (tum -> तुम, not टम; acche/ache -> अच्छे, not अचे).
  3. MorphologicalTransducer clitic decomposition across Indo-Aryan and Dravidian.
  4. Memory footprint envelope (< 3.0 MB compressed).
  5. Sub-millisecond CPU latency guarantees.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import unittest
import time
import gzip
import pickle

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
DEPLOY_DIR = os.path.join(WORKSPACE_DIR, "deploy", "hf_space")

sys.path.insert(0, SRC_DIR)
sys.path.insert(0, DEPLOY_DIR)

from pulli.trie import SubMillisecondPrefixTrie
from pulli.morphology import MorphologicalTransducer

TRIE_FILE = os.path.join(WORKSPACE_DIR, "models", "tier1_core_trie.bin.gz")

class TestEtymologicalAndPragmaticRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 1. Load Tier-1 Production Trie
        cls.assertTrue(cls, os.path.exists(TRIE_FILE), f"Trie file missing: {TRIE_FILE}")
        t0 = time.perf_counter()
        with gzip.open(TRIE_FILE, "rb") as f:
            cls.tries = pickle.load(f)
        cls.trie_load_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Load Morphological Transducer
        cls.morph = MorphologicalTransducer()

    def test_memory_envelope(self):
        """Ensures serialized binary trie remains within edge device memory limits (< 3.0 MB)."""
        file_size_mb = os.path.getsize(TRIE_FILE) / (1024 * 1024)
        self.assertLess(file_size_mb, 3.0, f"Trie binary exceeded memory envelope: {file_size_mb:.2f} MB")
        self.assertLess(self.trie_load_ms, 6000.0, f"Trie load time too slow: {self.trie_load_ms:.2f} ms")

    def test_all_8_languages_present(self):
        """Ensures all 8 Indic languages have active, populated prefix tries."""
        expected_langs = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "gu-IN", "mr-IN", "bn-IN"]
        for lang in expected_langs:
            self.assertIn(lang, self.tries)
            self.assertGreater(self.tries[lang].total_keys, 15000, f"Language {lang} has too few keys")

    def test_hindi_dental_place_of_articulation_no_regression(self):
        """
        Critical regression test: Ensures 2nd-person pronouns and core verbs NEVER
        collapse into English alveolar/retroflex stops (tum -> टम pathology).
        """
        hi_trie = self.tries["hi-IN"]
        
        # Pronouns must resolve to dental stops (त, थ)
        dental_pronoun_tests = [
            ("tum", "तुम"),
            ("tu", "तू"),
            ("tera", "तेरा"),
            ("tere", "तेरे"),
            ("teri", "तेरी"),
            ("mai", "मैं"),
            ("hum", "हम"),
            ("mera", "मेरा"),
            ("dost", "दोस्त"),
            ("dil", "दिल"),
            ("deal", "डील"),
            ("ladki", "लड़की"),
            ("ladka", "लड़का")
        ]
        for rom, expected_indic in dental_pronoun_tests:
            actual = hi_trie.exact_search(rom)
            self.assertEqual(
                actual, expected_indic,
                f"Regression on Hindi core anchor: '{rom}' resolved to '{actual}', expected '{expected_indic}'"
            )
            # Ensure dental stops do NOT collapse to retroflex ट, ठ, ड
            if rom in ("tum", "tu", "tera", "tere", "teri"):
                self.assertFalse(
                    actual.startswith(("ट", "ठ")),
                    f"Phonological violation: '{rom}' incorrectly transliterated with retroflex stop '{actual}'"
                )
            if rom == "dil":
                self.assertFalse(
                    actual.startswith("ड") or actual == "डील",
                    f"Lexical violation: 'dil' incorrectly mapped to CDIAL/loanword retroflex '{actual}' instead of 'दिल'"
                )


    def test_affricate_gemination_preservation(self):
        """Ensures affricate geminates like acche/ache/accha do not collapse to single stop (अचे)."""
        hi_trie = self.tries["hi-IN"]
        geminate_tests = [
            ("acche", "अच्छे"),
            ("ache", "अच्छे"),
            ("accha", "अच्छा"),
            ("acha", "अच्छा"),
            ("saccha", "सच्चा"),
            ("bacche", "बच्चे")
        ]
        for rom, expected_indic in geminate_tests:
            actual = hi_trie.exact_search(rom)
            self.assertEqual(
                actual, expected_indic,
                f"Gemination regression: '{rom}' resolved to '{actual}', expected '{expected_indic}'"
            )

    def test_morphological_transducer_coverage(self):
        """Validates that inflected clitics and case suffixes decompose accurately."""
        morph_tests = [
            ("hi-IN", "tumko", "तुमको"),
            ("hi-IN", "tumne", "तुमने"),
            ("hi-IN", "tumhara", "तुम्हारा"),
            ("hi-IN", "tumhe", "तुम्हें"),
            ("hi-IN", "karta", "करता"),
            ("hi-IN", "karte", "करते"),
            ("hi-IN", "karti", "करती"),
            ("hi-IN", "karna", "करना"),
            ("hi-IN", "dekhkar", " देखकर"),
            ("ta-IN", "varalaam", "வரலாம்"),
            ("ta-IN", "varaadhu", "வராது"),
            ("ta-IN", "varaanga", "வராங்க")
        ]
        for lang, rom, expected_indic in morph_tests:
            actual = self.morph.transduce_token(rom, lang)
            # Compare stripped whitespace
            self.assertEqual(
                actual.strip() if actual else None, expected_indic.strip(),
                f"Morphological regression on [{lang}] '{rom}': got '{actual}', expected '{expected_indic}'"
            )

    def test_sub_microsecond_trie_lookup(self):
        """Ensures average lookup latency is < 15 microseconds per word."""
        hi_trie = self.tries["hi-IN"]
        t0 = time.perf_counter()
        n_queries = 20000
        for _ in range(n_queries):
            _ = hi_trie.exact_search("tum")
            _ = hi_trie.exact_search("zindagi")
            _ = hi_trie.exact_search("kal")
        total_time_us = (time.perf_counter() - t0) * 1_000_000.0
        avg_us = total_time_us / (n_queries * 3)
        self.assertLess(avg_us, 10.0, f"Trie search too slow: {avg_us:.2f} µs")

if __name__ == "__main__":
    unittest.main()
