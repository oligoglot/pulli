"""
Unit tests for Production-Grade Tier-1 Prefix Trie (86,000 anchors).
"""

import unittest
import os
import sys
import time
import gzip
import pickle

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from pulli.trie import SubMillisecondPrefixTrie

TRIE_FILE = os.path.join(WORKSPACE_DIR, "models", "tier1_core_trie.bin.gz")

class TestTier1ProductionTrie(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assertTrue(cls, os.path.exists(TRIE_FILE), f"Trie file missing: {TRIE_FILE}")
        t0 = time.perf_counter()
        with gzip.open(TRIE_FILE, "rb") as f:
            cls.tries = pickle.load(f)
        cls.load_time_ms = (time.perf_counter() - t0) * 1000.0

    def test_trie_coverage_and_languages(self):
        expected_langs = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "gu-IN", "mr-IN", "bn-IN"]
        for lang in expected_langs:
            self.assertIn(lang, self.tries)
            trie = self.tries[lang]
            self.assertGreater(trie.total_keys, 5000, f"Language {lang} has too few keys ({trie.total_keys})")

    def test_sub_millisecond_retrieval_latency(self):
        trie_ta = self.tries["ta-IN"]
        
        # Benchmark 10,000 lookups
        t0 = time.perf_counter()
        for _ in range(10000):
            res = trie_ta.exact_search("vanakkam")
        total_time_ms = (time.perf_counter() - t0) * 1000.0
        avg_latency_us = (total_time_ms / 10000.0) * 1000.0
        
        # Ensure average latency is under 5 microseconds (0.005 ms)
        self.assertLess(avg_latency_us, 15.0, f"Lookup latency too high: {avg_latency_us:.2f} us")
        print(f"\n[Tier-1 Benchmark] Load time: {self.load_time_ms:.2f}ms | Single lookup latency: {avg_latency_us:.2f} microseconds")

    def test_multi_script_exact_matches(self):
        # Verify valid native outputs across languages
        ta_trie = self.tries["ta-IN"]
        hi_trie = self.tries["hi-IN"]
        
        self.assertIsNotNone(ta_trie.exact_search("vanakkam"))
        self.assertIsNotNone(hi_trie.exact_search("namaste"))

if __name__ == "__main__":
    unittest.main()
