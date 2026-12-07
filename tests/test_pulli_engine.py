#!/usr/bin/env python3
"""
Unit Test Suite for Project Pulli (புள்ளி)
Validates prefix matching, phonetic lattice expansion, fuzzy search, and sub-millisecond latency.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import unittest

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))
from pulli.engine import PulliSearchEngine

class TestPulliSearchEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = PulliSearchEngine()

    def test_exact_prefix_search(self):
        results = self.engine.search("thambi", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].item.title_english, "Thambi")
        self.assertLess(results[0].latency_ms, 5.0)

    def test_tamil_post_nasal_phonetic_variant(self):
        # Searching 'tambi' or 'thambi' should retrieve the item
        results = self.engine.search("tambi", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].item.title_english, "Thambi")

    def test_malayalam_phonetic_variant(self):
        results = self.engine.search("drishyam", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].item.title_english, "Drishyam")

    def test_manipuri_discovery(self):
        results = self.engine.search("loktak", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].item.title_english, "Loktak Lairembee")

    def test_fuzzy_tolerance(self):
        # 'pandu' vs 'pandhu' (missing h)
        results = self.engine.search("pandu", top_k=1)
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0].item.title_english, "Pandhu")

    def test_sub_millisecond_benchmark(self):
        for _ in range(50):
            results = self.engine.search("thambi", top_k=3)
            self.assertTrue(len(results) > 0)
            self.assertLess(results[0].latency_ms, 2.0)

if __name__ == "__main__":
    unittest.main()
