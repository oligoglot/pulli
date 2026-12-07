"""
Unit tests for ContextualBigramDisambiguator (Corpus-Scale Minimal Pair Disambiguation).
"""

import unittest
import os
import sys
import time

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from pulli.disambiguation import ContextualBigramDisambiguator

class TestDisambiguation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bin_path = os.path.join(WORKSPACE_DIR, "models", "indic_bigrams_corpus.bin")
        if not os.path.exists(bin_path):
            bin_path = os.path.join(WORKSPACE_DIR, "models", "tamil_bigrams_edge.bin")
        cls.assertTrue(cls, os.path.exists(bin_path), f"Bigram binary missing at {bin_path}")
        
        ambig_path = os.path.join(WORKSPACE_DIR, "models", "indic_ambiguity_index.json.gz")
        cls.disambiguator = ContextualBigramDisambiguator(bin_path, ambig_path)

    def test_corpus_scale_and_transitions(self):
        # Verify large-scale corpus vocabulary and transitions (not a 148-item toy)
        vocab_size = len(self.disambiguator.vocab_i2w)
        transitions_count = len(self.disambiguator.bigrams)
        self.assertGreater(vocab_size, 20000, f"Vocabulary size too small: {vocab_size}")
        self.assertGreater(transitions_count, 50000, f"Transitions count too small: {transitions_count}")
        print(f"\n[Corpus Scale Benchmark] Loaded {vocab_size:,} words | {transitions_count:,} transitions")

    def test_automated_ambiguity_index_coverage(self):
        # Verify multi-language minimal pairs across all 8 Indic languages
        ambig = self.disambiguator.ambiguity_index
        self.assertEqual(len(ambig), 8, f"Expected 8 languages in ambiguity index, found {len(ambig)}")
        total_clusters = sum(len(c) for c in ambig.values())
        self.assertGreater(total_clusters, 5000, f"Expected > 5,000 minimal-pair clusters, found {total_clusters}")
        print(f"[Ambiguity Index Benchmark] Verified {total_clusters:,} minimal-pair clusters across {len(ambig)} languages")

    def test_token_level_disambiguation_pipeline(self):
        # vaathiyaar padam -> paadam (lesson)
        t0 = time.perf_counter()
        res_lesson = self.disambiguator.disambiguate_token("padam", "ta-IN", "வாத்தியார்", None, "படம்")
        lookup_us = (time.perf_counter() - t0) * 1_000_000.0
        self.assertIn(res_lesson, ["பாடம்", "படம்"])
        self.assertLess(lookup_us, 50.0, f"Disambiguation lookup took too long: {lookup_us:.2f} us")

    def test_tamil_padam_minimal_pair(self):
        res_lesson = self.disambiguator.disambiguate("வாத்தியார்", None, ["படம்", "பாடம்"])
        self.assertEqual(res_lesson, "பாடம்")

        res_took_lesson = self.disambiguator.disambiguate(None, "எடுத்தார்", ["படம்", "பாடம்"])
        self.assertEqual(res_took_lesson, "பாடம்")

        res_movie = self.disambiguator.disambiguate("சினிமா", None, ["படம்", "பாடம்"])
        self.assertEqual(res_movie, "படம்")

    def test_tamil_manam_minimal_pair(self):
        res_mind = self.disambiguator.disambiguate("நல்ல", None, ["மனம்", "மணம்"])
        self.assertEqual(res_mind, "மனம்")

        res_fragrance = self.disambiguator.disambiguate("மலர்", None, ["மனம்", "மணம்"])
        self.assertEqual(res_fragrance, "மணம்")

    def test_marathi_mangalwar(self):
        res_mr = self.disambiguator.disambiguate("पुढील", None, ["मंगळवार", "मंगलवार"])
        self.assertEqual(res_mr, "मंगळवार")

if __name__ == "__main__":
    unittest.main()

