"""
Unit tests for SubMillisecondPrefixTrie exact search and persistence.
"""

import unittest
import os
import tempfile
from pulli.trie import SubMillisecondPrefixTrie

class TestSubMillisecondPrefixTrie(unittest.TestCase):
    def test_exact_search(self):
        trie = SubMillisecondPrefixTrie()
        trie.insert("vanakkam", "வணக்கம்")
        trie.insert("nandri", "நன்றி")
        
        self.assertEqual(trie.exact_search("vanakkam"), "வணக்கம்")
        self.assertEqual(trie.exact_search("nandri"), "நன்றி")
        self.assertIsNone(trie.exact_search("vana"))
        self.assertIsNone(trie.exact_search("unknown"))

    def test_persistence(self):
        trie = SubMillisecondPrefixTrie()
        trie.insert("namaste", "नमस्ते")
        trie.insert("shukriya", "शुक्रिया")
        
        with tempfile.NamedTemporaryFile(suffix=".bin.gz", delete=False) as tmp:
            tmp_path = tmp.name
            
        try:
            trie.save_binary(tmp_path)
            loaded = SubMillisecondPrefixTrie.load_binary(tmp_path)
            self.assertEqual(loaded.exact_search("namaste"), "नमस्ते")
            self.assertEqual(loaded.exact_search("shukriya"), "शुक्रिया")
            self.assertIsNone(loaded.exact_search("namas"))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

if __name__ == "__main__":
    unittest.main()
