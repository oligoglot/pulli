#!/usr/bin/env python3
"""
Project Pulli — Lightweight Edge Bigram Prior Builder
Compiles and serialises authentic Indic bigram transitions extracted from open corpora
(Wikimedia Foundation Wikipedia, FIRE 2020 DravidianCodeMix, and IndicCorp)
into an ultra-fast, memory-mapped edge binary table (< 2.5 MB) for real-time disambiguation.

Zero handcoded tuples. Zero manual seeding. 100% corpus-grounded statistics.

Output:
  pulli/models/indic_bigrams_corpus.bin (< 2.5 MB)
  pulli/models/tamil_bigrams_edge.bin (< 2.5 MB)

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from scripts.mine_corpus_bigrams_and_ambiguities import (
    mine_corpus_bigrams,
    mine_ambiguity_index,
    export_compact_binary_bigrams,
    export_ambiguity_index,
    MODELS_DIR
)

def main():
    print("=" * 80)
    print(" PROJECT PULLI — CORPUS-GROUNDED EDGE BIGRAM PRIOR & AMBIGUITY BUILDER")
    print(" Purely Unsupervised • Multi-Corpus Statistical Mining • Sub-2.5MB Edge Binary")
    print("=" * 80 + "\n")
    
    # 1. Mine automated minimal-pair ambiguity index from unigram corpora
    ambig_index = mine_ambiguity_index()
    ambig_out = os.path.join(MODELS_DIR, "indic_ambiguity_index.json.gz")
    export_ambiguity_index(ambig_index, ambig_out)
    
    # 2. Mine authentic bigram transitions from Wikimedia articles & FIRE 2020
    bigrams = mine_corpus_bigrams()
    primary_bin = os.path.join(MODELS_DIR, "indic_bigrams_corpus.bin")
    edge_bin = os.path.join(MODELS_DIR, "tamil_bigrams_edge.bin")
    
    export_compact_binary_bigrams(bigrams, primary_bin)
    export_compact_binary_bigrams(bigrams, edge_bin)
    print("\n -> All edge priors successfully compiled from authentic open corpora.\n")

if __name__ == "__main__":
    main()
