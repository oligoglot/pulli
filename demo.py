#!/usr/bin/env python3
"""
Project Pulli (புள்ளி) — Interactive Live Demo
Demonstrates sub-millisecond edge search for noisy Romanized queries
across South Asian cinema, music, and media.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from pulli.engine import PulliSearchEngine

def run_demo():
    print("=" * 80)
    print(" PROJECT PULLI (புள்ளி) — SUB-MILLISECOND MEDIA SEARCH DEMO")
    print(" High-Speed Phonetic Transliteration & Discovery Engine for Smart TVs")
    print("=" * 80)

    engine = PulliSearchEngine()

    test_queries = [
        ("thambi", "Tamil Movie (Post-Nasal Lenition / Thambi vs Thambi)"),
        ("pandhu", "Tamil Audio (Post-Nasal Dental Stop / Pandhu vs Panthu)"),
        ("padam", "Tamil Cinema (Intervocalic Lenition / Padam vs Patham)"),
        ("chithha", "Tamil Movie (Aspirated / Retroflex Colloquial Spelling)"),
        ("drishyam", "Malayalam Movie (Sanskrit Loan vs Dravidian Phonotactics)"),
        ("manichitrathazhu", "Malayalam Classic (Phonetically Complex Grapheme Cluster)"),
        ("loktak", "Manipuri Film / Music (Tibeto-Burman Tonality / Stop Coda)"),
        ("baahubali", "Telugu Epic (Four-way Stop Voicing / Aspirate)"),
        ("dangal", "Hindi Cinema (Indo-Aryan Post-Nasal)")
    ]

    print("\nExecuting live queries...\n")
    for query, description in test_queries:
        results = engine.search(query, top_k=2)
        print(f"🔍 Query: '{query}' ({description})")
        if not results:
            print("   ❌ No matches found.\n")
            continue

        for r in results:
            item = r.item
            print(f"   ⭐ Match: {item.title_native} ({item.title_english}) [{item.language.upper()} - {item.category.upper()}]")
            print(f"      Matched via: {r.match_type} | Confidence: {r.confidence:.2f} | Latency: {r.latency_ms:.3f} ms")
        print("-" * 80)

if __name__ == "__main__":
    run_demo()
