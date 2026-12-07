"""
Project Pulli (புள்ளி) — Main Search Engine
Integrates Phonetic Lattice Expansion with Sub-Millisecond Prefix Trie
and South Asian Media Knowledge Graph for Zero-Hallucination Search.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from pulli.phonetics import PhoneticLatticeGenerator
from pulli.trie import SubMillisecondPrefixTrie
from pulli.catalogs import MediaCatalog, CatalogItem

@dataclass
class SearchResult:
    item: CatalogItem
    matched_query: str
    match_type: str  # "exact", "phonetic_lattice", "fuzzy_levenshtein"
    confidence: float
    latency_ms: float

class PulliSearchEngine:
    """
    Sub-millisecond South Asian Media Search Engine.
    Combines:
    1. ValiMeli Dravidian & Indo-Aryan stop allophony lattice generator
    2. Zero-allocation Prefix Trie
    3. Multi-language fuzzy Levenshtein index
    """
    def __init__(self):
        self.catalog = MediaCatalog()
        self.trie = SubMillisecondPrefixTrie()
        self.lattice_gen = PhoneticLatticeGenerator()
        self._build_index()

    def _build_index(self):
        start = time.perf_counter()
        for item in self.catalog.get_all_items():
            for key in item.search_keys:
                self.trie.insert(key, item)
        elapsed = (time.perf_counter() - start) * 1000.0
        print(f" -> [Pulli] Indexed {len(self.catalog.get_all_items())} media items in {elapsed:.2f}ms")

    def search(self, query: str, top_k: int = 5, fuzzy_threshold: int = 2) -> List[SearchResult]:
        """
        Sub-millisecond query execution:
        1. Exact prefix matching in Trie (< 0.05ms)
        2. Phonetic allophonic lattice expansion (< 0.10ms)
        3. Constrained fuzzy search fallback (< 0.50ms)
        """
        start_time = time.perf_counter()
        clean_query = query.strip().lower()
        if not clean_query:
            return []

        results: List[SearchResult] = []
        seen_ids = set()

        # Step 1: Direct Prefix Search
        direct_matches = self.trie.prefix_search(clean_query)
        for item in direct_matches:
            if item.id not in seen_ids:
                seen_ids.add(item.id)
                results.append(SearchResult(
                    item=item,
                    matched_query=clean_query,
                    match_type="exact_prefix",
                    confidence=1.0,
                    latency_ms=0.0
                ))
                if len(results) >= top_k:
                    break

        # Step 2: Phonetic Lattice Expansion
        if len(results) < top_k:
            lattice_candidates = self.lattice_gen.generate_allophonic_variants(clean_query)
            for candidate in lattice_candidates:
                if candidate == clean_query:
                    continue
                cand_matches = self.trie.prefix_search(candidate)
                for item in cand_matches:
                    if item.id not in seen_ids:
                        seen_ids.add(item.id)
                        results.append(SearchResult(
                            item=item,
                            matched_query=candidate,
                            match_type="phonetic_lattice",
                            confidence=0.92,
                            latency_ms=0.0
                        ))
                        if len(results) >= top_k:
                            break
                if len(results) >= top_k:
                    break

        # Step 3: Fuzzy Levenshtein Fallback
        if len(results) < top_k and fuzzy_threshold > 0:
            fuzzy_matches = self.trie.fuzzy_search(clean_query, max_distance=fuzzy_threshold)
            for item, dist in fuzzy_matches:
                if item.id not in seen_ids:
                    seen_ids.add(item.id)
                    conf = max(0.5, 1.0 - (dist * 0.2))
                    results.append(SearchResult(
                        item=item,
                        matched_query=clean_query,
                        match_type="fuzzy_levenshtein",
                        confidence=conf,
                        latency_ms=0.0
                    ))
                    if len(results) >= top_k:
                        break

        total_latency = (time.perf_counter() - start_time) * 1000.0
        for r in results:
            r.latency_ms = total_latency

        return results[:top_k]
