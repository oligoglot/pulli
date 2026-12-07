"""
Pulli (புள்ளி) — Sub-millisecond Entity-Grounded Transliteration & Search Engine
for South Asian Cinema, Music, and Media Discovery on Smart TVs & Edge Devices.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

from pulli.engine import PulliSearchEngine, SearchResult
from pulli.pipeline import (
    PulliProductionEngine,
    get_engine,
    transliterate,
    transliterate_with_candidates,
)
from pulli.phonetics import PhoneticLatticeGenerator
from pulli.trie import SubMillisecondPrefixTrie
from pulli.catalogs import MediaCatalog, CatalogItem
from pulli.morphology import MorphologicalTransducer
from pulli.disambiguation import ContextualBigramDisambiguator
from pulli.phonotactics import SussmanYipPhonotacticEngine, PhonologicalStratum

__version__ = "0.2.0"
__all__ = [
    "PulliProductionEngine",
    "get_engine",
    "transliterate",
    "transliterate_with_candidates",
    "PulliSearchEngine",
    "SearchResult",
    "PhoneticLatticeGenerator",
    "SubMillisecondPrefixTrie",
    "MediaCatalog",
    "CatalogItem",
    "MorphologicalTransducer",
    "ContextualBigramDisambiguator",
    "SussmanYipPhonotacticEngine",
    "PhonologicalStratum",
]


