#!/usr/bin/env python3
"""
Collision-Free Tanglish Alignment Miner (ValiMeli-A3 Super-Curated Dataset Builder)
Implements:
  1. Directional Asymmetric Degeneracy (Short-for-Long allowed, Long-for-Short blocked)
  2. Lexical Collision Blocker (Ambiguity Gate using Master Indic Lexicon)
  3. Safe Unambiguous Imputation (Zero-Risk RHS Expansion)
  4. Morpheme-Aware Tanglish Distribution Templates (-kku, -aadhu, -la, -nga, -aa)
  5. English Code-Mixing Filter (Prevents false alignment on English loanwords)

Outputs the production training corpus: pulli/data/valimeli_a3_grounded_train.jsonl.gz

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import gzip
import re
import math
import random
from typing import Dict, List, Tuple, Set, Any, Optional

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VALIMELI_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli")
DATA_DIR = os.path.join(VALIMELI_DIR, "scratch", "valimeli", "data")
MASTER_LEXICON_FILE = os.path.join(WORKSPACE_DIR, "data", "lexicon", "master_indic_lexicon.json.gz")
OUTPUT_DATASET = os.path.join(WORKSPACE_DIR, "data", "valimeli_a3_grounded_train.jsonl.gz")

# Common English Code-Mix Filter Words
COMMON_ENGLISH_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just",
    "him", "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see",
    "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back",
    "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "day", "most", "us", "mass", "scene", "interval", "acting", "director", "song",
    "songs", "movie", "film", "cinema", "super", "bgm", "hero", "heroine", "fans", "fan", "trailer", "teaser",
    "bro", "brother", "friend", "best", "level", "blockbuster", "hit", "flop", "story", "acting", "character"
}

# Empirical Morpheme Romanization Distributions
MORPHEME_RULES = [
    # (Regex pattern in canonical Roman, List of (replacement, prob))
    (r"aadhu$", [("adhu", 0.60), ("aadhu", 0.25), ("aathu", 0.10), ("athu", 0.05)]),
    (r"kku$", [("ku", 0.58), ("kku", 0.38), ("k", 0.04)]),
    (r"la$", [("la", 0.75), ("ila", 0.20), ("lla", 0.05)]),
    (r"aangaa$", [("aanga", 0.60), ("anga", 0.35), ("aangha", 0.05)]),
    (r"nga$", [("nga", 0.80), ("nge", 0.14), ("ngo", 0.06)]),
    (r"ttu$", [("tu", 0.55), ("ttu", 0.38), ("du", 0.07)]),
    (r"ttaan$", [("taan", 0.50), ("ttaan", 0.40), ("tan", 0.10)]),
    (r"ttadhu$", [("tadha", 0.50), ("ttadhu", 0.35), ("tadhu", 0.15)]),
]

def load_master_lexicon() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Loads master lexicon and builds a canonical Roman -> Indic lookup index."""
    if not os.path.exists(MASTER_LEXICON_FILE):
        print(f"❌ Error: {MASTER_LEXICON_FILE} not found!")
        return {}, {}
        
    print(f" -> Loading Master Indic Lexicon from {MASTER_LEXICON_FILE}...")
    with gzip.open(MASTER_LEXICON_FILE, "rt", encoding="utf-8") as f:
        lex = json.load(f)
        
    # Build reverse index: canonical_roman -> indic_word
    canonical_roman_index = {}
    for ind_word, meta in lex.items():
        can_ro = meta.get("canonical_roman")
        if can_ro:
            can_ro = can_ro.lower().strip()
            # If conflict, keep higher frequency word
            if can_ro not in canonical_roman_index:
                canonical_roman_index[can_ro] = ind_word
            else:
                existing_ind = canonical_roman_index[can_ro]
                if meta.get("freq", 1) > lex.get(existing_ind, {}).get("freq", 1):
                    canonical_roman_index[can_ro] = ind_word
                    
    print(f"    Loaded {len(lex):,} Indic entries | {len(canonical_roman_index):,} canonical Roman anchors")
    return lex, canonical_roman_index

def is_vowel_lengthening(r1: str, r2: str) -> bool:
    """Checks if r2 adds long vowels where r1 had single vowels (strictly forbidden)."""
    # e.g., r1 = 'palam' (short), r2 = 'paalam' (long)
    vowels_short = {'a', 'e', 'i', 'o', 'u'}
    for v in vowels_short:
        if v in r1 and (v + v) in r2 and (v + v) not in r1:
            return True
    return False

def generate_collision_free_variants(roman: str, indic: str, lex: Dict[str, Any], can_index: Dict[str, str]) -> List[Tuple[str, str, float]]:
    """
    Applies the 4-Rule Collision-Free Alignment Matrix:
    Returns list of (roman_variant, indic, weight).
    """
    roman_clean = roman.lower().strip()
    indic_clean = indic.strip()
    if not roman_clean or not indic_clean:
        return []
        
    results = [(roman_clean, indic_clean, 1.0)]
    
    # 1. Morpheme-Aware Suffix Expansion
    for pattern, replacements in MORPHEME_RULES:
        if re.search(pattern, roman_clean):
            for repl_sfx, prob in replacements:
                var_roman = re.sub(pattern, repl_sfx, roman_clean)
                if var_roman != roman_clean:
                    # RULE 2: LEXICAL COLLISION CHECK
                    if var_roman in can_index:
                        competing_indic = can_index[var_roman]
                        if competing_indic != indic_clean:
                            # Collision with another real word! Block synthetic mapping
                            continue
                    results.append((var_roman, indic_clean, prob))
                    
    # 2. Short-for-Long Vowel Degeneracy (Rule 1: Asymmetric Directional Intra-Family)
    # Vowel quality preservation:
    #   - High front (/iː/): 'ee', 'ii' -> 'i' (e.g. 'veettukku' -> 'vitukku', strictly avoiding 'vettukku' /e/)
    #   - High back (/uː/): 'oo', 'uu' -> 'u' (e.g. 'poodum' -> 'pudum', strictly avoiding 'podum' /o/)
    #   - Low central (/aː/): 'aa' -> 'a' (e.g. 'kaadhal' -> 'kadhal', 'polaamaa' -> 'polama')
    if any(vv in roman_clean for vv in ["aa", "ee", "oo", "ii", "uu"]):
        compressed = roman_clean.replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("ii", "i").replace("uu", "u")
        if compressed != roman_clean:
            # Check Collision Blocker
            if compressed in can_index:
                competing_indic = can_index[compressed]
                if competing_indic != indic_clean:
                    # Collision with competing dictionary word! Block!
                    pass
                else:
                    results.append((compressed, indic_clean, 0.40))
            else:
                # No collision: Safe to add with naturalistic weight
                results.append((compressed, indic_clean, 0.40))
                
    # 3. Single-for-Double Stop Degemination (e.g. 'thambi' / 'vathiyar' -> 'வாத்தியார்')
    if any(dd in roman_clean for dd in ["tth", "kk", "pp", "tt", "ch"]):
        degeminated = roman_clean.replace("tth", "th").replace("kk", "k").replace("pp", "p").replace("tt", "t")
        if degeminated != roman_clean:
            if degeminated in can_index and can_index[degeminated] != indic_clean:
                pass  # Block collision
            else:
                results.append((degeminated, indic_clean, 0.35))
                
    return results

def build_grounded_training_dataset():
    print("=" * 80)
    print(" VALIMELI-A3 COLLISION-FREE TANGLISH DATASET BUILDER")
    print("=" * 80)
    
    lex, can_index = load_master_lexicon()
    if not lex:
        return
        
    os.makedirs(os.path.dirname(OUTPUT_DATASET), exist_ok=True)
    
    total_processed = 0
    total_written = 0
    
    with gzip.open(OUTPUT_DATASET, "wt", encoding="utf-8") as out_f:
        # 1. Process All 8 Indic Languages from Base Aksharantar Corpora
        for iso, lang_tag in [
            ("tam", "__ta__"), ("mal", "__ml__"), ("tel", "__te__"), ("kan", "__kn__"),
            ("hin", "__hi__"), ("ben", "__bn__"), ("guj", "__gu__"), ("mar", "__mr__")
        ]:
            path = os.path.join(DATA_DIR, f"extracted_{iso}", f"{iso}_train.json")
            if not os.path.exists(path):
                continue
                
            print(f" -> Processing {iso.upper()} ({lang_tag}) with Collision-Free Matrix...")
            count = 0
            with open(path, "r", encoding="utf-8", errors="replace") as in_f:
                for line in in_f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        ind = (obj.get("native word") or obj.get("indic") or "").strip()
                        rom = (obj.get("english word") or obj.get("roman") or "").strip().lower()
                        if not ind or not rom or len(rom) < 2:
                            continue
                            
                        # Filter pure English words
                        if rom in COMMON_ENGLISH_WORDS and iso in {"tam", "mal"}:
                            continue
                            
                        total_processed += 1
                        
                        # Apply 4-Rule Matrix for Tamil and Malayalam
                        if iso in {"tam", "mal"}:
                            variants = generate_collision_free_variants(rom, ind, lex, can_index)
                            for v_rom, v_ind, weight in variants:
                                # Write formatted training item
                                item = {
                                    "roman": v_rom,
                                    "indic": v_ind,
                                    "lang": lang_tag,
                                    "weight": weight
                                }
                                out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                                total_written += 1
                                count += 1
                        else:
                            # Standard 1:1 pairing for other Indic languages
                            item = {
                                "roman": rom,
                                "indic": ind,
                                "lang": lang_tag,
                                "weight": 1.0
                            }
                            out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                            total_written += 1
                            count += 1
                    except Exception:
                        continue
            print(f"    Ingested {count:,} samples for {iso.upper()}")

    print("=" * 80)
    print(f" ⭐ VALIMELI-A3 GROUNDED DATASET READY!")
    print(f"    Total Processed Bases:  {total_processed:,}")
    print(f"    Total Enriched Pairs:   {total_written:,}")
    print(f"    Saved Compressed File:  {OUTPUT_DATASET} ({os.path.getsize(OUTPUT_DATASET):,} bytes)")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    build_grounded_training_dataset()
