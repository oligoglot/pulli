#!/usr/bin/env python3
"""
Comprehensive Classical Etymological Miner for Project Pulli & ValiMeli
========================================================================
Mines Sir Ralph Lilley Turner's Comparative Dictionary of the Indo-Aryan
Languages (CDIAL) and Burrow & Emeneau's Dravidian Etymological Dictionary (DEDR)
from data/jambu/forms.csv.gz across all 8 target languages:
  1. Hindi (hi-IN) - CDIAL 'H'
  2. Bengali (bn-IN) - CDIAL 'B'
  3. Gujarati (gu-IN) - CDIAL 'G'
  4. Marathi (mr-IN) - CDIAL 'M'
  5. Tamil (ta-IN) - DEDR 'Tamil'
  6. Malayalam (ml-IN) - DEDR 'Malayalam'
  7. Telugu (te-IN) - DEDR 'Telugu'
  8. Kannada (kn-IN) - DEDR 'Kannada'

Integrates a Multipath Phonotactic Romanisation Generator to anticipate real-world
colloquial keystrokes (vowel length, nasalisation, place of articulation, gemination).

Outputs:
  - data/lexicon/etymological_anchors_all_languages.json.gz
  - data/lexicon/etymological_stem_lexicon.json.gz (for Morphological Transducer)

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import re
import csv
import gzip
import json
import itertools
from collections import defaultdict
from typing import List, Dict, Tuple, Set, Any

from aksharamukha import transliterate as akshara_xlit

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
JAMBU_FILE = os.path.join(DATA_DIR, "jambu", "forms.csv.gz")
LEXICON_DIR = os.path.join(DATA_DIR, "lexicon")
OUTPUT_ANCHORS_FILE = os.path.join(LEXICON_DIR, "etymological_anchors_all_languages.json.gz")
OUTPUT_STEMS_FILE = os.path.join(LEXICON_DIR, "etymological_stem_lexicon.json.gz")

LANG_SPEC = {
    "hi-IN": {"source": "cdial", "id": "H", "script": "Devanagari", "family": "IA"},
    "bn-IN": {"source": "cdial", "id": "B", "script": "Bengali", "family": "IA"},
    "gu-IN": {"source": "cdial", "id": "G", "script": "Gujarati", "family": "IA"},
    "mr-IN": {"source": "cdial", "id": "M", "script": "Devanagari", "family": "IA"},
    "ta-IN": {"source": "dedr", "id": "Tamil", "script": "Tamil", "family": "Dr"},
    "ml-IN": {"source": "dedr", "id": "Malayalam", "script": "Malayalam", "family": "Dr"},
    "te-IN": {"source": "dedr", "id": "Telugu", "script": "Telugu", "family": "Dr"},
    "kn-IN": {"source": "dedr", "id": "Kannada", "script": "Kannada", "family": "Dr"},
}

def clean_cdial_form(s: str) -> str:
    """Cleans scholarly CDIAL notation for transliteration."""
    s = s.split()[0].split(",")[0].strip()
    # Normalize superscripts and symbols
    s = s.replace("ʰ", "h").replace("ʱ", "h").replace("·", "").replace("°", "")
    s = re.sub(r"[\(\)\[\]\?,;0-9\*\-]", "", s)
    s = s.replace("~n", "m̐").replace("~m", "m̐").replace("̃", "m̐")
    return s

def clean_dedr_form(s: str) -> str:
    """Cleans scholarly DEDR notation for transliteration."""
    s = s.split()[0].split(",")[0].strip()
    s = re.sub(r"[\(\)\[\]\?,;0-9\*\-]", "", s)
    return s

def generate_multipath_romanisations(academic_form: str, family: str) -> Set[str]:
    """
    Anticipates human colloquial Romanisations from scholarly IAST/ISO forms.
    Expands vowel lengths, nasalisation, stop voicing, and geminates.
    """
    s = academic_form.lower().strip()
    if not s or len(s) > 25:
        return set()

    # Base segments
    # 1. Normalize long vowels
    replacements = []
    
    # Pre-clean diacritics into candidate slots
    # Mapping table: (pattern, list of human variants)
    rules = [
        # Vowels
        (r"ā̃|ā[m̐ṃ]", ["aan", "an", "aam"]),
        (r"ī̃|ī[m̐ṃ]", ["een", "in", "eem"]),
        (r"ū̃|ū[m̐ṃ]", ["oon", "un", "oom"]),
        (r"[m̐ṃ̃]", ["n", "m"]),
        (r"ā", ["aa", "a"]),
        (r"ī", ["ee", "i"]),
        (r"ū", ["oo", "u"]),
        (r"ē", ["e", "ee"]),
        (r"ō", ["o", "oo"]),
        (r"ai", ["ai", "ay"]),
        (r"au", ["au", "av"]),
        (r"ṛ", ["ri", "ru"]),
        
        # Consonants - Dental vs Retroflex
        (r"ṭh", ["th", "t"]),
        (r"ṭ", ["t", "tt"]),
        (r"th", ["th", "t"]),
        (r"ḍh", ["dh", "d"]),
        (r"ḍ", ["d", "dd"]),
        (r"dh", ["dh", "d"]),
        
        # Affricates & Sibilants
        (r"cch", ["cch", "chh", "ch"]),
        (r"ch", ["chh", "ch"]),
        (r"c", ["ch", "c"]),
        (r"jh", ["jh", "j"]),
        (r"ś", ["sh", "s"]),
        (r"ṣ", ["sh", "s"]),
        (r"s", ["s", "sh"]),
        
        # Dravidian Specials
        (r"ḻ", ["zh", "z", "l"]),
        (r"ḷ", ["l", "ll"]),
        (r"ṟ", ["r", "rr"]),
        (r"ṉ", ["n"]),
        (r"ṅ", ["ng", "n"]),
        (r"ñ", ["ny", "gn", "n"]),
    ]

    # Quick heuristic expansion: apply top common forms to avoid combinatorial explosion
    # Generate canonical plain roman (1-to-1 baseline)
    plain_base = s
    for pat, rep in [
        ("ā", "aa"), ("ī", "ee"), ("ū", "oo"), ("ē", "e"), ("ō", "o"),
        ("̃", "n"), ("m̐", "n"), ("ṃ", "n"), ("ṭ", "t"), ("ḍ", "d"),
        ("ś", "sh"), ("ṣ", "sh"), ("ḻ", "zh"), ("ḷ", "l"), ("ṟ", "r"),
        ("ṉ", "n"), ("ṅ", "ng"), ("ñ", "n"), ("ṛ", "ri")
    ]:
        plain_base = plain_base.replace(pat, rep)
    plain_base = re.sub(r"[^a-z]", "", plain_base)

    variants = {plain_base}

    # Generate collapsed single-vowel version (e.g. raat -> rat, paani -> pani)
    collapsed_vowels = s
    for pat, rep in [
        ("ā", "a"), ("ī", "i"), ("ū", "u"), ("ē", "e"), ("ō", "o"),
        ("̃", "n"), ("m̐", "n"), ("ṃ", "n"), ("ṭ", "t"), ("ḍ", "d"),
        ("ś", "sh"), ("ṣ", "sh"), ("ḻ", "zh"), ("ḷ", "l"), ("ṟ", "r"),
        ("ṉ", "n"), ("ṅ", "n"), ("ñ", "n"), ("ṛ", "ri")
    ]:
        collapsed_vowels = collapsed_vowels.replace(pat, rep)
    collapsed_vowels = re.sub(r"[^a-z]", "", collapsed_vowels)
    if collapsed_vowels:
        variants.add(collapsed_vowels)

    # Dental stop 'th' variation (e.g. tum -> thum, tera -> thera, katha -> kata)
    if plain_base.startswith("t") and not plain_base.startswith("th"):
        variants.add("th" + plain_base[1:])
    elif plain_base.startswith("th"):
        variants.add("t" + plain_base[2:])

    # Nasal variation for nasalised roots (e.g. daant -> dant, chaand -> chand)
    if "aan" in plain_base:
        variants.add(plain_base.replace("aan", "an"))
    if "an" in plain_base:
        variants.add(plain_base.replace("an", "aan"))

    # Affricate variation (e.g. achha -> acha, accha)
    if "chh" in plain_base:
        variants.add(plain_base.replace("chh", "ch"))
        variants.add(plain_base.replace("chh", "cch"))
    elif "ch" in plain_base and "cch" not in plain_base:
        variants.add(plain_base.replace("ch", "cch"))
        variants.add(plain_base.replace("ch", "chh"))

    # Dravidian zh -> l variation (e.g. vazhi -> vali, thamizh -> tamil)
    if "zh" in plain_base:
        variants.add(plain_base.replace("zh", "l"))

    # Clean and filter
    clean_vars = set()
    for v in variants:
        v_clean = re.sub(r"[^a-z]", "", v).strip()
        if len(v_clean) >= 2 and len(v_clean) <= 30:
            clean_vars.add(v_clean)

    return clean_vars

def mine_etymological_lexicons():
    print("=" * 80)
    print(" PROJECT PULLI & VALIMELI — CLASSICAL ETYMOLOGICAL MINER")
    print(" Processing CDIAL (Indo-Aryan) and DEDR (Dravidian) from JAMBU")
    print("=" * 80)

    if not os.path.exists(JAMBU_FILE):
        print(f"❌ Error: {JAMBU_FILE} not found!")
        return

    os.makedirs(LEXICON_DIR, exist_ok=True)

    records_by_lang = defaultdict(list)
    stem_inventory = defaultdict(dict)

    print("\n -> Ingesting records from JAMBU...")
    with gzip.open(JAMBU_FILE, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = row.get("Source", "").strip().lower()
            lang_id = row.get("Language_ID", "").strip()
            form_raw = row.get("Form", "").strip()
            gloss = row.get("Gloss", "").strip()
            cog_id = row.get("Cognateset", "").strip()

            if not form_raw:
                continue

            for lang_code, spec in LANG_SPEC.items():
                if spec["source"] in src and lang_id == spec["id"]:
                    records_by_lang[lang_code].append({
                        "raw_form": form_raw,
                        "gloss": gloss,
                        "cog_id": cog_id
                    })

    print(f"\n -> Ingestion complete across all 8 target languages:")
    for lang_code, records in sorted(records_by_lang.items()):
        print(f"    • {lang_code}: {len(records):,} raw records ({LANG_SPEC[lang_code]['source'].upper()})")

    # Transliteration and Multipath Romanisation
    print("\n -> Performing high-precision phonological transliteration & multi-path Roman expansion...")
    
    anchors_by_lang = defaultdict(dict)
    total_anchors = 0
    total_stems = 0

    for lang_code, records in records_by_lang.items():
        spec = LANG_SPEC[lang_code]
        tgt_script = spec["script"]
        family = spec["family"]
        is_ia = (family == "IA")

        for r in records:
            form_raw = r["raw_form"]
            clean_form = clean_cdial_form(form_raw) if is_ia else clean_dedr_form(form_raw)
            if not clean_form or len(clean_form) > 30:
                continue

            # Academic Transliteration via Aksharamukha
            src_scheme = "IAST" if is_ia else "ISO"
            try:
                native = akshara_xlit.process(src_scheme, tgt_script, clean_form)
            except Exception:
                continue

            if not native:
                continue

            # New Indo-Aryan Schwa-Deletion Normalisation
            if is_ia:
                if native.endswith("्"):
                    native = native[:-1]
                # Replace candrabindu with anusvara for modern orthographic standard
                native = native.replace("ँ", "ं")

            # Generate Anticipated Human Roman Keystrokes
            roman_variants = generate_multipath_romanisations(clean_form, family)
            if not roman_variants:
                continue

            # Store in Trie Anchor Dictionary
            # High priority weight for classical etymological forms
            for rom in roman_variants:
                if rom not in anchors_by_lang[lang_code]:
                    anchors_by_lang[lang_code][rom] = {
                        "indic": native,
                        "academic_form": clean_form,
                        "gloss": r["gloss"],
                        "source": spec["source"].upper()
                    }
                    total_anchors += 1

            # Store in Morphological Stem Inventory
            # Canonical base is the shortest or most standard roman
            canonical_roman = sorted(roman_variants, key=len)[0]
            if canonical_roman not in stem_inventory[lang_code]:
                stem_inventory[lang_code][canonical_roman] = {
                    "indic_stem": native,
                    "family": family,
                    "variants": list(roman_variants),
                    "gloss": r["gloss"]
                }
                total_stems += 1

        print(f"    ✅ {lang_code}: Generated {len(anchors_by_lang[lang_code]):,} multi-path anchors & {len(stem_inventory[lang_code]):,} morphological stems")

    # Save output artifacts
    print(f"\n -> Saving compiled etymological anchors to: {OUTPUT_ANCHORS_FILE}...")
    with gzip.open(OUTPUT_ANCHORS_FILE, "wt", encoding="utf-8") as f:
        json.dump(anchors_by_lang, f, ensure_ascii=False)

    print(f" -> Saving morphological stems to: {OUTPUT_STEMS_FILE}...")
    with gzip.open(OUTPUT_STEMS_FILE, "wt", encoding="utf-8") as f:
        json.dump(stem_inventory, f, ensure_ascii=False, indent=2)

    anchors_mb = os.path.getsize(OUTPUT_ANCHORS_FILE) / (1024 * 1024)
    stems_mb = os.path.getsize(OUTPUT_STEMS_FILE) / (1024 * 1024)
    print(f" ⭐ Anchors Artifact: {anchors_mb:.2f} MB ({total_anchors:,} total anchors)")
    print(f" ⭐ Stems Artifact: {stems_mb:.2f} MB ({total_stems:,} root stems)")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    mine_etymological_lexicons()
