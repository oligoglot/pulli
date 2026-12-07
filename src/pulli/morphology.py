#!/usr/bin/env python3
"""
Morphological Stem-and-Clitic Transducer for Project Pulli & ValiMeli
=====================================================================
Goes beyond static unigram prefix tries by decomposing inflected, agglutinative,
and clitic-joined Roman tokens into:
    Token w = Stem s (from DEDR/CDIAL etymological roots) + Clitic/Affix tau

Handles:
  - Indo-Aryan Postpositions & Clitics (-ne, -ko, -se, -pe, -mein, -ka/-ke/-ki)
  - Indo-Aryan Pronominal Oblique Extensions (tum- + -hara/-he/-ko/-ne/-se)
  - Indo-Aryan Verbal Aspect/Tense Inflexions (kar-/dekh-/bol- + -ta/-te/-ti/-enge/-na)
  - Dravidian Case & Agglutinative Clitics (-ukku/-kku, -la, -oda, -nga, -ilirundhu)
  - Dravidian 7-Class Verbal Suffixes (-alaam, -aadhu, -aanga, -aan, -aar)

Sub-millisecond latency envelope preserved for edge/CPU inference.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import re
import gzip
import json
from typing import Dict, Tuple, Optional, List, Set

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STEM_LEXICON_PATH = os.path.join(WORKSPACE_DIR, "data", "lexicon", "etymological_stem_lexicon.json.gz")

# =====================================================================
# 1. CLOSED-CLASS AFFIX & CLITIC TRANSCRIPTION MATRICES
# =====================================================================

INDO_ARYAN_POSTPOSITIONS = {
    # Pronoun oblique clitics
    "tum": {
        "ne": "तुमने", "ko": "तुमको", "se": "तुमसे", "pe": "तुमपे", "par": "तुम पर",
        "mein": "तुममें", "me": "तुममें", "he": "तुम्हें", "hein": "तुम्हें", "h": "तुम्हें",
        "hara": "तुम्हारा", "hare": "तुम्हारे", "hari": "तुम्हारी",
        "haara": "तुम्हारा", "haare": "तुम्हारे", "haari": "तुम्हारी",
        "log": "तुम लोग", "logo": "तुम लोगों", "logon": "तुम लोगों",
    },
    "aap": {
        "ne": "आपने", "ko": "आपको", "se": "आपसे", "pe": "आप पर", "par": "आप पर",
        "mein": "आपमें", "me": "आपमें", "ka": "आपका", "ke": "आपके", "ki": "आपकी",
        "log": "आप लोग", "logo": "आप लोगों", "logon": "आप लोगों",
    },
    "hum": {
        "ne": "हमने", "ko": "हमको", "se": "हमसे", "pe": "हम पर", "par": "हम पर",
        "mein": "हममें", "me": "हममें", "ara": "हमारा", "are": "हमारे", "ari": "हमारी",
        "log": "हम लोग", "logo": "हम लोगों", "logon": "हम लोगों",
    },
    "tu": {
        "ne": "तूने", "ko": "तुझको", "se": "तुझसे", "pe": "तुझपे", "par": "तुझ पर",
        "mein": "तुझमें", "me": "तुझमें", "jhe": "तुझे", "jhe": "तुझे",
        "ra": "तेरा", "re": "तेरे", "ri": "तेरी",
    }
}

# General Indo-Aryan postpositional suffixes for nouns
IA_GENERAL_CLITICS = [
    ("wala", "वाला"), ("wale", "वाले"), ("wali", "वाली"),
    ("ne", " ने"), ("ko", " को"), ("se", " से"),
    ("mein", " में"), ("me", " में"), ("par", " पर"), ("pe", " पे"),
    ("ka", " का"), ("ke", " के"), ("ki", " की"),
    ("sa", " सा"), ("se", " से"), ("si", " सी"),
    ("tak", " तक"), ("bhi", " भी"), ("hi", " ही")
]

# Verbal aspect, tense & participle inflectional suffixes
IA_VERB_SUFFIXES = [
    ("ta", "ता"), ("te", "ते"), ("ti", "ती"),
    ("raha", " रहा"), ("rahe", " रहे"), ("rahi", " रही"),
    ("kar", "कर"), ("ke", "के"),
    ("enge", "ेंगे"), ("ega", "ेगा"), ("egi", "एगी"),
    ("unga", "ूँगा"), ("ungi", "ूँगी"),
    ("na", "ना"), ("ne", "ने"), ("ni", "नी"),
    ("o", "ो"), ("iye", "िए"), ("eeyega", "िएगा")
]

# Dravidian Clitics & Verbal Suffixes (Tamil/Malayalam)
DRAVIDIAN_TAMIL_CLITICS = [
    # Case clitics
    ("ilirundhu", "லிருந்து"), ("lerndhu", "லேர்ந்து"),
    ("ukku", "வுக்கு"), ("kku", "க்கு"), ("ku", "க்கு"),
    ("oda", "ஓட"), ("ode", "ஓட"),
    ("idam", "இடம்"), ("kitta", "கிட்ட"),
    ("aaga", "ஆக"), ("aa", "ஆ"),
    ("la", "ல"), ("il", "இல்"),
    ("ai", "ஐ"), ("e", "ஏ"),
    ("um", "உம்"), ("dhaan", "தான்"), ("than", "தான்"),
    # Plural & honorific
    ("gal", "கள்"), ("kal", "கள்"), ("nga", "ங்க"), ("ngal", "ங்கள்"),
    # Verbal inflections (DEDR 7-class)
    ("alaam", "லாம்"), ("alam", "லாம்"),
    ("aadhu", "ஆது"), ("adhu", "ாது"), ("aathu", "ஆது"),
    ("koodaadhu", "கூடாது"), ("kudadhu", "கூடாது"),
    ("aanga", "ஆங்க"), ("anga", "ாங்க"),
    ("aan", "ஆன்"), ("an", "ான்"),
    ("aar", "ஆர்"), ("ar", "ார்"),
    ("om", "ஓம்"),
    ("en", "ேன்"),
    ("ittirukken", "ிட்டிருக்கேன்"), ("ittirukku", "ிட்டிருக்கு"),
    ("irukku", "ிருக்கு"), ("irukanga", "ிருக்காங்க")
]

DRAVIDIAN_MALAYALAM_CLITICS = [
    ("ilninnu", "ിൽനിന്ന്"), ("ninnu", "നിന്ന്"),
    ("kk", "ക്ക്"), ("kku", "ക്കു"), ("inu", "ിനു"),
    ("ude", "ുടെ"), ("de", "ടെ"),
    ("il", "ിൽ"), ("aanu", "ആണ്"), ("anu", "ആണ്"),
    ("alla", "അല്ല"), ("undo", "ഉണ്ടോ"),
    ("um", "ഉം"), ("thanne", "തന്നെ"),
    ("kal", "കൾ"), ("mar", "മാർ")
]

class MorphologicalTransducer:
    """
    Sub-millisecond FST stem-and-clitic transducer grounded in CDIAL & DEDR etyma.
    """
    def __init__(self, stem_lexicon_path: Optional[str] = None):
        self.stems: Dict[str, Dict[str, str]] = {
            "hi-IN": {}, "ta-IN": {}, "ml-IN": {}, "te-IN": {},
            "kn-IN": {}, "bn-IN": {}, "gu-IN": {}, "mr-IN": {}
        }
        self.loaded = False
        target_path = stem_lexicon_path or STEM_LEXICON_PATH

        if target_path and os.path.exists(target_path):
            try:
                with gzip.open(target_path, "rt", encoding="utf-8") as f:
                    data = json.load(f)
                    for lang, records in data.items():
                        if lang in self.stems:
                            for base_rom, info in records.items():
                                ind_stem = info.get("indic_stem", "")
                                self.stems[lang][base_rom] = ind_stem
                                for var in info.get("variants", []):
                                    self.stems[lang][var] = ind_stem
                self.loaded = True
            except Exception:
                pass

        # High-frequency core verbal & pronominal stems for zero-fallback safety
        self._inject_core_stems()

    def _inject_core_stems(self):
        # Core Hindi verbal & pronominal stems
        hi_core = {
            "tum": "तुम", "aap": "आप", "hum": "हम", "ham": "हम", "tu": "तू",
            "kar": "कर", "dekh": "देख", "bol": "बोल", "chal": "चल", "sun": "सुन",
            "jaan": "जान", "kah": "कह", "rah": "रह", "aa": "आ", "ja": "जा",
            "khel": "खेल", "padh": "पढ़", "likh": "लिख", "samajh": "समझ", "mil": "मिल"
        }
        for rom, ind in hi_core.items():
            self.stems["hi-IN"][rom] = ind

        # Core Tamil verbal & pronominal stems
        ta_core = {
            "avan": "அவன்", "aval": "அவள்", "avar": "அவர்", "avargal": "அவர்கள்", "avanga": "அவங்க",
            "naan": "நான்", "namma": "நம்ம", "neenga": "நீங்க", "nee": "நீ",
            "var": "வர", "vaa": "வா", "po": "போ", "sol": "சொல்", "paar": "பார்",
            "sei": "செய்", "kedu": "கெடு", "kudu": "குடு", "tharu": "தரு",
            "iru": "இரு", "theri": "தெரி", "puri": "புரி"
        }
        for rom, ind in ta_core.items():
            self.stems["ta-IN"][rom] = ind

    def transduce_token(self, token: str, lang_code: str) -> Optional[str]:
        """
        Attempts morphological decomposition: Token w = Stem s + Affix tau.
        Returns native inflected string if valid decomposition exists, else None.
        """
        tok = token.strip().lower()
        if len(tok) < 3:
            return None

        # 1. Check Specialized Indo-Aryan Pronoun Postpositions
        if lang_code == "hi-IN":
            for base_pro, clitic_map in INDO_ARYAN_POSTPOSITIONS.items():
                if tok.startswith(base_pro) and len(tok) > len(base_pro):
                    suffix = tok[len(base_pro):]
                    if suffix in clitic_map:
                        return clitic_map[suffix]

        # 2. Check Indo-Aryan Verbal Stems + Suffixes
        if lang_code in ("hi-IN", "mr-IN"):
            lang_stems = self.stems.get(lang_code, {})
            # Test verbal inflection patterns
            for suffix_rom, suffix_ind in IA_VERB_SUFFIXES:
                if tok.endswith(suffix_rom) and len(tok) > len(suffix_rom):
                    stem_rom = tok[:-len(suffix_rom)]
                    if stem_rom in lang_stems:
                        stem_ind = lang_stems[stem_rom]
                        # Morphophonemic junction: strip virama if attaching matra
                        if suffix_ind.startswith(("ता", "ते", "ती", "ना", "ने", "नी", "कर", "के", " रहा", " रहे", " रही")):
                            return f"{stem_ind}{suffix_ind}"
                        elif suffix_ind.startswith(("े", "ो", "ू", "ि")):
                            # Matra join
                            if stem_ind.endswith("्"):
                                stem_ind = stem_ind[:-1]
                            return f"{stem_ind}{suffix_ind}"
                        return f"{stem_ind}{suffix_ind}"

            # Test noun postpositions
            for clitic_rom, clitic_ind in IA_GENERAL_CLITICS:
                if tok.endswith(clitic_rom) and len(tok) > len(clitic_rom):
                    stem_rom = tok[:-len(clitic_rom)]
                    if stem_rom in lang_stems:
                        return f"{lang_stems[stem_rom]}{clitic_ind}"

        # 3. Check Dravidian Agglutinative Clitics & Verbs (Tamil)
        if lang_code == "ta-IN":
            lang_stems = self.stems.get("ta-IN", {})
            for clitic_rom, clitic_ind in DRAVIDIAN_TAMIL_CLITICS:
                if tok.endswith(clitic_rom) and len(tok) > len(clitic_rom):
                    stem_rom = tok[:-len(clitic_rom)]
                    if stem_rom in lang_stems:
                        stem_ind = lang_stems[stem_rom]
                        # Sandhi rule: if suffix starts with long vowel (ஆ, ஏ, ஓ) and stem ends with consonant+அ
                        if clitic_ind.startswith("ஆ") and len(stem_ind) >= 1:
                            # Replace final inherent 'a' with 'aa' matra ா
                            return f"{stem_ind}ா{clitic_ind[1:]}"
                        elif clitic_ind.startswith("ா"):
                            return f"{stem_ind}{clitic_ind}"
                        return f"{stem_ind}{clitic_ind}"

        # 4. Check Dravidian Agglutinative Clitics (Malayalam)
        if lang_code == "ml-IN":
            lang_stems = self.stems.get("ml-IN", {})
            for clitic_rom, clitic_ind in DRAVIDIAN_MALAYALAM_CLITICS:
                if tok.endswith(clitic_rom) and len(tok) > len(clitic_rom):
                    stem_rom = tok[:-len(clitic_rom)]
                    if stem_rom in lang_stems:
                        return f"{lang_stems[stem_rom]}{clitic_ind}"

        return None
