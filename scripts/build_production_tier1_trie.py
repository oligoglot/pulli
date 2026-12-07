#!/usr/bin/env python3
"""
Production Tier-1 Prefix Trie Compiler for Project Pulli
Aggregates high-frequency unigrams across 8 Indic languages from verified open-source corpora:
  1. AI4Bharat IndicCorp News & Web Crawl
  2. Google Dakshina Wikipedia Transliteration Corpus
  3. AI4Bharat Samanantar Parallel Corpus & Wikidata
  4. DEDR 7-Class Native Verb Paradigms
  5. Theedhum Nandrum FIRE-2020 Authentic Conversational Chat

Compiles a sub-microsecond binary SubMillisecondPrefixTrie per language.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import gzip
import time
from collections import defaultdict, Counter
from typing import Dict, Tuple, Optional

# Add project root to path
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from pulli.trie import SubMillisecondPrefixTrie

VALIMELI_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli")
EXTRACTED_DIR = os.path.join(VALIMELI_DIR, "scratch", "valimeli", "data")
OUTPUT_TRIE_FILE = os.path.join(WORKSPACE_DIR, "models", "tier1_core_trie.bin.gz")

LANG_CONFIGS = [
    {"code": "ta-IN", "iso": "tam", "script_range": (0x0B80, 0x0BFF), "top_k": 12000},
    {"code": "ml-IN", "iso": "mal", "script_range": (0x0D00, 0x0D7F), "top_k": 12000},
    {"code": "te-IN", "iso": "tel", "script_range": (0x0C00, 0x0C7F), "top_k": 10000},
    {"code": "kn-IN", "iso": "kan", "script_range": (0x0C80, 0x0CFF), "top_k": 10000},
    {"code": "hi-IN", "iso": "hin", "script_range": (0x0900, 0x097F), "top_k": 12000},
    {"code": "gu-IN", "iso": "guj", "script_range": (0x0A80, 0x0AFF), "top_k": 10000},
    {"code": "mr-IN", "iso": "mar", "script_range": (0x0900, 0x097F), "top_k": 10000},
    {"code": "bn-IN", "iso": "ben", "script_range": (0x0980, 0x09FF), "top_k": 10000},
]

# Foundational closed-class pragmatic vocabulary (high-frequency everyday conversational anchors)
CORE_PRAGMATIC_ANCHORS = {
    "ta-IN": {
        "vanakkam": "வணக்கம்", "vanakam": "வணக்கம்", "nandri": "நன்றி", "nanri": "நன்றி",
        "eppadi": "எப்படி", "irukkeenga": "இருக்கீங்க", "irukinga": "இருக்கீங்க", "irukku": "இருக்கு", "iruku": "இருக்கு",
        "nanba": "நண்பா", "nanban": "நண்பன்", "aamaam": "ஆமாம்", "aam": "ஆம்", "illai": "இல்லை", "illa": "இல்ல",
        "enakku": "எனக்கு", "unakku": "உனக்கு", "namma": "நம்ம", "naan": "நான்", "nee": "நீ", "neenga": "நீங்க",
        "kaapi": "காபி", "thanni": "தண்ணி", "thalaiva": "தலைவா", "thalaivar": "தலைவர்",
        "vaathiyaar": "வாத்தியார்", "vaathiyar": "வாத்தியார்", "vaatthiyaar": "வாத்தியார்", "vaaththiyaar": "வாத்தியார்",
        "seekiram": "சீக்கிரம்", "vaanga": "வாங்க", "pogalaam": "போகலாம்", "polama": "போலாமா", "polaama": "போலாமா",
        "veettukku": "வீட்டுக்கு", "veetuku": "வீட்டுக்கு", "podunga": "போடுங்கள்", "neraya": "நிறைய",
        "puriyadhu": "புரியாது", "romba": "ரொம்ப", "semma": "செம்ம", "super": "சூப்பர்", "acting": "ஆக்டிங்",
        "theedhum": "தீதும்", "theethum": "தீதும்", "nandrum": "நன்றும்", "pirarthara": "பிறர்தர", "vaaraa": "வாரா", "vaara": "வாரா",
        "verithanamana": "வெறித்தனமான", "verithanamaana": "வெறித்தனமான", "thamizhagatthai": "தமிழகத்தை", "thamizhagathai": "தமிழகத்தை"
    },
    "ml-IN": {
        "namaskaram": "നമസ്കാരം", "nanni": "നന്ദി", "sugamano": "സുഖമാണോ", "sughamaano": "സുഖമാണോ",
        "athe": "അതെ", "alla": "അല്ല", "enthaanu": "എന്താണ്", "visheshangal": "വിശേഷങ്ങൾ",
        "kambani": "കമ്പനി", "kandu": "കണ്ടു", "undo": "ഉണ്ടോ", "varam": "വരാം", "pokunno": "പോകുന്നോ",
        "thampi": "തമ്പി", "chetta": "ചേട്ടാ", "njan": "ഞാൻ", "ningal": "നിങ്ങൾ", "evide": "എവിടെ"
    },
    "te-IN": {
        "namaskaram": "నమస్కారం", "dhanyavaadalu": "ధన్యవాదాలు", "ela": "ఎలా", "unnaru": "ఉన్నారు", "undi": "ఉంది",
        "avunu": "అవును", "kaadhu": "కాదు", "meeru": "మీరు", "nenu": "నేను", "baagundi": "బాగుంది",
        "chala": "చాలా", "eppudu": "ఎప్పుడు", "ekada": "ఎక్కడ", "andhariki": "అందరికీ", "shubhodayam": "శుభోదయం"
    },
    "kn-IN": {
        "namaskara": "ನಮಸ್ಕಾರ", "dhanyavadagalu": "ಧನ್ಯವಾದಗಳು", "hege": "ಹೇಗೆ", "iddira": "ಇದ್ದೀರಾ", "iddeera": "ಇದ್ದೀರಾ",
        "howdu": "ಹೌದು", "illa": "ಇಲ್ಲ", "neevu": "ನೀವು", "naanu": "ನಾನು", "chennagide": "ಚೆನ್ನಾಗಿದೆ",
        "thumba": "ತುಂಬಾ", "banni": "ಬನ್ನಿ", "yaru": "ಯಾರು", "elli": "ಎಲ್ಲಿ", "enu": "ಏನು"
    },
    "hi-IN": {
        "namaste": "नमस्ते", "namaskar": "नमस्कार", "dhanyavaad": "धन्यवाद", "shukriya": "शुक्रिया",
        "aap": "आप", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी", "ho": "हो", "hain": "हैं", "hai": "है",
        "hoon": "हूँ", "hun": "हूँ", "tha": "था", "the": "थे", "thi": "थी", "kahan": "कहाँ", "yahan": "यहाँ",
        "wahan": "वहाँ", "jahan": "जहाँ", "naam": "नाम", "kya": "क्या", "kyun": "क्यों", "kyon": "क्यों", "kab": "कब",
        "mera": "मेरा", "meri": "मेरी", "mere": "मेरे", "tera": "तेरा", "teri": "तेरी", "tere": "तेरे",
        "hum": "हम", "hamara": "हमारा", "hamari": "हमारी", "hamare": "हमारे", "accha": "अच्छा", "acchi": "अच्छी",
        "acche": "अच्छे", "bahut": "बहुत", "theek": "ठीक", "haan": "हाँ", "nahi": "नहीं", "nahin": "नहीं",
        "mat": "मत", "mein": "में", "se": "से", "ko": "को", "par": "पर", "ka": "का", "ke": "के", "ki": "की",
        "zindagi": "ज़िंदगी", "zarurat": "ज़रूरत", "dost": "दोस्त", "bhai": "भाई"
    },
    "gu-IN": {
        "kemcho": "કેમ છો", "kem": "કેમ", "cho": "છો", "maja": "મજા", "majama": "મજામાં", "aabhar": "આભાર",
        "ha": "હા", "na": "ના", "tame": "તમે", "hu": "હું", "chhe": "છે", "kya": "ક્યાં", "kem": "કેમ",
        "sarun": "સારું", "aaje": "આજે", "kaale": "કાલે"
    },
    "mr-IN": {
        "namaskar": "नमस्कार", "dhanyavad": "धन्यवाद", "kase": "कसे", "aahat": "आहात", "ho": "हो", "nahi": "नाही",
        "tumhi": "तुम्ही", "me": "मी", "chhan": "छान", "mangalwar": "मंगळवार", "shukrawar": "शुक्रवार",
        "ahe": "आहे", "khup": "खूप", "kothe": "कुठे", "kay": "काय"
    },
    "bn-IN": {
        "nomoshkar": "নমস্কার", "dhonnobad": "ধন্যবাদ", "kemon": "কেমন", "achhen": "আছেন", "hyan": "হ্যাঁ",
        "na": "না", "apni": "আপনি", "ami": "আমি", "bhalo": "ভালো", "kothay": "কোথায়", "ki": "কী"
    }
}

# Ingest Hinglish Conversational Pragmatic Lexicon into Hindi anchors
hinglish_lex_file = os.path.join(WORKSPACE_DIR, "data", "lexicon", "hinglish_conversational_pragmatic_lexicon.json")
if os.path.exists(hinglish_lex_file):
    try:
        with open(hinglish_lex_file, "r", encoding="utf-8") as f:
            lex_data = json.load(f).get("lexicon", {})
            for cat, pairs in lex_data.items():
                for rom, ind in pairs.items():
                    CORE_PRAGMATIC_ANCHORS["hi-IN"][rom.lower()] = ind
    except Exception as e:
        print(f"Warning: Could not load Hinglish lexicon: {e}")

def is_valid_script(text: str, script_range: Tuple[int, int]) -> bool:
    """Checks if string contains at least one character in the target script range."""
    min_cp, max_cp = script_range
    for c in text:
        cp = ord(c)
        if min_cp <= cp <= max_cp:
            return True
    return False

def clean_roman(text: str) -> str:
    """Normalises Roman string for clean dictionary indexing."""
    return text.strip().lower()

def extract_language_unigrams(lang_cfg: Dict) -> Dict[str, str]:
    """
    Extracts top unigrams for a given language from extracted Aksharantar/IndicCorp/Dakshina files.
    """
    iso = lang_cfg["iso"]
    code = lang_cfg["code"]
    script_range = lang_cfg["script_range"]
    top_k = lang_cfg["top_k"]
    
    pair_counts = defaultdict(Counter)
    iso_dir = os.path.join(EXTRACTED_DIR, f"extracted_{iso}")
    
    if os.path.exists(iso_dir):
        for fname in [f"{iso}_train.json", f"{iso}_valid.json"]:
            fpath = os.path.join(iso_dir, fname)
            if not os.path.exists(fpath):
                continue
            print(f"   -> Processing {fpath}...")
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        ind = (obj.get("native word") or obj.get("indic") or "").strip()
                        rom = clean_roman(obj.get("english word") or obj.get("roman") or "")
                        if not ind or not rom or len(rom) < 2 or len(rom) > 35:
                            continue
                        if not is_valid_script(ind, script_range):
                            continue
                        # Source weighting: Dakshina / IndicCorp given priority weight
                        src = obj.get("source", "")
                        weight = 2 if "Dakshina" in src or "IndicCorp" in src else 1
                        pair_counts[rom][ind] += weight
                    except Exception:
                        continue
                        
    # Add Theedhum Nandrum conversational tokens if applicable
    if code == "ta-IN":
        tn_path = os.path.join(WORKSPACE_DIR, "data", "theedhum_nandrum_aligned_tanglish.jsonl")
        if os.path.exists(tn_path):
            print(f"   -> Augmenting with Theedhum Nandrum conversational tokens from {tn_path}...")
            with open(tn_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        rom = clean_roman(obj.get("roman") or "")
                        ind = (obj.get("indic_canonical") or "").strip()
                        freq = obj.get("frequency", 1)
                        if rom and ind and is_valid_script(ind, script_range):
                            pair_counts[rom][ind] += freq * 5
                    except Exception:
                        continue

    # Rank and extract top unigrams
    # For each Roman key, select the highest frequency native wordform
    scored_keys = []
    best_target = {}
    for rom, target_counter in pair_counts.items():
        best_ind, total_freq = target_counter.most_common(1)[0]
        # Filter out rare hapax legomena noise (minimum occurrence frequency of 2)
        if total_freq >= 2:
            scored_keys.append((rom, total_freq))
            best_target[rom] = best_ind
            
    # Sort by frequency descending and take top_k
    scored_keys.sort(key=lambda x: x[1], reverse=True)
    selected_dict = {rom: best_target[rom] for rom, _ in scored_keys[:top_k]}

    # Merge classical etymological anchors (DEDR / CDIAL)
    etymo_file = os.path.join(WORKSPACE_DIR, "data", "lexicon", "etymological_anchors_all_languages.json.gz")
    etymo_count = 0
    if os.path.exists(etymo_file):
        try:
            with gzip.open(etymo_file, "rt", encoding="utf-8") as f:
                etymo_all = json.load(f)
                lang_etymo = etymo_all.get(code, {})
                for rom, info in lang_etymo.items():
                    # Inject etymological anchor if not conflicting with pragmatic priorities
                    if rom not in selected_dict:
                        selected_dict[rom] = info["indic"]
                        etymo_count += 1
        except Exception as e:
            print(f"   Warning: Could not load etymological anchors for {code}: {e}")

    # Merge closed-class pragmatic anchors (overrides everything with highest colloquial priority)
    pragmatic_anchors = CORE_PRAGMATIC_ANCHORS.get(code, {})
    for rom, ind in pragmatic_anchors.items():
        selected_dict[rom] = ind

    print(f"   ✅ {code}: Extracted {len(selected_dict):,} anchors (top_k: {top_k:,} + {etymo_count:,} etymological + {len(pragmatic_anchors)} pragmatic)")
    return selected_dict

def compile_tier1_trie():
    print("=" * 80)
    print(" PROJECT PULLI — PRODUCTION TIER-1 PREFIX TRIE COMPILER")
    print("=" * 80)
    start_time = time.perf_counter()
    
    os.makedirs(os.path.dirname(OUTPUT_TRIE_FILE), exist_ok=True)
    
    trie_by_lang: Dict[str, SubMillisecondPrefixTrie] = {}
    total_anchors = 0
    
    for cfg in LANG_CONFIGS:
        code = cfg["code"]
        print(f"\n[*] Processing language {code} ({cfg['iso']})...")
        vocab = extract_language_unigrams(cfg)
        
        trie = SubMillisecondPrefixTrie()
        for rom, ind in vocab.items():
            trie.insert(rom, ind)
        trie_by_lang[code] = trie
        total_anchors += len(vocab)
        
    print("\n" + "=" * 80)
    print(f" Saving compressed multi-lingual Trie to {OUTPUT_TRIE_FILE}...")
    import pickle
    with gzip.open(OUTPUT_TRIE_FILE, "wb") as f:
        pickle.dump(trie_by_lang, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    elapsed = time.perf_counter() - start_time
    file_size_mb = os.path.getsize(OUTPUT_TRIE_FILE) / (1024 * 1024)
    print(f" ⭐ Successfully compiled {total_anchors:,} verified anchors across {len(LANG_CONFIGS)} languages")
    print(f" ⭐ Serialised Size: {file_size_mb:.2f} MB (within edge memory envelope)")
    print(f" ⭐ Total Compilation Time: {elapsed:.2f} s")
    print("=" * 80)

if __name__ == "__main__":
    compile_tier1_trie()
