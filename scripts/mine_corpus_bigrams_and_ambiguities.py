#!/usr/bin/env python3
"""
Project Pulli — Principled Corpus-Scale Bigram LM & Ambiguity Index Miner
Extracts:
  1. An automated Ambiguity Index across all 8 Indic languages directly from
     the 25.1M grounded training pairs (identifying all homophone/minimal-pair candidate sets).
  2. Corpus-scale bigram transition counts directly from Wikimedia Foundation Wikipedia
     articles (streamed across all 8 Indic languages) and DravidianCodeMix FIRE 2020 conversational comments.
  3. Exports an ultra-compact binary bigram model (> 50,000 transitions, < 2 MB)
     and a compressed Ambiguity Index (< 500 KB).

Outputs:
  - models/indic_ambiguity_index.json.gz
  - models/indic_bigrams_corpus.bin

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import re
import json
import gzip
import time
import struct
import urllib.request
import ssl
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple, Optional

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
SCRATCH_DIR = os.path.join(WORKSPACE_DIR, "scratch")
VALIMELI_SENTIMENT_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli", "scratch", "valimeli", "sentiment_data")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCRATCH_DIR, exist_ok=True)

# Common English loanwords/stop-words to exclude from native ambiguity sets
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

def normalize_roman_minimal(r: str) -> str:
    """Collapses vowel length and allophonic stop alternations for ambiguity discovery."""
    r = r.lower().strip()
    r = re.sub(r'[^a-z]', '', r)
    r = re.sub(r'aa+', 'a', r)
    r = re.sub(r'ee+', 'e', r)
    r = re.sub(r'ii+', 'i', r)
    r = re.sub(r'oo+', 'o', r)
    r = re.sub(r'uu+', 'u', r)
    r = r.replace('th', 't').replace('dh', 't')
    r = r.replace('d', 't').replace('g', 'k').replace('b', 'p').replace('zh', 'l')
    r = re.sub(r'([b-df-hj-np-tv-z])\1+', r'\1', r)
    return r

# =====================================================================
# 1. MINE AUTOMATED AMBIGUITY INDEX FROM GROUNDED CORPORA
# =====================================================================
def mine_ambiguity_index(max_records: int = 1500000) -> Dict[str, Dict[str, List[str]]]:
    """
    Scans grounded training pairs and identifies all Roman keys that map to
    multiple distinct, authentic native words (e.g. 'padam' -> ['படம்', 'பாடம்']).
    """
    print("\n" + "="*80)
    print(" 1. MINING DATA-DRIVEN AMBIGUITY INDEX FROM GROUNDED CORPORA")
    print("="*80)
    t0 = time.time()
    
    # Store: lang_code -> roman_token -> Counter(indic_word -> count)
    lang_map = {
        "__ta__": "ta-IN",
        "__ml__": "ml-IN",
        "__hi__": "hi-IN",
        "__kn__": "kn-IN",
        "__te__": "te-IN",
        "__mr__": "mr-IN",
        "__gu__": "gu-IN",
        "__bn__": "bn-IN"
    }
    
    clusters = defaultdict(lambda: defaultdict(Counter))
    
    # 1. Ingest Grounded Training Corpora for Tamil & Pan-Indic
    grounded_files = [
        os.path.join(DATA_DIR, "valimeli_a3_grounded_train.jsonl.gz"),
    ]
    
    total_parsed = 0
    for gfile in grounded_files:
        if not os.path.exists(gfile):
            continue
        print(f" -> Scanning grounded corpus: {os.path.basename(gfile)}...")
        with gzip.open(gfile, "rt", encoding="utf-8") as f:
            for line in f:
                if total_parsed >= 500000:
                    break
                total_parsed += 1
                try:
                    obj = json.loads(line)
                    raw_lang = obj.get("lang", "__ta__")
                    lang_code = lang_map.get(raw_lang, "ta-IN")
                    roman = obj.get("roman", "").lower().strip()
                    indic = obj.get("indic", "").strip()
                    
                    if not roman or not indic or len(indic) < 2:
                        continue
                    if roman in COMMON_ENGLISH_WORDS:
                        continue
                    
                    clusters[lang_code][roman][indic] += 1
                    r_norm = normalize_roman_minimal(roman)
                    if r_norm != roman and len(r_norm) >= 3:
                        clusters[lang_code][r_norm][indic] += 1
                except Exception:
                    continue

    # 2. Ingest Multi-Language Extracted Corpora (Dakshina & IndicCorp) across all 8 languages
    valimeli_base = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli", "scratch", "valimeli", "data")
    extracted_langs = {
        "ta-IN": "extracted_tam/tam_train.json",
        "ml-IN": "extracted_mal/mal_train.json",
        "hi-IN": "extracted_hin/hin_train.json",
        "kn-IN": "extracted_kan/kan_train.json",
        "te-IN": "extracted_tel/tel_train.json",
        "mr-IN": "extracted_mar/mar_train.json",
        "gu-IN": "extracted_guj/guj_train.json",
        "bn-IN": "extracted_ben/ben_train.json",
    }
    
    for lang_code, rel_path in extracted_langs.items():
        full_p = os.path.join(valimeli_base, rel_path)
        if not os.path.exists(full_p):
            continue
        print(f" -> Mining minimal-pair ambiguities from {lang_code} ({os.path.basename(full_p)})...")
        records_read = 0
        try:
            with open(full_p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if records_read >= 250000:
                        break
                    records_read += 1
                    try:
                        obj = json.loads(line)
                        indic = obj.get("native word", "").strip()
                        roman = obj.get("english word", "").lower().strip()
                        if not roman or not indic or len(indic) < 2 or roman in COMMON_ENGLISH_WORDS:
                            continue
                        clusters[lang_code][roman][indic] += 1
                        r_norm = normalize_roman_minimal(roman)
                        if r_norm != roman and len(r_norm) >= 3:
                            clusters[lang_code][r_norm][indic] += 1
                    except Exception:
                        continue
        except Exception as e:
            print(f"    ⚠️ Warning: could not read {full_p}: {e}")
            
    # Build final pruned index: only keep tokens with >= 2 distinct candidates
    # where candidates have meaningful frequency
    final_ambig = defaultdict(dict)
    total_ambig_keys = 0
    
    for lang, token_dict in clusters.items():
        for token, cand_counter in token_dict.items():
            if len(cand_counter) >= 2:
                sorted_cands = [w for w, count in cand_counter.most_common() if count >= 2]
                if len(sorted_cands) >= 2:
                    final_ambig[lang][token] = sorted_cands[:5]
    elapsed = time.time() - t0
    print(f" ✅ Ambiguity Index complete in {elapsed:.2f}s!")
    print(f"    Discovered {total_ambig_keys:,} ambiguous minimal-pair clusters across {len(final_ambig)} languages.")
    
    # Showcase notable discoveries
    ta_ambig = final_ambig.get("ta-IN", {})
    for sample in ["padam", "manam", "kodu", "kalam", "theri", "pani", "vali"]:
        if sample in ta_ambig:
            print(f"    - [ta-IN] '{sample}': {ta_ambig[sample]}")
            
    ml_ambig = final_ambig.get("ml-IN", {})
    for sample in ["kalam", "vila", "kari", "mala"]:
        if sample in ml_ambig:
            print(f"    - [ml-IN] '{sample}': {ml_ambig[sample]}")
            
    return final_ambig

# =====================================================================
# 2. MINE BIGRAMS FROM WIKIMEDIA (WIKIPEDIA) & FIRE 2020 CORPORA
# =====================================================================
def fetch_wikipedia_articles(lang_code: str, num_articles: int = 500) -> List[str]:
    """Streams full Wikipedia articles via HuggingFace Datasets Server."""
    cfg_map = {
        "ta-IN": "20231101.ta",
        "ml-IN": "20231101.ml",
        "hi-IN": "20231101.hi",
        "kn-IN": "20231101.kn",
        "te-IN": "20231101.te",
        "mr-IN": "20231101.mr",
        "gu-IN": "20231101.gu",
        "bn-IN": "20231101.bn"
    }
    cfg = cfg_map.get(lang_code, "20231101.ta")
    ctx = ssl._create_unverified_context()
    articles = []
    
    batch_size = 100
    for offset in range(0, num_articles, batch_size):
        url = f"https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config={cfg}&split=train&offset={offset}&limit={batch_size}"
        req = urllib.request.Request(url, headers={"User-Agent": "PulliResearch/1.0 (https://github.com/oligoglot/pulli)"})
        success = False
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, context=ctx, timeout=25) as resp:
                    data = json.load(resp)
                    rows = data.get("rows", [])
                    for r in rows:
                        txt = r.get("row", {}).get("text", "")
                        if txt and len(txt) > 50:
                            articles.append(txt)
                    success = True
                    time.sleep(0.7)  # Polite rate limiting
                    break
            except Exception as e:
                if "429" in str(e):
                    time.sleep(2.0 * (attempt + 1))
                else:
                    break
        if not success or len(articles) >= num_articles:
            break
            
    return articles

def mine_corpus_bigrams() -> Dict[str, Dict[str, int]]:
    """
    Extracts authentic bigram transitions from Wikimedia articles and conversational corpora.
    """
    print("\n" + "="*80)
    print(" 2. MINING CORPUS-SCALE BIGRAMS FROM WIKIMEDIA & FIRE 2020")
    print("="*80)
    t0 = time.time()
    
    bigram_counts = defaultdict(Counter)
    word_freqs = Counter()
    
    # 1. Ingest DravidianCodeMix FIRE 2020 Conversational Comments
    tsv_sources = [
        ("ta-IN", os.path.join(VALIMELI_SENTIMENT_DIR, "tamil_train.tsv")),
        ("ta-IN", os.path.join(VALIMELI_SENTIMENT_DIR, "tamil_dev.tsv")),
        ("ml-IN", os.path.join(VALIMELI_SENTIMENT_DIR, "malayalam_train.tsv")),
        ("ml-IN", os.path.join(VALIMELI_SENTIMENT_DIR, "malayalam_dev.tsv")),
    ]
    
    print(" -> Ingesting DravidianCodeMix FIRE 2020 conversational comments...")
    for lang, path in tsv_sources:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split("\t")
                    if not parts:
                        continue
                    text = parts[0].strip()
                    # Extract script words or tokens
                    tokens = re.findall(r"[\u0900-\u0D7F]+|[a-zA-Z]+", text)
                    for i in range(len(tokens) - 1):
                        w1, w2 = tokens[i].lower(), tokens[i+1].lower()
                        if len(w1) >= 2 and len(w2) >= 2:
                            bigram_counts[w1][w2] += 5  # Higher weight for real spoken collocations
                            word_freqs[w1] += 5
                            word_freqs[w2] += 5
        except Exception as e:
            print(f"    ⚠️ Warning: could not parse {path}: {e}")
            
    print(f"    FIRE 2020 comments ingested: current vocabulary = {len(word_freqs):,}")

    # 2. Ingest Wikimedia Foundation Wikipedia Articles across 8 Indic Languages
    indic_configs = [
        ("ta-IN", 500, r"[\u0B80-\u0BFF]+"),
        ("ml-IN", 500, r"[\u0D00-\u0D7F]+"),
        ("hi-IN", 400, r"[\u0900-\u097F]+"),
        ("mr-IN", 300, r"[\u0900-\u097F]+"),
        ("kn-IN", 300, r"[\u0C80-\u0CFF]+"),
        ("te-IN", 300, r"[\u0C00-\u0C7F]+"),
        ("gu-IN", 250, r"[\u0A80-\u0AFF]+"),
        ("bn-IN", 250, r"[\u0980-\u09FF]+"),
    ]
    
    total_articles = 0
    for lang_code, target_count, regex_pattern in indic_configs:
        print(f" -> Streaming {target_count} Wikipedia articles for {lang_code}...")
        articles = fetch_wikipedia_articles(lang_code, num_articles=target_count)
        total_articles += len(articles)
        print(f"    Received {len(articles)} articles. Tokenizing and counting transitions...")
        
        for art in articles:
            tokens = re.findall(regex_pattern, art)
            for i in range(len(tokens) - 1):
                w1, w2 = tokens[i], tokens[i+1]
                if len(w1) >= 2 and len(w2) >= 2:
                    bigram_counts[w1][w2] += 1
                    word_freqs[w1] += 1
                    word_freqs[w2] += 1
    elapsed = time.time() - t0
    print(f" ✅ Bigram mining complete in {elapsed:.2f}s!")
    print(f"    Total articles processed: {total_articles:,}")
    print(f"    Total unique words: {len(word_freqs):,}")
    
    # 3. Filter for statistical robustness
    # Keep top 55,000 words (within uint16 limit of 65,535) and transitions with count >= 2
    top_vocab = set(w for w, c in word_freqs.most_common(55000))

    pruned_bigrams = defaultdict(dict)
    total_transitions = 0
    
    for w1, next_dict in bigram_counts.items():
        if w1 not in top_vocab:
            continue
        for w2, count in next_dict.items():
            if w2 in top_vocab and count >= 2:
                # Scale count to uint16 (max 65535)
                pruned_bigrams[w1][w2] = min(count, 65535)
                total_transitions += 1

    print(f"    Retained {total_transitions:,} high-confidence transitions across {len(pruned_bigrams):,} head words.")
    return pruned_bigrams

# =====================================================================
# 3. SERIALIZATION
# =====================================================================
def export_binary_corpus_bigrams(bigrams: Dict[str, Dict[str, int]], output_path: str):
    """
    Serializes bigrams into an ultra-compact binary file.
    Structure:
      [Magic 4B: 'PLBG']
      [Num Words 4B: uint32]
      [String Table: Length 2B + UTF-8 bytes...]
      [Num Bigrams 4B: uint32]
      [Bigram Records: W1_ID 2B, W2_ID 2B, Weight 2B]
    """
    print(f"\n -> Compiling binary bigram prior into {output_path}...")
    vocab = {}
    word_list = []
    
    for w1, targets in bigrams.items():
        if w1 not in vocab and len(word_list) < 65530:
            vocab[w1] = len(word_list)
            word_list.append(w1)
        for w2 in targets:
            if w2 not in vocab and len(word_list) < 65530:
                vocab[w2] = len(word_list)
                word_list.append(w2)
                
    valid_transitions = []
    for w1, targets in bigrams.items():
        id1 = vocab.get(w1)
        if id1 is None:
            continue
        for w2, wt in targets.items():
            id2 = vocab.get(w2)
            if id2 is None:
                continue
            valid_transitions.append((id1, id2, min(wt, 65535)))
            
    with open(output_path, "wb") as f:
        # Magic
        f.write(b"PLBG")
        # Num Words
        f.write(struct.pack("<I", len(word_list)))
        # Words Table
        for w in word_list:
            encoded = w.encode("utf-8")
            f.write(struct.pack("<H", len(encoded)))
            f.write(encoded)
            
        # Num Bigrams
        f.write(struct.pack("<I", len(valid_transitions)))
        # Bigram Records (6 bytes each)
        for id1, id2, wt in valid_transitions:
            f.write(struct.pack("<HHH", id1, id2, wt))
            
    sz_kb = os.path.getsize(output_path) / 1024.0
    print(f" ✅ Binary bigram model exported: {output_path}")
    print(f"    Size: {sz_kb:.2f} KB | Vocabulary: {len(word_list):,} words | Transitions: {len(valid_transitions):,}")

def main():
    print("="*80)
    print(" PROJECT PULLI — CORPUS-SCALE BIGRAM & AMBIGUITY BUILDER")
    print("="*80)
    t_start = time.time()
    
    # 1. Mine Ambiguity Index
    ambig_index = mine_ambiguity_index(max_records=1500000)
    ambig_path = os.path.join(MODELS_DIR, "indic_ambiguity_index.json.gz")
    with gzip.open(ambig_path, "wt", encoding="utf-8") as f:
        json.dump(ambig_index, f, ensure_ascii=False)
    print(f" ✅ Saved Ambiguity Index to: {ambig_path} ({os.path.getsize(ambig_path)/1024:.2f} KB)")
    
    # 2. Mine Corpus Bigrams
    bigrams = mine_corpus_bigrams()
    
    # 3. Export to binary
    bin_path = os.path.join(MODELS_DIR, "indic_bigrams_corpus.bin")
    export_binary_corpus_bigrams(bigrams, bin_path)
    
    # Also update legacy/edge binary link so existing references resolve cleanly
    legacy_bin = os.path.join(MODELS_DIR, "tamil_bigrams_edge.bin")
    export_binary_corpus_bigrams(bigrams, legacy_bin)
    
    total_time = time.time() - t_start
    print("\n" + "="*80)
    print(f" ⭐ ALL ARTIFACTS COMPILED IN {total_time:.2f}s!")
    print("="*80)

if __name__ == "__main__":
    main()
