#!/usr/bin/env python3
"""
Project ValiMeli & Project Pulli — Sarvam AI Benchmark on Official Aksharantar Holdout Set
Evaluates 50 Tamil and 50 Malayalam test samples from Aksharantar (Native Words + Named Entities)
Uses local caching to prevent redundant API queries and conserve credits.
"""

import os
import sys
import json
import time
import urllib.request
from typing import List, Tuple, Dict, Any
import numpy as np

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(WORKSPACE_DIR, "scratch", "valimeli", "data")
ARTIFACTS_DIR = os.path.join(WORKSPACE_DIR, "artifacts")
SCRATCH_DIR = os.path.join(WORKSPACE_DIR, "scratch", "valimeli")
CACHE_FILE = os.path.join(SCRATCH_DIR, "sarvam_api_cache.json")
sys.path.insert(0, WORKSPACE_DIR)

from src.valimeli_transliterate import ValiMeliEngine

SARVAM_API_URL = "https://api.sarvam.ai/transliterate"

# Load API key
env_path = os.path.join(WORKSPACE_DIR, ".env")
api_key = ""
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            if line.startswith("SARVAM_API_KEY="):
                api_key = line.strip().split("=", 1)[1]
                break

# Load cache
CACHE = {}
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, "r") as f:
            CACHE = json.load(f)
    except Exception:
        CACHE = {}

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(CACHE, f, ensure_ascii=False, indent=2)

def levenshtein_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

def query_sarvam(text: str, target_lang: str) -> Tuple[str, float]:
    cache_key = f"{target_lang}:{text.lower()}"
    if cache_key in CACHE:
        return CACHE[cache_key], 0.0

    headers = {"api-subscription-key": api_key, "Content-Type": "application/json"}
    payload = json.dumps({"input": text, "source_language_code": "en-IN", "target_language_code": target_lang}).encode("utf-8")
    req = urllib.request.Request(SARVAM_API_URL, data=payload, headers=headers, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out = data.get("transliterated_text", "").strip()
            latency = (time.time() - t0) * 1000.0
            CACHE[cache_key] = out
            return out, latency
    except Exception as e:
        return "", 0.0

def load_test_samples(lang: str, limit: int = 50) -> List[Tuple[str, str, str]]:
    path = os.path.join(DATA_DIR, f"extracted_{lang}", f"{lang}_test.json")
    samples = []
    if not os.path.exists(path):
        return samples
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            n = obj.get("native word") or obj.get("indic")
            r = obj.get("english word") or obj.get("roman")
            s = obj.get("source", "native")
            if n and r:
                samples.append((str(n).strip(), str(r).strip(), str(s).strip()))
                if len(samples) >= limit:
                    break
    return samples

def evaluate_suite(lang: str = "tam", target_code: str = "ta-IN", limit: int = 50):
    samples = load_test_samples(lang, limit=limit)
    engine = ValiMeliEngine()
    
    print(f"\nEvaluating {len(samples)} samples on {lang.upper()} (Sarvam vs ValiMeli)...", flush=True)
    v_preds, s_preds, refs = [], [], []
    latencies = []
    
    for idx, (indic, roman, src) in enumerate(samples):
        v_out = engine.transliterate(roman, lang=lang)
        s_out, lat = query_sarvam(roman, target_code)
        if lat > 0:
            latencies.append(lat)
            time.sleep(0.03) # Polite rate limiting
            
        v_preds.append(v_out)
        s_preds.append(s_out)
        refs.append(indic)
        
    save_cache()
    
    def _metrics(preds):
        exact = sum(1 for p, r in zip(preds, refs) if p.strip().lower() == r.strip().lower())
        ed = sum(levenshtein_distance(p.strip().lower(), r.strip().lower()) for p, r in zip(preds, refs))
        ref_chars = sum(len(r.strip().lower()) for r in refs)
        return {
            "exact_match": (exact / len(preds)) * 100.0,
            "cer": (ed / max(ref_chars, 1)) * 100.0
        }
        
    v_m = _metrics(v_preds)
    s_m = _metrics(s_preds)
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    
    print(f" ► {lang.upper()} Results ({len(samples)} Test Words):")
    print(f"    ValiMeli: Exact Match = {v_m['exact_match']:.2f}% | CER = {v_m['cer']:.2f}%")
    print(f"    Sarvam:   Exact Match = {s_m['exact_match']:.2f}% | CER = {s_m['cer']:.2f}% | Latency = {avg_lat:.1f}ms\n")
    
    return {"valimeli": v_m, "sarvam": s_m, "avg_latency_ms": avg_lat}

def main():
    tam_res = evaluate_suite("tam", "ta-IN", limit=50)
    mal_res = evaluate_suite("mal", "ml-IN", limit=50)
    
    res = {"tamil": tam_res, "malayalam": mal_res}
    with open(os.path.join(ARTIFACTS_DIR, "sarvam_aksharantar_benchmark.json"), "w") as f:
        json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
