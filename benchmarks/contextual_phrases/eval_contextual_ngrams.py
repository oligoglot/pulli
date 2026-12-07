#!/usr/bin/env python3
"""
Contextual N-Gram Benchmark Evaluation Harness
==============================================
Evaluates multi-model performance on contextual phrases and minimal-pair
disambiguation probes (e.g., padam paathen vs padam padichen, cinema kollam vs kollam town).

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import re
import time
from typing import Dict, List, Any, Tuple

import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import (
    load_inference_model,
    transliterate_text,
    is_match,
    MultilingualVocab,
    Vocab,
    AtomicVocab
)

BENCHMARK_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "contextual_phrases", "pulli_contextual_ngrams_500.json")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")

def transliterate_sentence(model, src_v, tgt_v, text: str, lang_code: str, device: torch.device) -> str:
    tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", text)
    word_tokens = [t for t in tokens if re.match(r"^[a-zA-Z]+$", t)]
    
    trans_map = {}
    for w in word_tokens:
        trans_map[w] = transliterate_text(model, src_v, tgt_v, w, lang_code, device)
        
    out_tokens = []
    for t in tokens:
        if t in trans_map:
            out_tokens.append(trans_map[t])
        else:
            out_tokens.append(t)
            
    return "".join(out_tokens)

def run_contextual_eval():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 105)
    print(f" 🚀 RUNNING CONTEXTUAL N-GRAM & PHRASAL DISAMBIGUATION EVALUATION ({device})")
    print("=" * 105)

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    models_to_test = {
        "IndicXlit-A0": os.path.join(MODELS_DIR, "multilingual_scaling_best.pt"),
        "ValiMeli-A1-MT": os.path.join(MODELS_DIR, "multilingual_multitask_scaling_best.pt"),
        "ValiMeli-A2-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt"),
        "ValiMeli-A3-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt"),
        "ValiMeli-A5-PanIndic": os.path.join(MODELS_DIR, "multilingual_multitask_a5_best.pt")
    }

    loaded_models = {}
    for name, path in models_to_test.items():
        m, s_v, t_v = load_inference_model(path, device=device)
        if m is not None:
            loaded_models[name] = (m, s_v, t_v)
            print(f"  ✓ Loaded Model: {name}")

    # Load Sarvam Master Cache
    sarvam_cache_file = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
    sarvam_cache = {}
    if os.path.exists(sarvam_cache_file):
        with open(sarvam_cache_file, "r", encoding="utf-8") as f:
            sarvam_cache = json.load(f)

    lang_codes = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]
    lang_names = {
        "ta-IN": "Tamil", "ml-IN": "Malayalam", "te-IN": "Telugu", "kn-IN": "Kannada",
        "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "mr-IN": "Marathi"
    }

    results_by_lang = {m: {l: [0, 0] for l in lang_codes} for m in loaded_models}
    probe_results = {m: {"total": 0, "correct": 0} for m in loaded_models}

    print("\n--- Running Inference Across Contextual Phrases ---")
    for idx, item in enumerate(benchmark, 1):
        lang = item["lang_code"]
        roman = item["roman"]
        target = item["proposed_target"]
        probe = item.get("probe", "")

        for m_name, (m, sv, tv) in loaded_models.items():
            pred = transliterate_sentence(m, sv, tv, roman, lang, device)
            matched = is_match(pred, target)

            results_by_lang[m_name][lang][1] += 1
            if matched:
                results_by_lang[m_name][lang][0] += 1

            if probe:
                probe_results[m_name]["total"] += 1
                if matched:
                    probe_results[m_name]["correct"] += 1

    # Print Official Phrasal Scorecard
    print("\n" + "=" * 115)
    print(f" 🏆 OFFICIAL CONTEXTUAL N-GRAM & PHRASAL SCORECARD ({len(benchmark)} Phrases)")
    print("=" * 115)
    header = f"{'Language':<14} | {'Total':<6} | " + " | ".join(f"{m:<16}" for m in loaded_models.keys())
    print(header)
    print("-" * len(header))

    totals = {m: [0, 0] for m in loaded_models}
    for l in lang_codes:
        lname = lang_names.get(l, l)
        c_tot = sum(1 for x in benchmark if x["lang_code"] == l)
        row = [f"{lname:<14}", f"{c_tot:<6}"]
        for m in loaded_models.keys():
            c, t = results_by_lang[m][l]
            totals[m][0] += c
            totals[m][1] += t
            pct = (c / max(t, 1)) * 100 if t > 0 else 0.0
            row.append(f"{pct:>5.1f}% ({c:>2}/{t:>2})")
        print(" | ".join(row))

    print("-" * len(header))
    tot_row = [f"{'OVERALL':<14}", f"{len(benchmark):<6}"]
    for m in loaded_models.keys():
        c, t = totals[m]
        pct = (c / max(t, 1)) * 100 if t > 0 else 0.0
        tot_row.append(f"{pct:>5.1f}% ({c:>3}/{t:>3})")
    print(" | ".join(tot_row))
    print("=" * len(header))

    # Polysemous Minimal Probe Accuracy
    print("\n" + "=" * 80)
    print(" 🎯 MINIMAL-PAIR POLYSEMOUS PROBE ACCURACY (padam, kollam, sona, etc.)")
    print("=" * 80)
    for m in loaded_models.keys():
        c = probe_results[m]["correct"]
        t = probe_results[m]["total"]
        pct = (c / max(t, 1)) * 100 if t > 0 else 0.0
        print(f"  • {m:<22}: {pct:>5.1f}% ({c}/{t} collision phrases correctly disambiguated)")
    print("=" * 80)

if __name__ == "__main__":
    run_contextual_eval()
