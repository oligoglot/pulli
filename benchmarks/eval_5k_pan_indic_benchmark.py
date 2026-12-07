#!/usr/bin/env python3
"""
Full Evaluation of All Models on Authoritative 5,000-Sample Benchmark (Pulli-Eval-5K)
=====================================================================================
Evaluates:
  - IndicXlit-A0 (Academic Baseline)
  - ValiMeli-A1-MT (Academic Multi-Task)
  - ValiMeli-A2-MT (Tanglish Invariant)
  - ValiMeli-A3-MT (Target-Grounded Flagship)
  - ValiMeli-A5-PanIndic (3.2M Edge Flagship)

Outputs:
  1. Main Official Scorecard by Language (625 items/lang = 5,000 total)
  2. Stratified Scorecard by Linguistic Category (Core, Phono Stress, Phrases, Named Entities)
  3. Phrasal & Minimal-Pair Disambiguation Performance (1,000 phrases)

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import re
import time
from typing import Dict, List, Any, Tuple

import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import (
    load_inference_model,
    transliterate_text,
    is_match,
    MultilingualVocab,
    Vocab,
    AtomicVocab
)

BENCHMARK_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_pan_indic_benchmark.json")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
OUTPUT_SCORECARD_TXT = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_scorecard.txt")

def batch_transliterate_inputs(model, src_v, tgt_v, items: List[Tuple[str, str]], device: torch.device, batch_size: int = 256) -> List[str]:
    all_preds = []
    
    # 1. Separate single-word vs multi-word items
    for idx_start in range(0, len(items), batch_size):
        b_items = items[idx_start:idx_start + batch_size]
        padded = []
        is_multi_flags = []
        
        for raw_text, lang_code in b_items:
            clean = raw_text.strip()
            if " " in clean:
                is_multi_flags.append(True)
                padded.append([]) # Handled separately
            else:
                is_multi_flags.append(False)
                lang_prefix = f"__{lang_code[:2]}__"
                clean_text = clean.lower()
                if hasattr(src_v, "encode") and "lang_tag" in getattr(src_v.encode, "__code__", type("", (), {"co_varnames": ()})).co_varnames:
                    indices = src_v.encode(lang_prefix, clean_text, add_sos=False, add_eos=True)
                elif hasattr(src_v, "t2i"):
                    indices = src_v.encode([lang_prefix] + list(clean_text))
                else:
                    indices = src_v.encode(f"{lang_prefix} {clean_text}", add_sos=False, add_eos=True)
                padded.append(indices)
                
        # Batch decode single words
        single_indices = [i for i, is_m in enumerate(is_multi_flags) if not is_m]
        batch_res = [""] * len(b_items)
        
        if single_indices:
            single_padded = [padded[i] for i in single_indices]
            max_l = max(len(p) for p in single_padded)
            tensor_in = torch.zeros(len(single_padded), max_l, dtype=torch.long, device=device)
            for s_idx, p in enumerate(single_padded):
                tensor_in[s_idx, :len(p)] = torch.tensor(p, dtype=torch.long)
                
            decoded_batch = model.greedy_decode(tensor_in, max_len=45)
            for s_idx, orig_i in enumerate(single_indices):
                batch_res[orig_i] = tgt_v.decode(decoded_batch[s_idx])
                
        # Decode multi-words sequentially
        multi_indices = [i for i, is_m in enumerate(is_multi_flags) if is_m]
        for m_idx in multi_indices:
            raw_text, lang_code = b_items[m_idx]
            tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", raw_text.strip())
            word_tokens = [t for t in tokens if re.match(r"^[a-zA-Z]+$", t)]
            trans_map = {}
            for w in word_tokens:
                trans_map[w] = transliterate_text(model, src_v, tgt_v, w, lang_code, device)
            batch_res[m_idx] = "".join(trans_map.get(t, t) for t in tokens)
            
        all_preds.extend(batch_res)
        
    return all_preds

def run_5k_evaluation():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 115)
    print(f" 🚀 EXECUTING HIGH-SPEED 5,000-SAMPLE PAN-INDIC BENCHMARK EVALUATION ({device})")
    print("=" * 115)

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    models_to_test = {
        "IndicXlit-A0": os.path.join(MODELS_DIR, "multilingual_scaling_best.pt"),
        "ValiMeli-A1-MT": os.path.join(MODELS_DIR, "multilingual_multitask_scaling_best.pt"),
        "ValiMeli-A2-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt"),
        "ValiMeli-A3-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt"),
        "ValiMeli-A5-PanIndic": os.path.join(MODELS_DIR, "multilingual_multitask_a5_best.pt"),
        "Pulli-Pro": os.path.join(MODELS_DIR, "pulli_pro_flagship_best.pt")
    }


    loaded_models = {}
    for name, path in models_to_test.items():
        m, s_v, t_v = load_inference_model(path, device=device)
        if m is not None:
            loaded_models[name] = (m, s_v, t_v)
            print(f"  ✓ Loaded Model: {name}")

    lang_codes = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]
    lang_names = {
        "ta-IN": "Tamil", "ml-IN": "Malayalam", "te-IN": "Telugu", "kn-IN": "Kannada",
        "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "mr-IN": "Marathi"
    }
    strata = ["Core_Vocab", "Phonological_Stress", "Contextual_Phrase", "Named_Entity"]

    results_by_lang = {m: {l: [0, 0] for l in lang_codes} for m in loaded_models}
    results_by_stratum = {m: {s: [0, 0] for s in strata} for m in loaded_models}

    items_to_eval = [(it["roman"], it["lang_code"]) for it in benchmark]

    for m_name, (m, sv, tv) in loaded_models.items():
        t0 = time.time()
        print(f"\n -> Evaluating {m_name} across {len(benchmark):,d} samples...", end=" ", flush=True)
        preds = batch_transliterate_inputs(m, sv, tv, items_to_eval, device=device, batch_size=256)
        elapsed = time.time() - t0
        print(f"Done in {elapsed:.2f}s ({len(preds)/elapsed:.0f} samples/sec)")

        for item, pred in zip(benchmark, preds):
            lang = item["lang_code"]
            target = item["proposed_target"]
            stratum = item["stratum"]
            matched = is_match(pred, target)

            results_by_lang[m_name][lang][1] += 1
            results_by_stratum[m_name][stratum][1] += 1
            if matched:
                results_by_lang[m_name][lang][0] += 1
                results_by_stratum[m_name][stratum][0] += 1

        corr = sum(results_by_lang[m_name][l][0] for l in lang_codes)
        tot = len(benchmark)
        print(f"    ✅ {m_name} Score: Overall={corr}/{tot} ({(corr/tot)*100:.2f}%)")

    # Format Scorecards
    lines = []
    lines.append("=" * 115)
    lines.append(f" 🏆 OFFICIAL 5,000-SAMPLE PAN-INDIC BENCHMARK SCORECARD (625 PER LANGUAGE)")
    lines.append("=" * 115)
    header = f"{'Language':<14} | {'Total':<6} | " + " | ".join(f"{m:<16}" for m in loaded_models.keys())
    lines.append(header)
    lines.append("-" * len(header))

    totals = {m: [0, 0] for m in loaded_models}
    for l in lang_codes:
        lname = lang_names.get(l, l)
        c_tot = sum(1 for x in benchmark if x["lang_code"] == l)
        row = [f"{lname:<14}", f"{c_tot:<6}"]
        for m in loaded_models.keys():
            c, t = results_by_lang[m][l]
            totals[m][0] += c
            totals[m][1] += t
            pct = (c / max(t, 1)) * 100
            row.append(f"{pct:>5.1f}% ({c:>3}/{t:>3})")
        lines.append(" | ".join(row))

    lines.append("-" * len(header))
    tot_row = [f"{'OVERALL':<14}", f"{len(benchmark):<6}"]
    for m in loaded_models.keys():
        c, t = totals[m]
        pct = (c / max(t, 1)) * 100
        tot_row.append(f"{pct:>5.1f}% ({c:>4}/{t:>4})")
    lines.append(" | ".join(tot_row))
    lines.append("=" * len(header))

    # Stratified Breakdown
    lines.append("\n" + "=" * 115)
    lines.append(f" 🔬 STRATIFIED SCORECARD BY LINGUISTIC CHALLENGE (5,000 SAMPLES)")
    lines.append("=" * 115)
    s_header = f"{'Stratum Category':<28} | {'Total':<6} | " + " | ".join(f"{m:<16}" for m in loaded_models.keys())
    lines.append(s_header)
    lines.append("-" * len(s_header))
    for s in strata:
        s_tot = sum(1 for x in benchmark if x["stratum"] == s)
        s_row = [f"{s:<28}", f"{s_tot:<6}"]
        for m in loaded_models.keys():
            c, t = results_by_stratum[m][s]
            pct = (c / max(t, 1)) * 100 if t > 0 else 0.0
            s_row.append(f"{pct:>5.1f}% ({c:>4}/{t:>4})")
        lines.append(" | ".join(s_row))
    lines.append("=" * len(s_header))

    report = "\n".join(lines)
    print("\n" + report)

    # Save to file
    with open(OUTPUT_SCORECARD_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n📄 Saved Official 5,000-Sample Scorecard to: {OUTPUT_SCORECARD_TXT}")

if __name__ == "__main__":
    run_5k_evaluation()
