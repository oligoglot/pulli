#!/usr/bin/env python3
"""
Empirical 2x2 Contingency Table and Paired McNemar Test Computation
across all 8 Indic Languages on Pulli-Eval-5K (5,000 samples)
Between IndicXlit-A0 and Pulli-A2 (ValiMeli-A2-MT).
"""

import os
import sys
import json
import time
from typing import Dict, List, Tuple

import torch
from scipy import stats

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import (
    load_inference_model,
    is_match,
)
from benchmarks.eval_5k_pan_indic_benchmark import batch_transliterate_inputs

BENCHMARK_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_pan_indic_benchmark.json")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
OUTPUT_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_empirical_contingency.json")

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Computing Empirical Contingency Matrix on {device} ===")

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    items_to_eval = [(it["roman"], it["lang_code"]) for it in benchmark]

    # Load A0
    print("Loading IndicXlit-A0...")
    a0_path = os.path.join(MODELS_DIR, "multilingual_scaling_best.pt")
    m0, s0, t0 = load_inference_model(a0_path, device=device)
    t_start = time.time()
    print("Decoding A0 across 5,000 samples...")
    preds_a0 = batch_transliterate_inputs(m0, s0, t0, items_to_eval, device=device, batch_size=256)
    print(f"A0 done in {time.time() - t_start:.1f}s")
    del m0, s0, t0
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Load A2
    print("Loading Pulli-A2 (ValiMeli-A2-MT)...")
    a2_path = os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt")
    m2, s2, t2 = load_inference_model(a2_path, device=device)
    t_start = time.time()
    print("Decoding A2 across 5,000 samples...")
    preds_a2 = batch_transliterate_inputs(m2, s2, t2, items_to_eval, device=device, batch_size=256)
    print(f"A2 done in {time.time() - t_start:.1f}s")
    del m2, s2, t2
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    lang_codes = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]
    lang_names = {
        "ta-IN": "Tamil", "ml-IN": "Malayalam", "te-IN": "Telugu", "kn-IN": "Kannada",
        "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "mr-IN": "Marathi"
    }

    results = {}
    paired_records = []

    for idx, (item, p0, p2) in enumerate(zip(benchmark, preds_a0, preds_a2)):
        l = item["lang_code"]
        tgt = item["proposed_target"]
        m0_ok = is_match(p0, tgt)
        m2_ok = is_match(p2, tgt)
        paired_records.append({
            "idx": idx,
            "lang_code": l,
            "roman": item["roman"],
            "target": tgt,
            "stratum": item["stratum"],
            "a0_pred": p0,
            "a0_correct": m0_ok,
            "a2_pred": p2,
            "a2_correct": m2_ok
        })

    # Compute contingency per language
    print("\n" + "=" * 110)
    print(f"{'Language':<12} | {'Total':<5} | {'A0':<11} | {'A2':<11} | {'Gain':<7} | {'a (both)':<8} | {'b (A2 only)':<11} | {'c (A0 only)':<11} | {'d (neither)':<11} | {'chi2':<7} | {'p-value':<9}")
    print("-" * 110)

    overall_a = overall_b = overall_c = overall_d = 0

    for l in lang_codes:
        l_recs = [r for r in paired_records if r["lang_code"] == l]
        n = len(l_recs)
        a = sum(1 for r in l_recs if r["a0_correct"] and r["a2_correct"])
        b = sum(1 for r in l_recs if not r["a0_correct"] and r["a2_correct"])
        c = sum(1 for r in l_recs if r["a0_correct"] and not r["a2_correct"])
        d = sum(1 for r in l_recs if not r["a0_correct"] and not r["a2_correct"])

        overall_a += a
        overall_b += b
        overall_c += c
        overall_d += d

        a0_acc = (a + c) / n * 100
        a2_acc = (a + b) / n * 100
        gain = a2_acc - a0_acc
        delta = b - c

        # Continuity-corrected McNemar
        if (b + c) > 0:
            chi2 = (abs(b - c) - 1)**2 / (b + c)
            # survival function for chi2 with 1 df
            p_val = stats.chi2.sf(chi2, df=1)
            # exact binomial two-tailed p-value
            binom_p = stats.binomtest(b, b + c, p=0.5).pvalue
        else:
            chi2 = 0.0
            p_val = 1.0
            binom_p = 1.0

        results[l] = {
            "name": lang_names[l],
            "n": n,
            "a": a, "b": b, "c": c, "d": d,
            "a0_correct": a + c, "a0_acc": a0_acc,
            "a2_correct": a + b, "a2_acc": a2_acc,
            "delta": delta, "gain_pp": gain,
            "discordant_total": b + c,
            "chi2": chi2,
            "p_val": p_val,
            "binom_p": binom_p
        }

        print(f"{lang_names[l]:<12} | {n:<5} | {a+c:>3} ({a0_acc:4.1f}%) | {a+b:>3} ({a2_acc:4.1f}%) | {gain:+5.1f} | {a:<8} | {b:<11} | {c:<11} | {d:<11} | {chi2:6.2f} | {p_val:.4e}")

    # Overall
    tot_n = len(paired_records)
    tot_a0 = overall_a + overall_c
    tot_a2 = overall_a + overall_b
    tot_gain = (tot_a2 - tot_a0) / tot_n * 100
    tot_chi2 = (abs(overall_b - overall_c) - 1)**2 / (overall_b + overall_c)
    tot_p = stats.chi2.sf(tot_chi2, df=1)
    tot_binom_p = stats.binomtest(overall_b, overall_b + overall_c, p=0.5).pvalue

    results["OVERALL"] = {
        "name": "OVERALL",
        "n": tot_n,
        "a": overall_a, "b": overall_b, "c": overall_c, "d": overall_d,
        "a0_correct": tot_a0, "a0_acc": tot_a0 / tot_n * 100,
        "a2_correct": tot_a2, "a2_acc": tot_a2 / tot_n * 100,
        "delta": overall_b - overall_c, "gain_pp": tot_gain,
        "discordant_total": overall_b + overall_c,
        "chi2": tot_chi2,
        "p_val": tot_p,
        "binom_p": tot_binom_p
    }

    print("-" * 110)
    print(f"{'OVERALL':<12} | {tot_n:<5} | {tot_a0:>4} ({tot_a0/tot_n*100:4.1f}%) | {tot_a2:>4} ({tot_a2/tot_n*100:4.1f}%) | {tot_gain:+5.1f} | {overall_a:<8} | {overall_b:<11} | {overall_c:<11} | {overall_d:<11} | {tot_chi2:6.2f} | {tot_p:.4e}")
    print("=" * 110)

    # Save summary and predictions
    output_data = {
        "contingency_summary": results,
        "records": paired_records
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved empirical paired predictions and contingency matrices to: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
