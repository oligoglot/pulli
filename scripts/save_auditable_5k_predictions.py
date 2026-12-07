#!/usr/bin/env python3
"""
Compute and Save Auditable 5K Per-Item Predictions and Exact Contingencies
==========================================================================
Re-runs A1 and A3 model decodings on the 5,000-item Pulli-Eval-5K benchmark,
generates the Champion system predictions per sample, verifies all column totals,
computes exact paired McNemar statistics (including Champion vs Azure), and exports:
  1. benchmarks/sheets_export/pulli_eval_5k_macro_benchmark.csv (with all per-item columns)
  2. benchmarks/pulli_eval_5k_empirical_contingency.json (enriched with all models and 2x2 matrices)
"""

import os
import sys
import json
import csv
import time
import math
import unicodedata
from collections import defaultdict
from typing import Dict, List, Any, Tuple

import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import load_inference_model
from benchmarks.eval_5k_pan_indic_benchmark import batch_transliterate_inputs

BENCH_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_pan_indic_benchmark.json")
CONT_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_empirical_contingency.json")
EXISTING_CSV = os.path.join(WORKSPACE_DIR, "benchmarks", "sheets_export", "pulli_eval_5k_macro_benchmark.csv")
OUT_CSV = os.path.join(WORKSPACE_DIR, "benchmarks", "sheets_export", "pulli_eval_5k_macro_benchmark.csv")

A1_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "a1_5k_preds.json")
A3_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "a3_5k_preds.json")

def robust_is_match(pred: str, target_obj: Any) -> bool:
    """NFC-normalized exact match check against single string, list, or slash-separated target."""
    if not pred or pred == "—":
        return False
    p = unicodedata.normalize("NFC", str(pred).strip())
    if isinstance(target_obj, list):
        targets = [unicodedata.normalize("NFC", str(t).strip()) for t in target_obj]
    elif " / " in str(target_obj):
        targets = [unicodedata.normalize("NFC", str(t).strip()) for t in str(target_obj).split(" / ")]
    else:
        targets = [unicodedata.normalize("NFC", str(target_obj).strip())]
    return p in targets

from scipy.stats import binomtest

def exact_mcnemar_p_value(b: int, c: int) -> float:
    """Computes exact two-tailed binomial p-value for discordant pairs b and c using scipy.stats.binomtest."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    res = binomtest(k, n, 0.5, alternative='two-sided')
    return float(res.pvalue)

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    
    print("1. Loading benchmark items and existing data...")
    with open(BENCH_JSON, "r", encoding="utf-8") as f:
        bench = json.load(f)
    print(f"Loaded {len(bench)} benchmark items.")
    
    with open(CONT_JSON, "r", encoding="utf-8") as f:
        cont_data = json.load(f)
    cont_records = cont_data.get("records", [])
    print(f"Loaded {len(cont_records)} existing contingency records.")
    
    # Read Sarvam and Azure predictions directly from master caches
    SARVAM_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
    AZURE_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "azure", "azure_master_cache.json")
    
    with open(SARVAM_CACHE_JSON, "r", encoding="utf-8") as f:
        sarvam_cache = json.load(f)
    with open(AZURE_CACHE_JSON, "r", encoding="utf-8") as f:
        azure_cache = json.load(f)
        
    sarvam_preds = []
    azure_preds = []
    for it in bench:
        lc = it["lang_code"]
        r = it["roman"].strip().lower()
        sarvam_preds.append(sarvam_cache.get(f"{lc}:{r}", sarvam_cache.get(r, "—")))
        azure_preds.append(azure_cache.get(f"{lc}:{r}", azure_cache.get(r, "—")))
            
    assert len(sarvam_preds) == 5000, f"Expected 5000 Sarvam preds, got {len(sarvam_preds)}"
    assert len(azure_preds) == 5000, f"Expected 5000 Azure preds, got {len(azure_preds)}"
    
    items = [(it["roman"], it["lang_code"]) for it in bench]
    
    # 2. Decode A3 (or load from cache if available)
    if os.path.exists(A3_CACHE_JSON):
        print("Loading cached A3 predictions...")
        with open(A3_CACHE_JSON, "r", encoding="utf-8") as f:
            preds_a3 = json.load(f)
    else:
        a3_path = os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_a3_best.pt")
        print("Loading A3 model...")
        m3, s3, t3 = load_inference_model(a3_path, device=device)
        t0 = time.time()
        preds_a3 = batch_transliterate_inputs(m3, s3, t3, items, device=device, batch_size=256)
        print(f"Decoded A3 in {time.time()-t0:.2f}s")
        with open(A3_CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(preds_a3, f, ensure_ascii=False)
    
    # 3. Decode A1 (or load from cache if available)
    if os.path.exists(A1_CACHE_JSON):
        print("Loading cached A1 predictions...")
        with open(A1_CACHE_JSON, "r", encoding="utf-8") as f:
            preds_a1 = json.load(f)
    else:
        a1_path = os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_scaling_best.pt")
        print("Loading A1 model...")
        m1, s1, t1 = load_inference_model(a1_path, device=device)
        t0 = time.time()
        preds_a1 = batch_transliterate_inputs(m1, s1, t1, items, device=device, batch_size=256)
        print(f"Decoded A1 in {time.time()-t0:.2f}s")
        with open(A1_CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(preds_a1, f, ensure_ascii=False)
    
    # 4. Process all samples
    dravidian_langs = {"ta-IN", "ml-IN", "te-IN", "kn-IN"}
    
    enriched_records = []
    
    # Counters for accuracy verification
    acc_counts = defaultdict(int)
    lang_counts = defaultdict(lambda: defaultdict(int))
    
    for i in range(5000):
        b_it = bench[i]
        c_rec = cont_records[i]
        
        target = b_it["proposed_target"]
        lang_code = b_it["lang_code"]
        
        a0_pred = c_rec["a0_pred"]
        a0_corr = robust_is_match(a0_pred, target)
        
        a2_pred = c_rec["a2_pred"]
        a2_corr = robust_is_match(a2_pred, target)
        
        a1_pred = preds_a1[i]
        a1_corr = robust_is_match(a1_pred, target)
        
        a3_pred = preds_a3[i]
        a3_corr = robust_is_match(a3_pred, target)
        
        # Adaptive Champion System routing:
        # Dravidian -> A3, Indo-Aryan -> A2
        if lang_code in dravidian_langs:
            champ_pred = a3_pred
            champ_corr = a3_corr
            champ_model = "A3"
        else:
            champ_pred = a2_pred
            champ_corr = a2_corr
            champ_model = "A2"
            
        sarv_pred = sarvam_preds[i]
        sarv_corr = robust_is_match(sarv_pred, target)
        
        az_pred = azure_preds[i]
        az_corr = robust_is_match(az_pred, target)
        
        # Accumulate
        acc_counts["a0"] += int(a0_corr)
        acc_counts["a1"] += int(a1_corr)
        acc_counts["a2"] += int(a2_corr)
        acc_counts["a3"] += int(a3_corr)
        acc_counts["champ"] += int(champ_corr)
        acc_counts["sarvam"] += int(sarv_corr)
        acc_counts["azure"] += int(az_corr)
        
        lang_counts[lang_code]["a0"] += int(a0_corr)
        lang_counts[lang_code]["a1"] += int(a1_corr)
        lang_counts[lang_code]["a2"] += int(a2_corr)
        lang_counts[lang_code]["a3"] += int(a3_corr)
        lang_counts[lang_code]["champ"] += int(champ_corr)
        lang_counts[lang_code]["sarvam"] += int(sarv_corr)
        lang_counts[lang_code]["azure"] += int(az_corr)
        lang_counts[lang_code]["total"] += 1
        
        rec = {
            "idx": i,
            "id": b_it.get("id", f"sample_{i:04d}"),
            "lang_name": b_it.get("lang_name", ""),
            "lang_code": lang_code,
            "stratum": b_it.get("stratum", ""),
            "challenge": b_it.get("challenge", ""),
            "roman": b_it["roman"],
            "target": target,
            "source": b_it.get("source", "Standard"),
            "a0_pred": a0_pred,
            "a0_correct": a0_corr,
            "a1_pred": a1_pred,
            "a1_correct": a1_corr,
            "a2_pred": a2_pred,
            "a2_correct": a2_corr,
            "a3_pred": a3_pred,
            "a3_correct": a3_corr,
            "champ_pred": champ_pred,
            "champ_correct": champ_corr,
            "champ_model": champ_model,
            "sarvam_pred": sarv_pred,
            "sarvam_correct": sarv_corr,
            "azure_pred": az_pred,
            "azure_correct": az_corr
        }
        enriched_records.append(rec)
        
    print("\n=======================================================")
    print(" VERIFICATION OF OVERALL ACCURACIES (5,000 SAMPLES)")
    print("=======================================================")
    for sys_name, count in acc_counts.items():
        print(f"  {sys_name:<10}: {count:>4} / 5000 ({count/5000*100:.2f}%)")
        
    assert acc_counts["a0"] == 2694, f"A0 mismatch: {acc_counts['a0']}"
    assert acc_counts["a1"] == 2657, f"A1 mismatch: {acc_counts['a1']}"
    assert acc_counts["a2"] == 2889, f"A2 mismatch: {acc_counts['a2']}"
    assert acc_counts["a3"] == 2869, f"A3 mismatch: {acc_counts['a3']}"
    assert acc_counts["champ"] == 2929, f"Champion mismatch: {acc_counts['champ']}"
    assert acc_counts["azure"] == 2918, f"Azure mismatch: {acc_counts['azure']}"
    assert acc_counts["sarvam"] == 1897, f"Sarvam mismatch: {acc_counts['sarvam']}"
    print("  >>> ALL 7 SYSTEM TOTALS VERIFIED TO THE EXACT INTEGER! <<<")
    
    # 5. Compute Paired McNemar Contingencies
    def compute_contingency(name1: str, name2: str, pred_key1: str, pred_key2: str):
        summary = {}
        # Per language
        for lc in ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]:
            recs = [r for r in enriched_records if r["lang_code"] == lc]
            a = sum(1 for r in recs if r[pred_key1] and r[pred_key2])
            b = sum(1 for r in recs if r[pred_key1] and not r[pred_key2])
            c = sum(1 for r in recs if not r[pred_key1] and r[pred_key2])
            d = sum(1 for r in recs if not r[pred_key1] and not r[pred_key2])
            p_val = exact_mcnemar_p_value(b, c)
            summary[lc] = {
                "n": len(recs), "a": a, "b": b, "c": c, "d": d,
                "net_delta": b - c,
                "sys1_correct": a + b,
                "sys2_correct": a + c,
                "exact_p": p_val
            }
        # Overall
        a = sum(1 for r in enriched_records if r[pred_key1] and r[pred_key2])
        b = sum(1 for r in enriched_records if r[pred_key1] and not r[pred_key2])
        c = sum(1 for r in enriched_records if not r[pred_key1] and r[pred_key2])
        d = sum(1 for r in enriched_records if not r[pred_key1] and not r[pred_key2])
        p_val = exact_mcnemar_p_value(b, c)
        summary["OVERALL"] = {
            "n": len(enriched_records), "a": a, "b": b, "c": c, "d": d,
            "net_delta": b - c,
            "sys1_correct": a + b,
            "sys2_correct": a + c,
            "exact_p": p_val
        }
        return summary

    cont_champ_vs_azure = compute_contingency("Champion", "Azure", "champ_correct", "azure_correct")
    cont_a2_vs_azure = compute_contingency("A2", "Azure", "a2_correct", "azure_correct")
    cont_champ_vs_sarvam = compute_contingency("Champion", "Sarvam", "champ_correct", "sarvam_correct")
    cont_champ_vs_a0 = compute_contingency("Champion", "A0", "champ_correct", "a0_correct")
    
    print("\n=======================================================")
    print(" EXACT MCNEMAR PAIRWISE TEST RESULTS (5,000 SAMPLES)")
    print("=======================================================")
    ov_a2_az = cont_a2_vs_azure["OVERALL"]
    print(f"1. A2 vs Azure: b={ov_a2_az['b']}, c={ov_a2_az['c']}, net={ov_a2_az['net_delta']}, exact p = {ov_a2_az['exact_p']:.4f}")
    assert ov_a2_az["b"] == 490 and ov_a2_az["c"] == 519, f"A2 vs Azure discordant mismatch: b={ov_a2_az['b']}, c={ov_a2_az['c']}"
    
    ov_ch_az = cont_champ_vs_azure["OVERALL"]
    print(f"2. Champion vs Azure: b={ov_ch_az['b']}, c={ov_ch_az['c']}, net={ov_ch_az['net_delta']}, exact p = {ov_ch_az['exact_p']:.4f}")
    
    ov_ch_sr = cont_champ_vs_sarvam["OVERALL"]
    print(f"3. Champion vs Sarvam: b={ov_ch_sr['b']}, c={ov_ch_sr['c']}, net={ov_ch_sr['net_delta']}, exact p = {ov_ch_sr['exact_p']:.4e}")
    
    ov_ch_a0 = cont_champ_vs_a0["OVERALL"]
    print(f"4. Champion vs Baseline (A0): b={ov_ch_a0['b']}, c={ov_ch_a0['c']}, net={ov_ch_a0['net_delta']}, exact p = {ov_ch_a0['exact_p']:.4e}")
    
    print("\n--- Champion vs Azure Language Breakdown ---")
    for lc, st in cont_champ_vs_azure.items():
        if lc == "OVERALL": continue
        print(f"  {lc}: Champ={st['sys1_correct']}, Azure={st['sys2_correct']}, b={st['b']}, c={st['c']}, net={st['net_delta']:+d}, p={st['exact_p']:.4f}")
        
    # 6. Export Full Auditable CSV
    print(f"\nWriting full auditable CSV to {OUT_CSV}...")
    headers = [
        "Sample_ID", "Language", "Lang_Code", "Stratum", "Linguistic_Challenge",
        "Roman_Input", "Target_Script",
        "IndicXlit_A0_Baseline", "A0_Correct",
        "Pulli_A1_MT", "A1_Correct",
        "Pulli_A2_MT_Tanglish_Invariant", "A2_Correct",
        "Pulli_A3_MT_Flagship", "A3_Correct",
        "Pulli_Champion_System", "Champion_Correct",
        "Sarvam_Cloud_API", "Sarvam_Correct",
        "Microsoft_Azure", "Azure_Correct",
        "Source"
    ]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in enriched_records:
            writer.writerow([
                r["id"], r["lang_name"], r["lang_code"], r["stratum"], r["challenge"],
                r["roman"], r["target"],
                r["a0_pred"], "TRUE" if r["a0_correct"] else "FALSE",
                r["a1_pred"], "TRUE" if r["a1_correct"] else "FALSE",
                r["a2_pred"], "TRUE" if r["a2_correct"] else "FALSE",
                r["a3_pred"], "TRUE" if r["a3_correct"] else "FALSE",
                r["champ_pred"], "TRUE" if r["champ_correct"] else "FALSE",
                r["sarvam_pred"], "TRUE" if r["sarvam_correct"] else "FALSE",
                r["azure_pred"], "TRUE" if r["azure_correct"] else "FALSE",
                r["source"]
            ])
    print(f"  ✓ Exported 5,000 complete auditable rows to {OUT_CSV}")
    
    # 7. Update empirical contingency JSON
    full_contingency = {
        "contingency_summary_a0_vs_a2": cont_data.get("contingency_summary", {}),
        "contingency_summary_champ_vs_azure": cont_champ_vs_azure,
        "contingency_summary_a2_vs_azure": cont_a2_vs_azure,
        "contingency_summary_champ_vs_sarvam": cont_champ_vs_sarvam,
        "contingency_summary_champ_vs_a0": cont_champ_vs_a0,
        "records": enriched_records
    }
    with open(CONT_JSON, "w", encoding="utf-8") as f:
        json.dump(full_contingency, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved enriched contingency JSON with full records to {CONT_JSON}")

if __name__ == "__main__":
    main()
