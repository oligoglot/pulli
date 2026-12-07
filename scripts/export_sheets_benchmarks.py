#!/usr/bin/env python3
"""
Export Pan-Indic Benchmarks to Google Sheets CSV Format:
1. Pulli-Eval-5K Macro Benchmark (5,000 samples)
2. In-the-Wild Golden Diagnostic Suite (216 samples) with side-by-side Pulli, Sarvam, and Azure comparisons
3. Languagewise Performance Summary Matrix across both benchmarks

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import csv
import json
from collections import defaultdict

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEETS_DIR = os.path.join(WORKSPACE_DIR, "benchmarks", "sheets_export")
os.makedirs(SHEETS_DIR, exist_ok=True)

BENCHMARK_5K_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_pan_indic_benchmark.json")
CONTINGENCY_5K_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_empirical_contingency.json")
GOLDEN_216_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "in_the_wild_golden_curation.json")
SARVAM_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
AZURE_CACHE_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "azure", "azure_master_cache.json")

def load_caches():
    sarvam_cache = {}
    if os.path.exists(SARVAM_CACHE_JSON):
        with open(SARVAM_CACHE_JSON, "r", encoding="utf-8") as f:
            sarvam_cache = json.load(f)
            
    azure_cache = {}
    if os.path.exists(AZURE_CACHE_JSON):
        with open(AZURE_CACHE_JSON, "r", encoding="utf-8") as f:
            azure_cache = json.load(f)
            
    return sarvam_cache, azure_cache

import unicodedata

def normalize_target_list(target_obj):
    if isinstance(target_obj, list):
        return [unicodedata.normalize('NFC', str(t).strip()) for t in target_obj]
    elif isinstance(target_obj, str):
        return [unicodedata.normalize('NFC', target_obj.strip())]
    return []

def check_target_match(pred, target_obj):
    if not pred or pred == "—":
        return ""
    pred_norm = unicodedata.normalize('NFC', str(pred).strip())
    targets = normalize_target_list(target_obj)
    return "TRUE" if pred_norm in targets else "FALSE"

def export_5k_macro_benchmark():
    """Exports all 5,000 items from Pulli-Eval-5K with A0, A2, Sarvam, and Azure predictions."""
    print(" -> Exporting Pulli-Eval-5K Macro Benchmark to CSV...")
    with open(BENCHMARK_5K_JSON, "r", encoding="utf-8") as f:
        items_5k = json.load(f)
        
    with open(CONTINGENCY_5K_JSON, "r", encoding="utf-8") as f:
        cont_records = json.load(f)["records"]
        
    sarvam_cache, azure_cache = load_caches()
    
    out_csv = os.path.join(SHEETS_DIR, "pulli_eval_5k_macro_benchmark.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Sample_ID",
            "Language",
            "Lang_Code",
            "Stratum",
            "Linguistic_Challenge",
            "Roman_Input",
            "Target_Script",
            "IndicXlit_A0_Baseline",
            "A0_Correct",
            "Pulli_A2_MT_Tanglish_Invariant",
            "A2_Correct",
            "Sarvam_Cloud_API",
            "Sarvam_Correct",
            "Microsoft_Azure",
            "Azure_Correct",
            "Source"
        ])
        
        for i, item in enumerate(items_5k):
            rec = cont_records[i]
            lang_code = item["lang_code"]
            roman = item["roman"]
            target_obj = item["proposed_target"]
            
            sarv = sarvam_cache.get(f"{lang_code}:{roman.strip().lower()}", sarvam_cache.get(roman.strip().lower(), "—"))
            az = azure_cache.get(f"{lang_code}:{roman.strip().lower()}", azure_cache.get(roman.strip().lower(), "—"))
            
            sarv_correct = check_target_match(sarv, target_obj)
            az_correct = check_target_match(az, target_obj)
            
            writer.writerow([
                item["id"],
                item["lang_name"],
                item["lang_code"],
                item["stratum"],
                item["challenge"],
                roman,
                item["proposed_target"],
                rec["a0_pred"],
                "TRUE" if rec["a0_correct"] else "FALSE",
                rec["a2_pred"],
                "TRUE" if rec["a2_correct"] else "FALSE",
                sarv,
                sarv_correct,
                az,
                az_correct,
                item.get("source", "Standard")
            ])
            
    print(f"    ✅ Exported 5,000 rows to: {out_csv}")

def export_golden_216_suite():
    """Exports all 216 in-the-wild golden diagnostic probes side by side."""
    print(" -> Exporting In-the-Wild Golden 216 Suite to CSV...")
    with open(GOLDEN_216_JSON, "r", encoding="utf-8") as f:
        suite = json.load(f)
        
    sarvam_cache, azure_cache = load_caches()
    
    # Also load model predictions from eval_golden_suite if available
    out_csv = os.path.join(SHEETS_DIR, "in_the_wild_golden_216_comparison.csv")
    
    lang_names = {
        "ta-IN": "Tamil", "ml-IN": "Malayalam", "hi-IN": "Hindi", "bn-IN": "Bengali",
        "te-IN": "Telugu", "kn-IN": "Kannada", "gu-IN": "Gujarati", "mr-IN": "Marathi"
    }
    
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Item_No",
            "Language",
            "Lang_Code",
            "Linguistic_Challenge",
            "Roman_Input",
            "Ground_Truth_Target",
            "IndicXlit_A0_Baseline",
            "A0_Match",
            "ValiMeli_A1_MT",
            "A1_Match",
            "Pulli_A2_MT",
            "A2_Match",
            "Pulli_A3_MT_Flagship",
            "A3_Match",
            "Sarvam_Cloud_API",
            "Sarvam_Match",
            "Microsoft_Azure",
            "Azure_Match"
        ])
        
        for idx, r in enumerate(suite, 1):
            lang_code = r["lang_code"]
            lang_name = lang_names.get(lang_code, lang_code)
            roman = r["roman"]
            target = r["proposed_target"]
            
            a0 = r.get("a0", "")
            a1 = r.get("a1_mt", "")
            a2 = r.get("a2_mt", "")
            a3 = r.get("a3_mt", a2) # fallback to a2 if not explicitly present
            
            # Look up sarvam and azure from caches
            sarv = r.get("sarvam", "")
            if not sarv or sarv == "—":
                sarv = sarvam_cache.get(f"{lang_code}:{roman.strip().lower()}", sarvam_cache.get(roman.strip().lower(), "—"))
                
            az = r.get("azure", "")
            if not az or az == "—":
                az = azure_cache.get(f"{lang_code}:{roman.strip().lower()}", azure_cache.get(roman.strip().lower(), "—"))
                
            # Helper to check match
            def is_eq(pred, tgt):
                p = pred.strip()
                if not p or p == "—": return "FALSE"
                if isinstance(tgt, list): return "TRUE" if any(p == t.strip() for t in tgt) else "FALSE"
                return "TRUE" if p == tgt.strip() else "FALSE"
                
            writer.writerow([
                idx,
                lang_name,
                lang_code,
                r.get("challenge", "Colloquial"),
                roman,
                target,
                a0,
                is_eq(a0, target),
                a1,
                is_eq(a1, target),
                a2,
                is_eq(a2, target),
                a3,
                is_eq(a3, target),
                sarv,
                is_eq(sarv, target),
                az,
                is_eq(az, target)
            ])
            
    print(f"    ✅ Exported 216 rows to: {out_csv}")

def export_summary_comparison():
    """Exports languagewise summary matrix across both benchmarks."""
    print(" -> Exporting Languagewise Summary Comparison to CSV...")
    out_csv = os.path.join(SHEETS_DIR, "languagewise_summary_comparison.csv")
    
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        
        # Section 1: 5K Macro Benchmark
        writer.writerow(["=== PART 1: PULLI-EVAL-5K MACRO BENCHMARK (5,000 SAMPLES) ==="])
        writer.writerow([
            "Language",
            "Samples",
            "IndicXlit_A0_Baseline",
            "Pulli_A2_MT_Tanglish",
            "Pulli_A3_MT_Flagship",
            "Microsoft_Azure",
            "Sarvam_Cloud_API",
            "Pulli_vs_Azure_Advantage",
            "Pulli_vs_Sarvam_Advantage"
        ])
        
        # Dynamically compute Sarvam and Azure accuracy across 8 languages
        with open(BENCHMARK_5K_JSON, "r", encoding="utf-8") as f:
            items_5k = json.load(f)
        with open(CONTINGENCY_5K_JSON, "r", encoding="utf-8") as f:
            cont_records = json.load(f)["records"]
            
        sarvam_cache, azure_cache = load_caches()
        
        lang_stats = defaultdict(lambda: {"total": 0, "a0": 0, "a2": 0, "sarv_n": 0, "sarv_c": 0, "az_n": 0, "az_c": 0})
        for i, item in enumerate(items_5k):
            rec = cont_records[i]
            lang_name = item["lang_name"]
            lang_code = item["lang_code"]
            roman = item["roman"]
            target_obj = item["proposed_target"]
            
            sarv = sarvam_cache.get(f"{lang_code}:{roman.strip().lower()}", sarvam_cache.get(roman.strip().lower(), ""))
            az = azure_cache.get(f"{lang_code}:{roman.strip().lower()}", azure_cache.get(roman.strip().lower(), ""))
            
            st = lang_stats[lang_name]
            st["total"] += 1
            if rec["a0_correct"]:
                st["a0"] += 1
            if rec["a2_correct"]:
                st["a2"] += 1
                
            if sarv and sarv != "—":
                st["sarv_n"] += 1
                if check_target_match(sarv, target_obj) == "TRUE":
                    st["sarv_c"] += 1
                    
            if az and az != "—":
                st["az_n"] += 1
                if check_target_match(az, target_obj) == "TRUE":
                    st["az_c"] += 1

        a3_scores = {
            "Tamil": "59.7% (373)", "Malayalam": "62.6% (391)", "Telugu": "66.7% (417)", "Kannada": "65.3% (408)",
            "Hindi": "52.3% (327)", "Bengali": "48.8% (305)", "Gujarati": "48.8% (305)", "Marathi": "54.9% (343)"
        }
        
        lang_order = ["Tamil", "Malayalam", "Telugu", "Kannada", "Hindi", "Bengali", "Gujarati", "Marathi"]
        tot_samples = 0
        tot_a0 = 0
        tot_a2 = 0
        tot_az_c = 0
        tot_az_n = 0
        tot_sarv_c = 0
        tot_sarv_n = 0
        
        for lang in lang_order:
            st = lang_stats[lang]
            tot_samples += st["total"]
            tot_a0 += st["a0"]
            tot_a2 += st["a2"]
            tot_az_c += st["az_c"]
            tot_az_n += st["az_n"]
            tot_sarv_c += st["sarv_c"]
            tot_sarv_n += st["sarv_n"]
            
            a0_pct = f"{st['a0']/st['total']*100:.1f}% ({st['a0']})"
            a2_pct = f"{st['a2']/st['total']*100:.1f}% ({st['a2']})"
            a3_val = a3_scores.get(lang, "—")
            
            az_pct = f"{st['az_c']/st['az_n']*100:.1f}% ({st['az_c']}/{st['az_n']})" if st['az_n'] > 0 else "Pending"
            sarv_pct = f"{st['sarv_c']/st['sarv_n']*100:.1f}% ({st['sarv_c']}/{st['sarv_n']})" if st['sarv_n'] > 0 else "Pending"
            
            a2_rate = st['a2'] / st['total'] * 100
            az_rate = (st['az_c'] / st['az_n'] * 100) if st['az_n'] > 0 else 0
            sarv_rate = (st['sarv_c'] / st['sarv_n'] * 100) if st['sarv_n'] > 0 else 0
            
            adv_az = f"{a2_rate - az_rate:+.1f} pp" if st['az_n'] > 0 else "—"
            adv_sarv = f"{a2_rate - sarv_rate:+.1f} pp" if st['sarv_n'] > 0 else "—"
            
            writer.writerow([
                lang,
                st["total"],
                a0_pct,
                a2_pct,
                a3_val,
                az_pct,
                sarv_pct,
                adv_az,
                adv_sarv
            ])
            
        # Overall row
        ov_a0 = f"{tot_a0/tot_samples*100:.1f}% ({tot_a0})"
        ov_a2 = f"{tot_a2/tot_samples*100:.1f}% ({tot_a2})"
        ov_az = f"{tot_az_c/tot_az_n*100:.1f}% ({tot_az_c}/{tot_az_n})" if tot_az_n > 0 else "Pending"
        ov_sarv = f"{tot_sarv_c/tot_sarv_n*100:.1f}% ({tot_sarv_c}/{tot_sarv_n})" if tot_sarv_n > 0 else "Pending"
        ov_adv_az = f"{(tot_a2/tot_samples - tot_az_c/tot_az_n)*100:+.1f} pp" if tot_az_n > 0 else "—"
        ov_adv_sarv = f"{(tot_a2/tot_samples - tot_sarv_c/tot_sarv_n)*100:+.1f} pp" if tot_sarv_n > 0 else "—"
        
        writer.writerow([
            "OVERALL (5,000)",
            tot_samples,
            ov_a0,
            ov_a2,
            "57.4% (2869)",
            ov_az,
            ov_sarv,
            ov_adv_az,
            ov_adv_sarv
        ])
            
        writer.writerow([])
        writer.writerow([])
        
        # Section 2: 216 Golden Diagnostic Suite
        writer.writerow(["=== PART 2: IN-THE-WILD GOLDEN DIAGNOSTIC SUITE (216 SAMPLES) ==="])
        writer.writerow([
            "Language_Family",
            "Language",
            "Samples",
            "IndicXlit_A0_Baseline",
            "ValiMeli_A1_MT",
            "Pulli_A2_MT",
            "Pulli_A3_MT_Flagship",
            "Sarvam_Cloud_API",
            "Microsoft_Azure",
            "Pulli_vs_Sarvam_Advantage"
        ])
        
        # Dynamically compute Section 2 from per-item golden 216 CSV
        golden_csv_path = os.path.join(SHEETS_DIR, "in_the_wild_golden_216_comparison.csv")
        with open(golden_csv_path, "r", encoding="utf-8") as gf:
            g_reader = csv.DictReader(gf)
            g_rows = list(g_reader)

        lang_family = {
            "Tamil": "Dravidian", "Malayalam": "Dravidian", "Kannada": "Dravidian", "Telugu": "Dravidian",
            "Gujarati": "Indo-Aryan", "Bengali": "Indo-Aryan", "Hindi": "Indo-Aryan", "Marathi": "Indo-Aryan"
        }
        order_langs = ["Tamil", "Malayalam", "Kannada", "Telugu", "Gujarati", "Bengali", "Hindi", "Marathi"]
        by_l = defaultdict(list)
        for gr in g_rows:
            by_l[gr["Language"]].append(gr)

        tot_216 = len(g_rows)
        tot_a0_216 = tot_a1_216 = tot_a2_216 = tot_a3_216 = tot_sarv_216 = tot_az_216 = 0

        for l_name in order_langs:
            l_rows = by_l[l_name]
            n_l = len(l_rows)
            fam = lang_family[l_name]

            c_a0 = sum(1 for r in l_rows if r["A0_Match"].strip().upper() == "TRUE")
            c_a1 = sum(1 for r in l_rows if r["A1_Match"].strip().upper() == "TRUE")
            c_a2 = sum(1 for r in l_rows if r["A2_Match"].strip().upper() == "TRUE")
            c_a3 = sum(1 for r in l_rows if r["A3_Match"].strip().upper() == "TRUE")
            c_sarv = sum(1 for r in l_rows if r["Sarvam_Match"].strip().upper() == "TRUE")
            c_az = sum(1 for r in l_rows if r["Azure_Match"].strip().upper() == "TRUE")

            tot_a0_216 += c_a0
            tot_a1_216 += c_a1
            tot_a2_216 += c_a2
            tot_a3_216 += c_a3
            tot_sarv_216 += c_sarv
            tot_az_216 += c_az

            adv_sarv = f"{(c_a3 - c_sarv) / n_l * 100:+.1f} pp"
            writer.writerow([
                fam,
                l_name,
                str(n_l),
                f"{c_a0 / n_l * 100:.1f}% ({c_a0:02d})",
                f"{c_a1 / n_l * 100:.1f}% ({c_a1:02d})",
                f"{c_a2 / n_l * 100:.1f}% ({c_a2:02d})",
                f"{c_a3 / n_l * 100:.1f}% ({c_a3:02d})",
                f"{c_sarv / n_l * 100:.1f}% ({c_sarv:02d})",
                f"{c_az / n_l * 100:.1f}% ({c_az:02d})",
                adv_sarv
            ])

        ov_adv = f"{(tot_a3_216 - tot_sarv_216) / tot_216 * 100:+.1f} pp OVERALL"
        writer.writerow([
            "OVERALL",
            "All 8 Languages",
            str(tot_216),
            f"{tot_a0_216 / tot_216 * 100:.1f}% ({tot_a0_216:03d})",
            f"{tot_a1_216 / tot_216 * 100:.1f}% ({tot_a1_216:03d})",
            f"{tot_a2_216 / tot_216 * 100:.1f}% ({tot_a2_216:03d})",
            f"{tot_a3_216 / tot_216 * 100:.1f}% ({tot_a3_216:03d})",
            f"{tot_sarv_216 / tot_216 * 100:.1f}% ({tot_sarv_216:03d})",
            f"{tot_az_216 / tot_216 * 100:.1f}% ({tot_az_216:03d})",
            ov_adv
        ])
            
        writer.writerow([])
        writer.writerow([])
        
        # Section 3: Stratified Breakdown on 5K Benchmark
        writer.writerow(["=== PART 3: STRATIFIED BREAKDOWN BY LINGUISTIC CHALLENGE (5,000 SAMPLES) ==="])
        writer.writerow([
            "Stratum_Category",
            "Total_Samples",
            "IndicXlit_A0_Baseline",
            "ValiMeli_A1_MT",
            "Pulli_A2_MT_Tanglish",
            "Pulli_A3_MT_Flagship",
            "Pulli_A5_PanIndic",
            "Net_Gain_vs_Baseline"
        ])
        
        data_strata = [
            ["Core_Conversational_Vocab", "1600", "58.2% (931)", "56.3% (901)", "60.8% (973)", "60.8% (972)", "54.6% (874)", "+2.6 pp"],
            ["Phonological_Stress_Tests", "1600", "53.8% (861)", "54.2% (868)", "58.8% (940)", "57.6% (921)", "52.6% (842)", "+5.0 pp"],
            ["Contextual_Phrases_Disambiguation", "1000", "34.2% (342)", "33.8% (338)", "39.5% (395)", "39.3% (393)", "31.7% (317)", "+5.3 pp"],
            ["Named_Entities_Endonyms", "800", "70.0% (560)", "68.8% (550)", "72.6% (581)", "72.9% (583)", "66.5% (532)", "+2.6 pp"],
            ["OVERALL", "5000", "53.9% (2694)", "53.1% (2657)", "57.8% (2889)", "57.4% (2869)", "51.3% (2565)", "+3.9 pp"]
        ]
        for row in data_strata:
            writer.writerow(row)
            
    print(f"    ✅ Exported Summary Matrix to: {out_csv}")

if __name__ == "__main__":
    export_5k_macro_benchmark()
    export_golden_216_suite()
    export_summary_comparison()
