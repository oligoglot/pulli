#!/usr/bin/env python3
"""
Generates itemized per-sample comparison tables (Markdown and JSON)
comparing:
  1. IndicXlit-A0 (3.2M baseline)
  2. ValiMeli-A1-MT (Academic Precision)
  3. ValiMeli-A2-MT (Tanglish Invariant)
  4. Sarvam AI (Cloud API)
Against Ground Truth targets from the official holdout test sets.
"""

import os
import sys
import json
import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VALIMELI_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli")
DATA_DIR = os.path.join(VALIMELI_DIR, "scratch", "valimeli", "data")
CACHE_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")

sys.path.insert(0, os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam"))
from benchmark_cached_sarvam_comparison import InferenceTransformer, MultilingualVocab, ModelEvaluator

with open(CACHE_FILE, "r", encoding="utf-8") as f:
    sarvam_cache = json.load(f)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CKPTS = {
    "a0": os.path.join(VALIMELI_DIR, "scratch", "valimeli", "runs", "multilingual_scaling_best.pt"),
    "a1_mt": os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_scaling_best.pt"),
    "a2_mt": os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_a2_best.pt"),
}

evaluators = {k: ModelEvaluator(path, device, k) for k, path in CKPTS.items()}

for lang_iso, lang_prefix, lang_code in [("tam", "__ta__", "ta-IN"), ("mal", "__ml__", "ml-IN")]:
    gt_map = {}
    gt_path = os.path.join(DATA_DIR, f"extracted_{lang_iso}", f"{lang_iso}_test.json")
    if os.path.exists(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                r = (obj.get("english word") or obj.get("roman") or "").strip().lower()
                n = (obj.get("native word") or obj.get("indic") or "").strip()
                s = obj.get("source", "native")
                if r and n:
                    gt_map[r] = (n, s)
                    
    matched_keys = [k for k in sarvam_cache.keys() if k.startswith(f"{lang_code}:")]
    words = [k.split(":", 1)[1].strip().lower() for k in matched_keys if k.split(":", 1)[1].strip().lower() in gt_map]
    
    a0_preds = evaluators["a0"].transliterate_batch(words, lang_prefix)
    a1_preds = evaluators["a1_mt"].transliterate_batch(words, lang_prefix)
    a2_preds = evaluators["a2_mt"].transliterate_batch(words, lang_prefix)
    
    rows = []
    for i, w in enumerate(words):
        gt, src = gt_map[w]
        sarv = sarvam_cache.get(f"{lang_code}:{w}", "")
        rows.append({
            "roman": w,
            "ground_truth": gt,
            "source_type": src,
            "a0_baseline": a0_preds[i],
            "a1_mt_academic": a1_preds[i],
            "a2_mt_tanglish": a2_preds[i],
            "sarvam_cloud": sarv,
            "a0_match": (a0_preds[i].strip() == gt.strip()),
            "a1_match": (a1_preds[i].strip() == gt.strip()),
            "a2_match": (a2_preds[i].strip() == gt.strip()),
            "sarvam_match": (sarv.strip() == gt.strip())
        })
        
    out_json = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", f"{lang_iso}_sample_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        
    out_md = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", f"{lang_iso}_sample_comparison.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Itemized Side-by-Side Benchmark Inspection: {lang_code} ({len(rows)} Samples)\n\n")
        f.write("| # | Roman Input | Ground Truth (Target) | Category | IndicXlit-A0 | ValiMeli-A1-MT | ValiMeli-A2-MT | Sarvam Cloud API | Notes / Pathology |\n")
        f.write("| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for idx, r in enumerate(rows, 1):
            notes = []
            if r["sarvam_match"]:
                notes.append("Sarvam OK")
            else:
                if r["sarvam_cloud"] == "[ERROR]" or "http" in r["sarvam_cloud"].lower():
                    notes.append("Sarvam API Fail")
                elif len(r["sarvam_cloud"]) > len(r["ground_truth"]) + 3:
                    notes.append("Sarvam Semantic Translation / Hallucination")
                else:
                    notes.append("Sarvam Mismatch")
            if r["a1_match"] and not r["a0_match"]:
                notes.append("A1 Fixed A0")
            if r["a2_match"] and not r["a1_match"]:
                notes.append("A2 Invariant")
            if not r["a1_match"] and not r["a0_match"] and not r["a2_match"]:
                notes.append("All Models Missed Target")
            note_str = "; ".join(notes)
            
            f.write(f"| {idx} | `{r['roman']}` | **{r['ground_truth']}** | {r['source_type']} | {r['a0_baseline']} | {r['a1_mt_academic']} | {r['a2_mt_tanglish']} | {r['sarvam_cloud']} | {note_str} |\n")
            
    print(f"⭐ Generated {lang_iso.upper()} comparison table ({len(rows)} samples): {out_md}")

if __name__ == "__main__":
    pass
