#!/usr/bin/env python3
"""
Official Pure Neural Checkpoint Benchmark Evaluator (Zero-Trie Mode)
====================================================================
Evaluates the raw sequence-to-sequence neural model generalization across:
  1. Golden-216 In-The-Wild Benchmark (`in_the_wild_golden_curation.json` / CSV)
  2. Aksharantar Holdout Benchmark (`aksharantar_50_holdout_comparison.csv`)
  3. Pulli-Eval-5K Pan-Indic Macro Benchmark (`pulli_eval_5k_pan_indic_benchmark.json`)

Strict Zero-Trie Policy:
  - Disables Tier-1 Trie
  - Disables Pragmatic Overlays
  - Disables Morphological Transducers
  - Disables Bigram Disambiguators
Directly measures the inductive bias and representation quality of the neural weights.

Models Evaluated:
  - IndicXlit-A0 (Academic Baseline)
  - ValiMeli-A1-MT (Academic Multi-Task)
  - ValiMeli-A2-MT (Tanglish Invariant)
  - ValiMeli-A3-MT (Target-Grounded Flagship)
  - ValiMeli-A5-PanIndic (3.2M Edge Flagship, newly trained with dental variation P=0.35)
  - Pulli-Pro (12.8M Flagship Transformer, newly completed)

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import csv
import time
import math
import re
from typing import Dict, List, Any, Tuple, Optional

import torch
import torch.nn as nn

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
BENCHMARKS_DIR = os.path.join(WORKSPACE_DIR, "benchmarks")

sys.path.insert(0, os.path.join(WORKSPACE_DIR, "src"))
import pulli.pipeline

from pulli.pipeline import MultilingualVocab, Vocab, AtomicVocab, InferenceTransformer

def remap_checkpoint_keys(state_dict: dict) -> dict:
    mapped = {}
    for k, v in state_dict.items():
        if k.startswith(('phono_head', 'aux_phono_proj')):
            continue
        new_k = k
        if new_k == 'fc_out.weight': new_k = 'out_proj.weight'
        elif new_k == 'fc_out.bias': new_k = 'out_proj.bias'
        elif new_k == 'src_emb.weight': new_k = 'src_embed.weight'
        elif new_k == 'tgt_emb.weight': new_k = 'tgt_embed.weight'
        elif new_k.startswith('transformer.'):
            new_k = new_k[len('transformer.'):]
        mapped[new_k] = v
    return mapped

def load_inference_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        return None, None, None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_v = ckpt["src_vocab"]
    tgt_v = ckpt["tgt_vocab"]
    src_size = src_v.n if hasattr(src_v, "n") else len(src_v)
    tgt_size = tgt_v.n if hasattr(tgt_v, "n") else len(tgt_v)
    d_model = ckpt.get("d_model", 256)
    nhead = ckpt.get("nhead", 4)
    num_layers = ckpt.get("num_layers", 6)
    dim_feedforward = ckpt.get("dim_feedforward", 1024)
    has_norm = ("a4" in ckpt_path.lower() or "a5" in ckpt_path.lower() or "pro" in ckpt_path.lower())
    m = InferenceTransformer(
        src_size, tgt_size,
        d_model=d_model, nhead=nhead, num_layers=num_layers,
        dim_feedforward=dim_feedforward, has_norm=has_norm
    ).to(device)
    mapped = remap_checkpoint_keys(ckpt["model_state_dict"])
    m.load_state_dict(mapped, strict=False)
    m.eval()
    return m, src_v, tgt_v

def is_match(pred: str, target_field: Any) -> bool:
    pred_c = pred.strip()
    if isinstance(target_field, list):
        return any(pred_c == t.strip() for t in target_field)
    target_str = str(target_field).strip()
    if " / " in target_str:
        return any(pred_c == t.strip() for t in target_str.split(" / "))
    return pred_c == target_str

def transliterate_single(model, src_v, tgt_v, text: str, lang_code: str, device: torch.device) -> str:
    lang_prefix = f"__{lang_code[:2]}__"
    clean_text = text.strip().lower()
    if hasattr(src_v, "encode") and "lang_tag" in getattr(src_v.encode, "__code__", type("", (), {"co_varnames": ()})).co_varnames:
        indices = src_v.encode(lang_prefix, clean_text, add_sos=False, add_eos=True)
    elif hasattr(src_v, "t2i"):
        tokens = [lang_prefix] + list(clean_text)
        indices = src_v.encode(tokens)
    else:
        full_str = f"{lang_prefix} {clean_text}"
        indices = src_v.encode(full_str, add_sos=False, add_eos=True)
    tensor_in = torch.tensor([indices], dtype=torch.long, device=device)
    decoded_idx = model.greedy_decode(tensor_in, max_len=45)[0]
    return tgt_v.decode(decoded_idx)

def batch_transliterate(
    model, src_v, tgt_v, items: List[Tuple[str, str]], device: torch.device, batch_size: int = 256
) -> List[str]:
    all_preds = []
    for idx_start in range(0, len(items), batch_size):
        b_items = items[idx_start:idx_start + batch_size]
        padded = []
        is_multi_flags = []
        for raw_text, lang_code in b_items:
            clean = raw_text.strip()
            if " " in clean:
                is_multi_flags.append(True)
                padded.append([])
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
                
        multi_indices = [i for i, is_m in enumerate(is_multi_flags) if is_m]
        for m_idx in multi_indices:
            raw_text, lang_code = b_items[m_idx]
            tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", raw_text.strip())
            word_tokens = [t for t in tokens if re.match(r"^[a-zA-Z]+$", t)]
            trans_map = {}
            for w in word_tokens:
                trans_map[w] = transliterate_single(model, src_v, tgt_v, w, lang_code, device)
            batch_res[m_idx] = "".join(trans_map.get(t, t) for t in tokens)
            
        all_preds.extend(batch_res)
    return all_preds

def evaluate_suite_on_models(
    suite_name: str,
    items: List[Dict[str, Any]],
    loaded_models: Dict[str, Tuple[Any, Any, Any]],
    device: torch.device
) -> Dict[str, Any]:
    print(f"\n================================================================================")
    print(f" 🚀 EVALUATING {suite_name.upper()} ({len(items):,d} items) [ZERO-TRIE MODE]")
    print(f"================================================================================")

    lang_codes = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]
    eval_inputs = [(it["roman"], it["lang_code"]) for it in items]

    results = {
        m: {
            "total": len(items),
            "correct": 0,
            "accuracy": 0.0,
            "by_lang": {l: {"total": 0, "correct": 0, "acc": 0.0} for l in lang_codes},
            "by_stratum": {},
            "preds": []
        }
        for m in loaded_models
    }

    for m_name, (model, s_v, t_v) in loaded_models.items():
        t0 = time.perf_counter()
        preds = batch_transliterate(model, s_v, t_v, eval_inputs, device=device, batch_size=256)
        elapsed = time.perf_counter() - t0
        
        c_total = 0
        for it, pred in zip(items, preds):
            l = it["lang_code"]
            tgt = it["target"]
            strat = it.get("stratum", "General")
            matched = is_match(pred, tgt)

            results[m_name]["by_lang"][l]["total"] += 1
            if strat not in results[m_name]["by_stratum"]:
                results[m_name]["by_stratum"][strat] = {"total": 0, "correct": 0, "acc": 0.0}
            results[m_name]["by_stratum"][strat]["total"] += 1

            if matched:
                c_total += 1
                results[m_name]["by_lang"][l]["correct"] += 1
                results[m_name]["by_stratum"][strat]["correct"] += 1

            results[m_name]["preds"].append({
                "id": it.get("id"),
                "roman": it["roman"],
                "target": tgt,
                "pred": pred,
                "is_match": matched
            })

        results[m_name]["correct"] = c_total
        results[m_name]["accuracy"] = (c_total / len(items)) * 100.0 if items else 0.0
        for l in lang_codes:
            ltot = results[m_name]["by_lang"][l]["total"]
            lcor = results[m_name]["by_lang"][l]["correct"]
            results[m_name]["by_lang"][l]["acc"] = (lcor / ltot * 100.0) if ltot else 0.0
        for st in results[m_name]["by_stratum"]:
            stot = results[m_name]["by_stratum"][st]["total"]
            scor = results[m_name]["by_stratum"][st]["correct"]
            results[m_name]["by_stratum"][st]["acc"] = (scor / stot * 100.0) if stot else 0.0

        print(f"  ✓ {m_name:<20}: {c_total:>4}/{len(items):<4} ({results[m_name]['accuracy']:>5.2f}%) in {elapsed:>5.2f}s ({len(items)/elapsed:>5.0f} samp/s)")

    return results

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Models to evaluate
    models_to_test = {
        "IndicXlit-A0": os.path.join(MODELS_DIR, "multilingual_scaling_best.pt"),
        "ValiMeli-A1-MT": os.path.join(MODELS_DIR, "multilingual_multitask_scaling_best.pt"),
        "ValiMeli-A2-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt"),
        "ValiMeli-A3-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt"),
        "ValiMeli-A5-New": os.path.join(MODELS_DIR, "multilingual_multitask_a5_best.pt"),
        "Pulli-Pro-New": os.path.join(MODELS_DIR, "pulli_pro_flagship_best.pt")
    }

    loaded_models = {}
    for name, path in models_to_test.items():
        m, s_v, t_v = load_inference_model(path, device=device)
        if m is not None:
            loaded_models[name] = (m, s_v, t_v)
            print(f"Loaded: {name} from {path}")
        else:
            print(f"Missing: {name}")

    # 1. Load Golden-216
    golden_csv = os.path.join(BENCHMARKS_DIR, "sheets_export", "in_the_wild_golden_216_comparison.csv")
    golden_items = []
    with open(golden_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            golden_items.append({
                "id": f"golden_{r['Item_No']}",
                "roman": r["Roman_Input"],
                "lang_code": r["Lang_Code"],
                "target": r["Ground_Truth_Target"],
                "stratum": r.get("Linguistic_Challenge", "In-The-Wild")
            })

    # 2. Load Aksharantar-50 Holdout
    aksharantar_csv = os.path.join(BENCHMARKS_DIR, "sheets_export", "aksharantar_50_holdout_comparison.csv")
    aksharantar_items = []
    if os.path.exists(aksharantar_csv):
        with open(aksharantar_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                aksharantar_items.append({
                    "id": r["item_id"],
                    "roman": r["roman_input"],
                    "lang_code": r["lang_code"],
                    "target": r["ground_truth"],
                    "stratum": r.get("source_type", "Aksharantar")
                })

    # 3. Load Pulli-Eval-5K Macro Benchmark
    five_k_json = os.path.join(BENCHMARKS_DIR, "pulli_eval_5k_pan_indic_benchmark.json")
    with open(five_k_json, "r", encoding="utf-8") as f:
        five_k_data = json.load(f)
    five_k_items = [
        {
            "id": it.get("id"),
            "roman": it["roman"],
            "lang_code": it["lang_code"],
            "target": it["proposed_target"],
            "stratum": it.get("stratum", "General")
        }
        for it in five_k_data
    ]

    # Run evaluations
    res_golden = evaluate_suite_on_models("Golden-216 (In-The-Wild)", golden_items, loaded_models, device)
    res_aksharantar = evaluate_suite_on_models("Aksharantar-50 Holdout", aksharantar_items, loaded_models, device) if aksharantar_items else {}
    res_5k = evaluate_suite_on_models("Pulli-Eval-5K (Pan-Indic)", five_k_items, loaded_models, device)

    # Compile Markdown Report
    report_path = os.path.join(BENCHMARKS_DIR, "NEURAL_EVALUATION_REPORT_A5_PULLI_PRO.md")
    lines = []
    lines.append(f"# Official Pure Neural Checkpoint Benchmark Audit (Zero-Trie Mode)")
    lines.append(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"**Evaluation Hardware:** Apple Silicon Metal Performance Shaders (`mps`)  ")
    lines.append(f"**Verification Scope:** Raw sequence-to-sequence neural representation (Tier-1 Trie, Pragmatic Overlays, and Morphological Transducers deactivated).  \n")

    lines.append(f"## 1. Executive Summary Across All Evaluated Suites\n")
    lines.append(f"| Evaluation Suite | Samples | IndicXlit-A0 | ValiMeli-A1-MT | ValiMeli-A2-MT | ValiMeli-A3-MT | **ValiMeli-A5-New** | **Pulli-Pro-New** |")
    lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    
    # Row for Golden-216
    r_g = [f"{res_golden[m]['accuracy']:.1f}% ({res_golden[m]['correct']}/{len(golden_items)})" for m in loaded_models]
    lines.append(f"| **Golden-216 In-The-Wild** | 216 | " + " | ".join(r_g) + " |")

    # Row for Aksharantar if available
    if res_aksharantar:
        r_ak = [f"{res_aksharantar[m]['accuracy']:.1f}% ({res_aksharantar[m]['correct']}/{len(aksharantar_items)})" for m in loaded_models]
        lines.append(f"| **Aksharantar Holdout** | {len(aksharantar_items)} | " + " | ".join(r_ak) + " |")

    # Row for 5K
    r_5k = [f"{res_5k[m]['accuracy']:.2f}% ({res_5k[m]['correct']}/{len(five_k_items)})" for m in loaded_models]
    lines.append(f"| **Pulli-Eval-5K Macro** | 5,000 | " + " | ".join(r_5k) + " |")
    lines.append("")

    # 2. Golden-216 Language Breakdown
    lines.append(f"## 2. Golden-216 In-The-Wild Scorecard by Language\n")
    lang_names = {
        "ta-IN": "Tamil", "ml-IN": "Malayalam", "te-IN": "Telugu", "kn-IN": "Kannada",
        "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "mr-IN": "Marathi"
    }
    lang_codes = ["ta-IN", "ml-IN", "hi-IN", "bn-IN", "te-IN", "kn-IN", "gu-IN", "mr-IN"]
    lines.append(f"| Language | Total | IndicXlit-A0 | ValiMeli-A1 | ValiMeli-A2 | ValiMeli-A3 | **ValiMeli-A5-New** | **Pulli-Pro-New** |")
    lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for l in lang_codes:
        lname = lang_names[l]
        ltot = res_golden["IndicXlit-A0"]["by_lang"][l]["total"]
        row = [
            f"{res_golden[m]['by_lang'][l]['acc']:.1f}% ({res_golden[m]['by_lang'][l]['correct']}/{ltot})"
            for m in loaded_models
        ]
        lines.append(f"| **{lname}** | {ltot} | " + " | ".join(row) + " |")
    lines.append("")

    # 3. Pulli-Eval-5K Language Breakdown
    lines.append(f"## 3. Pulli-Eval-5K Macro Scorecard by Language (625 items/lang)\n")
    lines.append(f"| Language | Total | IndicXlit-A0 | ValiMeli-A1 | ValiMeli-A2 | ValiMeli-A3 | **ValiMeli-A5-New** | **Pulli-Pro-New** |")
    lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for l in lang_codes:
        lname = lang_names[l]
        ltot = res_5k["IndicXlit-A0"]["by_lang"][l]["total"]
        row = [
            f"{res_5k[m]['by_lang'][l]['acc']:.1f}% ({res_5k[m]['by_lang'][l]['correct']}/{ltot})"
            for m in loaded_models
        ]
        lines.append(f"| **{lname}** | {ltot} | " + " | ".join(row) + " |")
    lines.append("")

    # 4. Stratified Breakdown on 5K
    lines.append(f"## 4. Stratified Scorecard by Linguistic Strata (5,000 items)\n")
    strata = ["Core_Vocab", "Phonological_Stress", "Contextual_Phrase", "Named_Entity"]
    lines.append(f"| Stratum Category | Total | IndicXlit-A0 | ValiMeli-A1 | ValiMeli-A2 | ValiMeli-A3 | **ValiMeli-A5-New** | **Pulli-Pro-New** |")
    lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for st in strata:
        if st in res_5k["IndicXlit-A0"]["by_stratum"]:
            stot = res_5k["IndicXlit-A0"]["by_stratum"][st]["total"]
            row = [
                f"{res_5k[m]['by_stratum'][st]['acc']:.1f}% ({res_5k[m]['by_stratum'][st]['correct']}/{stot})"
                for m in loaded_models
            ]
            lines.append(f"| **{st}** | {stot} | " + " | ".join(row) + " |")
    lines.append("")

    report_text = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n✔ Full Audit Report saved to: {report_path}")
    print("\n" + report_text)

if __name__ == "__main__":
    main()
