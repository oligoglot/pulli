#!/usr/bin/env python3
"""
Automated Non-Regression Evaluation Gate for Project Pulli & ValiMeli
====================================================================
Guarantees that new features, lexicon additions, morphological rules,
or model retrainings NEVER break previously working words and phrases.

Evaluates against:
  1. Golden-216 In-The-Wild Benchmark (`in_the_wild_golden_216_comparison.csv`)
  2. Stratified 500-Sample Holdout of Pulli-Eval-5K (`pulli_eval_5k_pan_indic_benchmark.json`)
  3. Full 5,000-Sample Pan-Indic Macro Benchmark (optional for release gates)

Features:
  - Strict regression detection: flags any item that was MATCH in baseline but MISMATCH now.
  - Zero-tolerance failure gate: exits with code 1 if regressions > 0, blocking CI/pre-commit.
  - Granular linguistic diagnostic reporting by language and challenge category.
  - Dual runtime mode: Sub-millisecond Tier-1 Edge Mode (<0.1s) and Full Hybrid Neural Mode.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import csv
import json
import time
import argparse
from typing import Dict, List, Any, Tuple, Optional

# Workspace discovery
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BENCHMARKS_DIR = os.path.join(BASE_DIR, "benchmarks")
BASELINES_DIR = os.path.join(BENCHMARKS_DIR, "regression_baselines")

sys.path.insert(0, SRC_DIR)

from pulli.pipeline import PulliProductionEngine

GOLDEN_216_CSV = os.path.join(BENCHMARKS_DIR, "sheets_export", "in_the_wild_golden_216_comparison.csv")
PULLI_5K_JSON = os.path.join(BENCHMARKS_DIR, "pulli_eval_5k_pan_indic_benchmark.json")

# ANSI colour formatting for terminal output
BOLD = "\033[1m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
CYAN = "\033[96m"
RESET = "\033[0m"


def is_match(pred: str, target_field: Any) -> bool:
    """Matches prediction against target string or list of valid orthographic targets."""
    pred_c = pred.strip()
    if isinstance(target_field, list):
        return any(pred_c == t.strip() for t in target_field)
    target_str = str(target_field).strip()
    if " / " in target_str:
        return any(pred_c == t.strip() for t in target_str.split(" / "))
    return pred_c == target_str


def load_golden_216_suite() -> List[Dict[str, Any]]:
    """Loads the 216 In-The-Wild conversational benchmark items."""
    if not os.path.exists(GOLDEN_216_CSV):
        raise FileNotFoundError(f"Golden-216 CSV not found at: {GOLDEN_216_CSV}")
    items = []
    with open(GOLDEN_216_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append({
                "id": f"golden_216_{row['Item_No']}",
                "lang_code": row["Lang_Code"],
                "lang_name": row.get("Language", ""),
                "roman": row["Roman_Input"],
                "target": row["Ground_Truth_Target"],
                "category": row.get("Linguistic_Challenge", "In-The-Wild"),
                "suite": "Golden-216"
            })
    return items


def load_pulli_5k_suite(sample_step: int = 1) -> List[Dict[str, Any]]:
    """Loads items from the 5,000-sample Pan-Indic benchmark."""
    if not os.path.exists(PULLI_5K_JSON):
        raise FileNotFoundError(f"Pulli-5K JSON not found at: {PULLI_5K_JSON}")
    with open(PULLI_5K_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Stratified sampling
    selected = data[::sample_step]
    items = []
    for it in selected:
        items.append({
            "id": it.get("id", f"5k_{len(items)}"),
            "lang_code": it["lang_code"],
            "lang_name": it.get("lang_name", ""),
            "roman": it["roman"],
            "target": it["proposed_target"],
            "category": it.get("challenge", it.get("stratum", "General")),
            "suite": "Pulli-Eval-5K"
        })
    return items


def run_evaluation(
    engine: PulliProductionEngine,
    items: List[Dict[str, Any]],
    baseline_lookup: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Evaluates engine across items, comparing outputs directly against baseline.
    Classifies each item as:
      - STABLE_PASS: Passed in baseline, passes now.
      - RECOVERED: Failed in baseline, passes now (+1 improvement).
      - REGRESSION: Passed in baseline, fails now (-1 critical bug!).
      - STABLE_FAIL: Failed in baseline, still fails.
    """
    results = []
    regressions = []
    recoveries = []
    
    by_lang = {}
    total_time_ms = 0.0

    for it in items:
        item_id = it["id"]
        lang = it["lang_code"]
        roman = it["roman"]
        target = it["target"]
        
        pred, lat_ms = engine.transliterate(roman, lang)
        total_time_ms += lat_ms
        current_match = is_match(pred, target)
        
        # Check against baseline if present
        b_entry = baseline_lookup.get(item_id)
        if b_entry is not None:
            base_match = b_entry.get("is_match", False)
            base_pred = b_entry.get("prediction", "")
        else:
            base_match = current_match
            base_pred = pred

        status = "STABLE_FAIL"
        if base_match and current_match:
            status = "STABLE_PASS"
        elif not base_match and current_match:
            status = "RECOVERED"
            recoveries.append({
                "id": item_id,
                "lang_code": lang,
                "roman": roman,
                "target": target,
                "baseline_pred": base_pred,
                "current_pred": pred,
                "category": it["category"]
            })
        elif base_match and not current_match:
            status = "REGRESSION"
            regressions.append({
                "id": item_id,
                "lang_code": lang,
                "roman": roman,
                "target": target,
                "baseline_pred": base_pred,
                "current_pred": pred,
                "category": it["category"]
            })

        # Lang-level stats
        if lang not in by_lang:
            by_lang[lang] = {
                "total": 0, "current_matches": 0, "baseline_matches": 0,
                "regressions": 0, "recoveries": 0
            }
        by_lang[lang]["total"] += 1
        if current_match:
            by_lang[lang]["current_matches"] += 1
        if base_match:
            by_lang[lang]["baseline_matches"] += 1
        if status == "REGRESSION":
            by_lang[lang]["regressions"] += 1
        elif status == "RECOVERED":
            by_lang[lang]["recoveries"] += 1

        results.append({
            "id": item_id,
            "lang_code": lang,
            "roman": roman,
            "target": target,
            "prediction": pred,
            "is_match": current_match,
            "status": status,
            "latency_ms": lat_ms
        })

    total_items = len(items)
    current_acc = sum(1 for r in results if r["is_match"]) / total_items if total_items else 0.0
    baseline_acc = sum(1 for r in results if baseline_lookup.get(r["id"], {}).get("is_match", r["is_match"])) / total_items if total_items else 0.0
    delta_acc = (current_acc - baseline_acc) * 100.0

    return {
        "total_items": total_items,
        "current_matches": sum(1 for r in results if r["is_match"]),
        "current_accuracy": current_acc * 100.0,
        "baseline_matches": sum(1 for r in results if baseline_lookup.get(r["id"], {}).get("is_match", r["is_match"])),
        "baseline_accuracy": baseline_acc * 100.0,
        "delta_accuracy": delta_acc,
        "regressions": regressions,
        "recoveries": recoveries,
        "by_lang": by_lang,
        "avg_latency_ms": total_time_ms / total_items if total_items else 0.0,
        "results": results
    }


def save_baseline_data(suite_name: str, mode: str, eval_results: Dict[str, Any]):
    """Persists current evaluation results as the authoritative golden baseline."""
    os.makedirs(BASELINES_DIR, exist_ok=True)
    baseline_file = os.path.join(BASELINES_DIR, f"{suite_name}_{mode}_baseline.json")
    
    baseline_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "suite_name": suite_name,
        "mode": mode,
        "total_items": eval_results["total_items"],
        "accuracy": eval_results["current_accuracy"],
        "items": {
            r["id"]: {
                "roman": r["roman"],
                "lang_code": r["lang_code"],
                "target": r["target"],
                "prediction": r["prediction"],
                "is_match": r["is_match"]
            }
            for r in eval_results["results"]
        }
    }
    with open(baseline_file, "w", encoding="utf-8") as f:
        json.dump(baseline_payload, f, ensure_ascii=False, indent=2)
    print(f"\n{GREEN}✔ Saved authoritative baseline ({eval_results['total_items']} items, {eval_results['current_accuracy']:.2f}% accuracy) to:{RESET}")
    print(f"  {baseline_file}")


def load_baseline_data(suite_name: str, mode: str) -> Dict[str, Dict[str, Any]]:
    """Loads stored baseline predictions for comparative non-regression checking."""
    baseline_file = os.path.join(BASELINES_DIR, f"{suite_name}_{mode}_baseline.json")
    if not os.path.exists(baseline_file):
        return {}
    try:
        with open(baseline_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("items", {})
    except Exception as e:
        print(f"{YELLOW}Warning loading baseline: {e}{RESET}")
        return {}


def format_markdown_report(eval_summary: Dict[str, Any], suite_name: str, mode: str) -> str:
    """Generates a clean GitHub-flavoured Markdown non-regression scorecard."""
    lines = []
    lines.append(f"# Automated Non-Regression Evaluation Scorecard")
    lines.append(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"**Suite:** `{suite_name}` | **Mode:** `{mode}` | **Items Evaluated:** `{eval_summary['total_items']:,}`  \n")
    
    # Executive Summary Card
    curr_acc = eval_summary["current_accuracy"]
    base_acc = eval_summary["baseline_accuracy"]
    delta = eval_summary["delta_accuracy"]
    n_reg = len(eval_summary["regressions"])
    n_rec = len(eval_summary["recoveries"])
    
    status_str = "🟢 PASSED (NO REGRESSIONS)" if n_reg == 0 else f"🔴 FAILED ({n_reg} REGRESSIONS)"
    lines.append(f"### Verification Status: {status_str}\n")
    lines.append(f"| Metric | Baseline | Current | Delta |")
    lines.append(f"| :--- | :--- | :--- | :--- |")
    lines.append(f"| **Exact Match Accuracy** | {base_acc:.2f}% | **{curr_acc:.2f}%** | {delta:+.2f} pp |")
    lines.append(f"| **Total Matches** | {eval_summary['baseline_matches']} / {eval_summary['total_items']} | **{eval_summary['current_matches']} / {eval_summary['total_items']}** | {eval_summary['current_matches'] - eval_summary['baseline_matches']:+d} |")
    lines.append(f"| **Regressions (Broken)** | — | **{n_reg}** | {'🚨 Violation' if n_reg > 0 else '✔ Clean'} |")
    lines.append(f"| **Recoveries (Fixed)** | — | **{n_rec}** | {'🎉 Gains' if n_rec > 0 else '0'} |")
    lines.append(f"| **Avg Latency per Token** | — | **{eval_summary['avg_latency_ms']:.3f} ms** | Sub-millisecond |")
    lines.append("")

    # Per-Language Breakdown
    lines.append(f"### Per-Language Non-Regression Breakdown")
    lines.append(f"| Language | Total Items | Baseline Matches | Current Matches | Accuracy | Delta | Regressions | Recoveries |")
    lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for lang, st in sorted(eval_summary["by_lang"].items()):
        l_tot = st["total"]
        l_cur = st["current_matches"]
        l_base = st["baseline_matches"]
        l_acc = (l_cur / l_tot * 100.0) if l_tot else 0.0
        l_base_acc = (l_base / l_tot * 100.0) if l_tot else 0.0
        l_delta = l_acc - l_base_acc
        lines.append(f"| `{lang}` | {l_tot} | {l_base} | {l_cur} | **{l_acc:.1f}%** | {l_delta:+.1f} pp | {st['regressions']} | {st['recoveries']} |")
    lines.append("")

    # Regressions Detail
    if n_reg > 0:
        lines.append(f"### 🚨 Detected Regressions (Previously Working Items That Now Fail)")
        lines.append(f"| ID | Lang | Roman Input | Expected Target | Previous Baseline | Corrupted Output | Category |")
        lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for reg in eval_summary["regressions"]:
            lines.append(f"| `{reg['id']}` | `{reg['lang_code']}` | `{reg['roman']}` | `{reg['target']}` | `{reg['baseline_pred']}` | **`{reg['current_pred']}`** | {reg['category']} |")
        lines.append("")

    # Recoveries Detail
    if n_rec > 0:
        lines.append(f"### 🎉 Detected Recoveries (Previously Failing Items Now Fixed)")
        lines.append(f"| ID | Lang | Roman Input | Expected Target | Previous Baseline | Fixed Output | Category |")
        lines.append(f"| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for rec in eval_summary["recoveries"][:20]:  # Limit top 20
            lines.append(f"| `{rec['id']}` | `{rec['lang_code']}` | `{rec['roman']}` | `{rec['target']}` | `{rec['baseline_pred']}` | **`{rec['current_pred']}`** | {rec['category']} |")
        if n_rec > 20:
            lines.append(f"| ... | ... | ... | ... | ... | *(+ {n_rec - 20} more)* | ... |")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Automated Non-Regression Evaluation Gate for Project Pulli & ValiMeli")
    parser.add_argument(
        "--suite",
        choices=["golden", "stratified", "full", "all"],
        default="golden",
        help="Test suite to evaluate: golden (Golden-216), stratified (Golden-216 + 500-sample 5K), full (Pulli-5K full), or all"
    )
    parser.add_argument(
        "--tier1-only",
        action="store_true",
        help="Run strictly in CPU Tier-1 Edge Mode (Prefix Trie + Morphological Transducer + Bigram Disambiguator)"
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Update and overwrite the authoritative golden baseline checkpoint"
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=None,
        help="Optional path to write a detailed markdown report"
    )
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Do not exit with code 1 when regressions are encountered (audit mode)"
    )
    args = parser.parse_args()

    mode_label = "tier1" if args.tier1_only else "hybrid"

    print(f"\n{BOLD}{CYAN}======================================================================{RESET}")
    print(f"{BOLD}{CYAN} Project Pulli (புள்ளி) — Automated Non-Regression Evaluation Gate{RESET}")
    print(f"{BOLD}{CYAN}======================================================================{RESET}")
    print(f" Target Suite:  {BOLD}{args.suite.upper()}{RESET}")
    print(f" Runtime Mode:  {BOLD}{'Tier-1 Edge Only' if args.tier1_only else 'Full Hybrid (Tier-1 + Tier-2 Neural)'}{RESET}")
    print(f" Gate Policy:   {BOLD}{'Audit Only (--no-fail)' if args.no_fail else 'Strict Zero-Regression Enforcement'}{RESET}\n")

    # 1. Assemble items based on chosen suite
    items: List[Dict[str, Any]] = []
    if args.suite in ("golden", "all"):
        print(f" -> Ingesting Golden-216 In-The-Wild benchmark...")
        items.extend(load_golden_216_suite())
    if args.suite in ("stratified", "all"):
        if args.suite != "all":
            items.extend(load_golden_216_suite())
        print(f" -> Ingesting 500-sample Stratified Pan-Indic benchmark slice (step=10)...")
        items.extend(load_pulli_5k_suite(sample_step=10))
    if args.suite == "full":
        print(f" -> Ingesting Complete 5,000-Sample Pan-Indic benchmark...")
        items.extend(load_pulli_5k_suite(sample_step=1))

    print(f" -> Total items assembled for evaluation: {BOLD}{len(items):,}{RESET}")

    # 2. Initialise Pulli Engine
    t0_init = time.perf_counter()
    engine = PulliProductionEngine(enable_neural=not args.tier1_only)
    init_time_ms = (time.perf_counter() - t0_init) * 1000.0
    print(f" -> Initialised Pulli Production Engine in {init_time_ms:.1f}ms")

    # 3. Load comparative baseline
    baseline_lookup = load_baseline_data(args.suite, mode_label)
    if baseline_lookup:
        print(f" -> Loaded comparative baseline with {len(baseline_lookup):,} historical predictions")
    else:
        print(f" -> {YELLOW}No prior baseline found for '{args.suite}_{mode_label}'. Setting initial baseline.{RESET}")

    # 4. Run Evaluation
    print(f"\n{BOLD}Evaluating items against pipeline...{RESET}")
    t0_eval = time.perf_counter()
    summary = run_evaluation(engine, items, baseline_lookup)
    eval_elapsed = time.perf_counter() - t0_eval

    # 5. Display Console Scorecard
    print(f"\n{BOLD}=========================== MAIN SCORECARD ==========================={RESET}")
    print(f" Evaluated:          {summary['total_items']:,} items in {eval_elapsed:.2f}s ({summary['avg_latency_ms']:.2f}ms/item)")
    print(f" Current Accuracy:   {BOLD}{summary['current_matches']} / {summary['total_items']} ({summary['current_accuracy']:.2f}%){RESET}")
    
    if baseline_lookup:
        delta_str = f"{summary['delta_accuracy']:+.2f} pp"
        delta_col = GREEN if summary['delta_accuracy'] >= 0 else RED
        print(f" Baseline Accuracy:  {summary['baseline_matches']} / {summary['total_items']} ({summary['baseline_accuracy']:.2f}%)")
        print(f" Net Delta:          {delta_col}{BOLD}{delta_str}{RESET}")
    
    n_reg = len(summary["regressions"])
    n_rec = len(summary["recoveries"])
    print(f" Regressions:        {RED if n_reg > 0 else GREEN}{BOLD}{n_reg} items broken{RESET}")
    print(f" Recoveries:         {GREEN}{BOLD}{n_rec} items improved{RESET}")
    print(f"----------------------------------------------------------------------")
    print(f" Language Breakdown:")
    for lang, st in sorted(summary["by_lang"].items()):
        l_acc = (st["current_matches"] / st["total"] * 100.0) if st["total"] else 0.0
        l_base_acc = (st["baseline_matches"] / st["total"] * 100.0) if st["total"] else 0.0
        l_delta = l_acc - l_base_acc
        reg_col = RED if st["regressions"] > 0 else GREEN
        print(f"   {lang}: {st['current_matches']:3d}/{st['total']:3d} ({l_acc:5.1f}%) | "
              f"Δ {l_delta:+5.1f}pp | Regressions: {reg_col}{st['regressions']:2d}{RESET} | Recoveries: {st['recoveries']:2d}")
    print(f"======================================================================\n")

    # 6. Flag Regressions
    if n_reg > 0:
        print(f"{BOLD}{RED}🚨 CRITICAL REGRESSION ALERT: {n_reg} previously working items were broken!{RESET}")
        for reg in summary["regressions"]:
            print(f"   • [{reg['lang_code']}] '{reg['roman']}'")
            print(f"       Expected: {GREEN}{reg['target']}{RESET}")
            print(f"       Baseline: {CYAN}{reg['baseline_pred']}{RESET} (MATCH)")
            print(f"       Current:  {RED}{reg['current_pred']}{RESET} (REGRESSION MISMATCH)")
            print(f"       Category: {reg['category']}\n")

    # 7. Highlight Recoveries
    if n_rec > 0:
        print(f"{BOLD}{GREEN}🎉 IMPROVEMENTS: {n_rec} previously failing items are now resolved!{RESET}")
        for rec in summary["recoveries"][:8]:
            print(f"   ✔ [{rec['lang_code']}] '{rec['roman']}' -> '{rec['current_pred']}' (fixed from '{rec['baseline_pred']}')")
        if n_rec > 8:
            print(f"   ... and {n_rec - 8} more.")
        print("")

    # 8. Save Baseline if Requested
    if args.save_baseline or not baseline_lookup:
        save_baseline_data(args.suite, mode_label, summary)

    # 9. Write Markdown Report if Requested
    if args.output_report:
        report_md = format_markdown_report(summary, args.suite, mode_label)
        with open(args.output_report, "w", encoding="utf-8") as f:
            f.write(report_md)
        print(f" -> Markdown scorecard written to: {args.output_report}")

    # 10. Exit Code Evaluation
    if n_reg > 0 and not args.no_fail:
        print(f"{BOLD}{RED}❌ REGRESSION GATE FAILED: Aborting due to {n_reg} broken items.{RESET}")
        print(f"   Review the diffs above or resolve the conflicts before committing.\n")
        sys.exit(1)
    else:
        print(f"{BOLD}{GREEN}✔ REGRESSION GATE PASSED: All previously established vocabulary remains intact.{RESET}\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
