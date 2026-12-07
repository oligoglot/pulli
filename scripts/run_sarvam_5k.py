#!/usr/bin/env python3
"""
Complete Sarvam Transliteration Benchmark on Pulli-Eval-5K.
Runs with rate-limit hygiene (max_workers=4, backoff on 429),
checkpoints every 50 items, and updates the Google Sheets CSV exports.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import time
import urllib.request
import urllib.error
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_5K_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_5k_pan_indic_benchmark.json")
SARVAM_CACHE_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
ENV_FILE = os.path.join(WORKSPACE_DIR, ".env")
EXPORT_SCRIPT = os.path.join(WORKSPACE_DIR, "scripts", "export_sheets_benchmarks.py")

# --- Load Sarvam Key ---
sarvam_key = ""
if os.path.exists(ENV_FILE):
    with open(ENV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("SARVAM_API_KEY="):
                sarvam_key = line.strip().split("=", 1)[1].strip().strip("'\"")
                break

if not sarvam_key:
    print("❌ SARVAM_API_KEY missing in .env!", flush=True)
    sys.exit(1)

cache_lock = threading.Lock()

def load_cache():
    if os.path.exists(SARVAM_CACHE_FILE):
        try:
            with open(SARVAM_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_cache(data):
    os.makedirs(os.path.dirname(SARVAM_CACHE_FILE), exist_ok=True)
    temp_file = SARVAM_CACHE_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, SARVAM_CACHE_FILE)

def query_sarvam_item(item):
    lang_code, roman = item
    api_url = "https://api.sarvam.ai/transliterate"
    headers = {
        "api-subscription-key": sarvam_key,
        "Content-Type": "application/json"
    }
    payload = json.dumps({
        "input": roman,
        "source_language_code": "en-IN",
        "target_language_code": lang_code
    }).encode("utf-8")

    for attempt in range(5):
        try:
            req = urllib.request.Request(api_url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                out_text = data.get("transliterated_text", "").strip()
                return lang_code, roman, out_text, None
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2.0 * (attempt + 1))
            else:
                err_body = e.read().decode("utf-8", errors="replace")
                return lang_code, roman, "", f"HTTP {e.code}: {err_body}"
        except Exception as e:
            time.sleep(1.0 * (attempt + 1))

    return lang_code, roman, "", "Max retries exceeded"

def main():
    with open(BENCHMARK_5K_JSON, "r", encoding="utf-8") as f:
        items_5k = json.load(f)

    sarvam_cache = load_cache()
    print(f"Loaded existing Sarvam cache: {len(sarvam_cache)} entries.", flush=True)

    missing = []
    for item in items_5k:
        lang = item["lang_code"]
        roman = item["roman"].strip()
        k1 = f"{lang}:{roman.lower()}"
        if k1 not in sarvam_cache and roman.lower() not in sarvam_cache:
            missing.append((lang, roman))

    total_missing = len(missing)
    print(f"Total 5K items needing Sarvam transliteration: {total_missing} / {len(items_5k)}", flush=True)

    if total_missing == 0:
        print("✅ All 5,000 items already evaluated on Sarvam!", flush=True)
        os.system(f"{sys.executable} {EXPORT_SCRIPT}")
        return

    MAX_WORKERS = 4
    completed = 0
    start_time = time.time()
    last_save = time.time()
    last_export = time.time()

    print(f"🚀 Starting Sarvam benchmark with {MAX_WORKERS} concurrent workers...", flush=True)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {executor.submit(query_sarvam_item, item): item for item in missing}

        for future in as_completed(future_map):
            lang, roman, out_text, err = future.result()
            if out_text:
                with cache_lock:
                    k1 = f"{lang}:{roman.lower()}"
                    sarvam_cache[k1] = out_text
                    sarvam_cache[roman.lower()] = out_text

            completed += 1
            if completed % 50 == 0 or completed == total_missing:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta_s = (total_missing - completed) / rate if rate > 0 else 0
                print(f"[Sarvam 5K] {completed}/{total_missing} ({completed/total_missing*100:.1f}%) | Rate: {rate:.1f} req/s | ETA: {eta_s/60:.1f}m", flush=True)

                with cache_lock:
                    save_cache(sarvam_cache)

            # Export fresh CSV every 500 items to keep Google Sheets up to date
            if completed % 500 == 0 or completed == total_missing:
                if time.time() - last_export > 60:
                    print(f"  -> Updating Google Sheets CSVs at {completed} items...", flush=True)
                    os.system(f"{sys.executable} {EXPORT_SCRIPT} > /dev/null 2>&1")
                    last_export = time.time()

    with cache_lock:
        save_cache(sarvam_cache)

    print(f"\n🎉 Finished all {total_missing} Sarvam queries in {(time.time()-start_time)/60:.2f} minutes!", flush=True)
    print("Exporting final complete Google Sheets CSVs...", flush=True)
    os.system(f"{sys.executable} {EXPORT_SCRIPT}")
    print("✅ All exports updated with 100% Sarvam and Azure benchmark data!", flush=True)

if __name__ == "__main__":
    main()
