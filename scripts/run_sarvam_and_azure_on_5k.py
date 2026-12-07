#!/usr/bin/env python3
"""
Run Sarvam AI and Microsoft Azure Transliteration on Pulli-Eval-5K Macro Benchmark.
Batches Azure requests (50-100 per call) and executes concurrent Sarvam requests
with progressive checkpointing to disk.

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
AZURE_CACHE_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "azure", "azure_master_cache.json")
ENV_FILE = os.path.join(WORKSPACE_DIR, ".env")

# --- Load Environment Keys ---
env = {}
if os.path.exists(ENV_FILE):
    with open(ENV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip("'\"")

SARVAM_KEY = env.get("SARVAM_API_KEY", "")
AZURE_KEY = env.get("AZURE_TRANSLATOR_KEY", "")
AZURE_ENDPOINT = env.get("AZURE_TRANSLATOR_ENDPOINT", "https://YOUR-RESOURCE.services.ai.azure.com/").rstrip("/")
AZURE_REGION = env.get("AZURE_TRANSLATOR_REGION", "centralindia")

AZURE_LANG_SCRIPT_MAP = {
    "ta-IN": ("ta", "Taml"),
    "ml-IN": ("ml", "Mlym"),
    "te-IN": ("te", "Telu"),
    "kn-IN": ("kn", "Knda"),
    "hi-IN": ("hi", "Deva"),
    "bn-IN": ("bn", "Beng"),
    "gu-IN": ("gu", "Gujr"),
    "mr-IN": ("mr", "Deva"),
}

# --- Thread-Safe Cache Containers ---
cache_lock = threading.Lock()

def load_json_cache(filepath):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_json_cache(data, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    temp_file = filepath + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp_file, filepath)

# --- 1. Microsoft Azure Batch Execution ---
def run_azure_benchmark(items):
    print("\n=======================================================")
    print("🚀 [1/2] RUNNING MICROSOFT AZURE TRANSLITERATION")
    print("=======================================================")
    if not AZURE_KEY:
        print("❌ AZURE_TRANSLATOR_KEY missing in .env! Skipping Azure.")
        return

    azure_cache = load_json_cache(AZURE_CACHE_FILE)
    print(f"Loaded existing Azure master cache: {len(azure_cache)} entries.")

    # Group un-cached items by language code
    missing_by_lang = {}
    for item in items:
        lang_code = item["lang_code"]
        roman = item["roman"].strip()
        k1 = f"{lang_code}:{roman.lower()}"
        if k1 not in azure_cache and roman.lower() not in azure_cache:
            if lang_code not in missing_by_lang:
                missing_by_lang[lang_code] = []
            missing_by_lang[lang_code].append(roman)

    total_missing = sum(len(v) for v in missing_by_lang.values())
    print(f"Total items needing Azure transliteration: {total_missing} / {len(items)}")

    if total_missing == 0:
        print("✅ All items already cached for Azure!")
        return

    BATCH_SIZE = 50
    completed = 0
    start_time = time.time()

    for lang_code, words in missing_by_lang.items():
        lang, to_script = AZURE_LANG_SCRIPT_MAP.get(lang_code, (lang_code[:2], "Deva"))
        api_url = f"{AZURE_ENDPOINT}/translator/text/v3.0/transliterate?api-version=3.0&language={lang}&fromScript=Latn&toScript={to_script}"
        headers = {
            "Ocp-Apim-Subscription-Key": AZURE_KEY,
            "Content-Type": "application/json; charset=UTF-8"
        }
        if AZURE_REGION:
            headers["Ocp-Apim-Subscription-Region"] = AZURE_REGION

        for i in range(0, len(words), BATCH_SIZE):
            batch = words[i:i + BATCH_SIZE]
            payload = json.dumps([{"Text": w} for w in batch]).encode("utf-8")
            
            # Retry loop
            success = False
            for attempt in range(3):
                try:
                    req = urllib.request.Request(api_url, data=payload, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        resp_data = json.loads(resp.read().decode("utf-8"))
                        for w, res_item in zip(batch, resp_data):
                            out_text = res_item.get("text", "").strip()
                            k1 = f"{lang_code}:{w.lower()}"
                            azure_cache[k1] = out_text
                            azure_cache[w.lower()] = out_text
                        success = True
                        break
                except Exception as e:
                    time.sleep(1.0 * (attempt + 1))
            
            if success:
                completed += len(batch)
                save_json_cache(azure_cache, AZURE_CACHE_FILE)
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"  [Azure] Completed {completed}/{total_missing} ({completed/total_missing*100:.1f}%) | Lang: {lang_code} | Rate: {rate:.1f} items/s")
            else:
                print(f"  ❌ Failed batch of size {len(batch)} for {lang_code} after 3 retries.")

    save_json_cache(azure_cache, AZURE_CACHE_FILE)
    print(f"✅ Finished Azure benchmark! Cache now has {len(azure_cache)} entries in {time.time()-start_time:.1f}s.")

# --- 2. Sarvam AI Concurrent Execution ---
def query_single_sarvam(lang_code, roman):
    api_url = "https://api.sarvam.ai/transliterate"
    headers = {
        "api-subscription-key": SARVAM_KEY,
        "Content-Type": "application/json"
    }
    payload = json.dumps({
        "input": roman,
        "source_language_code": "en-IN",
        "target_language_code": lang_code
    }).encode("utf-8")
    
    for attempt in range(4):
        try:
            req = urllib.request.Request(api_url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return roman, data.get("transliterated_text", "").strip()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(1.5 * (attempt + 1))
            else:
                time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
            
    return roman, ""

def run_sarvam_benchmark(items):
    print("\n=======================================================")
    print("🚀 [2/2] RUNNING SARVAM AI CONCURRENT TRANSLITERATION")
    print("=======================================================")
    if not SARVAM_KEY:
        print("❌ SARVAM_API_KEY missing in .env! Skipping Sarvam.")
        return

    sarvam_cache = load_json_cache(SARVAM_CACHE_FILE)
    print(f"Loaded existing Sarvam master cache: {len(sarvam_cache)} entries.")

    missing_items = []
    for item in items:
        lang_code = item["lang_code"]
        roman = item["roman"].strip()
        k1 = f"{lang_code}:{roman.lower()}"
        if k1 not in sarvam_cache and roman.lower() not in sarvam_cache:
            missing_items.append((lang_code, roman))

    total_missing = len(missing_items)
    print(f"Total items needing Sarvam transliteration: {total_missing} / {len(items)}")

    if total_missing == 0:
        print("✅ All items already cached for Sarvam!")
        return

    MAX_WORKERS = 12
    completed = 0
    start_time = time.time()
    last_save = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(query_single_sarvam, lang_code, roman): (lang_code, roman)
            for lang_code, roman in missing_items
        }

        for future in as_completed(future_map):
            lang_code, roman = future_map[future]
            try:
                orig_roman, out_text = future.result()
                if out_text:
                    with cache_lock:
                        k1 = f"{lang_code}:{orig_roman.lower()}"
                        sarvam_cache[k1] = out_text
                        sarvam_cache[orig_roman.lower()] = out_text
            except Exception as e:
                pass

            completed += 1
            if completed % 50 == 0 or completed == total_missing:
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta_s = (total_missing - completed) / rate if rate > 0 else 0
                print(f"  [Sarvam] {completed}/{total_missing} ({completed/total_missing*100:.1f}%) | Rate: {rate:.1f} req/s | ETA: {eta_s/60:.1f}m")
                
                # Checkpoint save every 100 items or 15 seconds
                if time.time() - last_save > 15:
                    with cache_lock:
                        save_json_cache(sarvam_cache, SARVAM_CACHE_FILE)
                    last_save = time.time()

    with cache_lock:
        save_json_cache(sarvam_cache, SARVAM_CACHE_FILE)
    print(f"✅ Finished Sarvam benchmark! Cache now has {len(sarvam_cache)} entries in {(time.time()-start_time)/60:.2f} minutes.")

def main():
    if not os.path.exists(BENCHMARK_5K_JSON):
        print(f"Error: {BENCHMARK_5K_JSON} not found!")
        sys.exit(1)

    with open(BENCHMARK_5K_JSON, "r", encoding="utf-8") as f:
        items = json.load(f)

    print(f"Loaded {len(items)} items from Pulli-Eval-5K Macro Benchmark.")

    # 1. Run Azure
    run_azure_benchmark(items)

    # 2. Run Sarvam
    run_sarvam_benchmark(items)

    # 3. Regenerate all CSV exports
    print("\n=======================================================")
    print("📊 REGENERATING COMPLETE GOOGLE SHEETS CSV EXPORTS")
    print("=======================================================")
    export_script = os.path.join(WORKSPACE_DIR, "scripts", "export_sheets_benchmarks.py")
    os.system(f"{sys.executable} {export_script}")
    print("🎉 ALL 5,000 BENCHMARK ITEMS EVALUATED AND EXPORTED!")

if __name__ == "__main__":
    main()
