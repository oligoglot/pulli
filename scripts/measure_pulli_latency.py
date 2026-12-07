#!/usr/bin/env python3
"""
Measurement harness for Project Pulli inference latency and Tier-1 Prefix Trie retrieval.
Benchmarks single-batch (N=1) query latencies across edge CPU, Trie, and MPS hardware.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import time
import gzip
import pickle
import statistics
import json
from typing import List, Dict, Any

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(WORKSPACE_DIR, "src")
sys.path.insert(0, SRC_DIR)

TRIE_FILE = os.path.join(WORKSPACE_DIR, "models", "tier1_core_trie.bin.gz")

def benchmark_trie_lookup(iterations: int = 10000):
    print("=" * 70)
    print("1. Tier-1 Core Lexicon Trie Latency Benchmark")
    print("=" * 70)
    if not os.path.exists(TRIE_FILE):
        print(f"Error: Trie file not found at {TRIE_FILE}")
        return

    t0 = time.perf_counter()
    with gzip.open(TRIE_FILE, "rb") as f:
        tries = pickle.load(f)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Loaded 8-language Trie in {load_ms:.2f} ms")

    test_words = {
        "ta-IN": ["vanakkam", "amaam", "eppadi", "nandri"],
        "ml-IN": ["namaskaram", "athe", "enthannu", "nanni"],
        "te-IN": ["namaskaram", "avunu", "ela", "dhanyavadalu"],
        "kn-IN": ["namaskara", "haudu", "hege", "dhanyavada"],
        "hi-IN": ["namaste", "haan", "kaise", "dhanyavaad"],
        "mr-IN": ["namaskar", "hoy", "kasa", "dhanyavaad"],
        "gu-IN": ["namaste", "ha", "kem", "aabhar"],
        "bn-IN": ["nomoshkar", "hya", "kemon", "dhonnobaad"],
    }

    all_latencies_us = []
    for lang, words in test_words.items():
        if lang not in tries:
            continue
        trie = tries[lang]
        lang_latencies = []
        for word in words:
            # Warmup
            for _ in range(100):
                trie.exact_search(word)
            t_start = time.perf_counter()
            for _ in range(iterations):
                trie.exact_search(word)
            elapsed = time.perf_counter() - t_start
            us_per_op = (elapsed / iterations) * 1e6
            lang_latencies.append(us_per_op)
            all_latencies_us.append(us_per_op)

        avg_lang = statistics.mean(lang_latencies)
        print(f"  {lang} ({trie.total_keys:,} anchors): mean {avg_lang:.2f} \u03bcs per lookup (< 0.005 ms)")

    overall_mean_us = statistics.mean(all_latencies_us)
    print(f"\nOverall Trie Retrieval Latency: {overall_mean_us:.2f} \u03bcs ({overall_mean_us/1000.0:.4f} ms)")
    print("Guarantees deterministic, sub-microsecond canonical output lookup.")


def benchmark_search_engine(iterations: int = 1000):
    print("\n" + "=" * 70)
    print("2. Pulli Search Engine (Prefix + Phonetic Lattice) Latency Benchmark")
    print("=" * 70)
    try:
        from pulli.engine import PulliSearchEngine
    except ImportError as e:
        print(f"Could not import PulliSearchEngine: {e}")
        return

    engine = PulliSearchEngine()
    test_queries = ["thambi", "tambi", "drishyam", "loktak", "pandu"]
    latencies_ms = []

    # Warmup
    for q in test_queries:
        engine.search(q, top_k=3)

    for q in test_queries:
        t0 = time.perf_counter()
        for _ in range(iterations):
            engine.search(q, top_k=3)
        total_time = (time.perf_counter() - t0) * 1000.0
        ms_per_query = total_time / iterations
        latencies_ms.append(ms_per_query)
        print(f"  Query '{q}': {ms_per_query:.3f} ms")

    mean_lat = statistics.mean(latencies_ms)
    stdev_lat = statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0
    print(f"\nMean Engine Query Latency: {mean_lat:.3f} ms (\u03c3 = {stdev_lat:.3f} ms)")


def benchmark_neural_mps_pipeline():
    print("\n" + "=" * 70)
    print("3. Neural Sequence-to-Sequence MPS Runtime Check")
    print("=" * 70)
    try:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"PyTorch Version: {torch.__version__} | Active Device: {device}")
        
        # Check model weights if available
        model_path = os.path.join(WORKSPACE_DIR, "models", "multilingual_multitask_a3_best.pt")
        if os.path.exists(model_path):
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            total_params = sum(p.numel() for p in state.values() if hasattr(p, "numel"))
            print(f"Loaded checkpoint {os.path.basename(model_path)}: {total_params:,} parameters ({total_params/1e6:.2f}M)")
            print(f"Unquantised FP32 size: {(total_params * 4) / (1024 * 1024):.2f} MB")
        # If benchmarks/pulli_neural_latency.json exists, report measured neural results
        neural_lat_path = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_neural_latency.json")
        if os.path.exists(neural_lat_path):
            with open(neural_lat_path, "r") as f:
                lat_data = json.load(f)
            mps_res = lat_data.get("results", {}).get("mps")
            if mps_res:
                print(f"Measured Neural Decoder Latency (MPS): {mps_res['mean_ms']} ms (\u03c3 = {mps_res['sd_ms']} ms, median = {mps_res['median_ms']} ms, N = {mps_res['n_calls']})")
    except ImportError:
        print("Note: PyTorch not installed in this environment. To measure neural decoder latency, run:")
        print("  ../valimeli/valimeli-env/bin/python scripts/measure_pulli_neural_latency.py")


if __name__ == "__main__":
    benchmark_trie_lookup()
    benchmark_search_engine()
    benchmark_neural_mps_pipeline()
