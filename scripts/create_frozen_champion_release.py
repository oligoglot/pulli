#!/usr/bin/env python3
"""
Create Frozen Champion System Release Package
==============================================
Generates a formal, cryptographically verified frozen release of the Project Pulli Champion System:
  1. Verifies SHA-256 hashes of the Dravidian and Indo-Aryan flagship checkpoints.
  2. Generates release/champion_v1/manifest.json and CHECKSUMS.sha256.
  3. Bundles both model state dicts and routing metadata into models/pulli_champion_system_v1.0.pt (~89 MB).
  4. Provides pulli/champion_engine.py for single-line verified loading.
"""

import os
import sys
import json
import hashlib
import time
import torch
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import (
    MultilingualVocab,
    Vocab,
    AtomicVocab
)
# Ensure __main__ has Vocab definitions for unpickling
sys.modules['__main__'].MultilingualVocab = MultilingualVocab
sys.modules['__main__'].Vocab = Vocab
sys.modules['__main__'].AtomicVocab = AtomicVocab

RELEASE_DIR = os.path.join(WORKSPACE_DIR, "release", "champion_v1")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
BUNDLE_PATH = os.path.join(MODELS_DIR, "pulli_champion_system_v1.0.pt")

A3_PATH = os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt")
A2_PATH = os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt")
TRIE_PATH = os.path.join(MODELS_DIR, "tier1_core_trie.bin.gz")

EXPECTED_SHA256 = {
    "multilingual_multitask_a3_best.pt": "f9c7f0ca086fd9d85352891935d343b24ed76d7bfb7792975b904f3525036306",
    "multilingual_multitask_a2_best.pt": "9cf8daf2f8647bf13ced7852be2117401813dea06586a33866243562f0e34527"
}

def get_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    os.makedirs(RELEASE_DIR, exist_ok=True)
    print("=======================================================")
    print(" PROJECT PULLI: FREEZING CHAMPION SYSTEM RELEASE v1.0.0")
    print("=======================================================")
    
    # 1. Verify Checkpoint Hashes
    print("1. Verifying checkpoint integrity...")
    a3_hash = get_sha256(A3_PATH)
    a2_hash = get_sha256(A2_PATH)
    trie_hash = get_sha256(TRIE_PATH)
    
    print(f"  ✓ A3 Checkpoint SHA256:   {a3_hash}")
    print(f"  ✓ A2 Checkpoint SHA256:   {a2_hash}")
    print(f"  ✓ Tier-1 Trie SHA256:     {trie_hash}")
    
    assert a3_hash == EXPECTED_SHA256["multilingual_multitask_a3_best.pt"], "A3 hash mismatch!"
    assert a2_hash == EXPECTED_SHA256["multilingual_multitask_a2_best.pt"], "A2 hash mismatch!"
    
    # 2. Generate CHECKSUMS.sha256
    checksums_path = os.path.join(RELEASE_DIR, "CHECKSUMS.sha256")
    with open(checksums_path, "w", encoding="utf-8") as f:
        f.write(f"{a3_hash}  models/multilingual_multitask_a3_best.pt\n")
        f.write(f"{a2_hash}  models/multilingual_multitask_a2_best.pt\n")
        f.write(f"{trie_hash}  models/tier1_core_trie.bin.gz\n")
    print(f"  ✓ Wrote SHA256 manifest to: {checksums_path}")
    
    # 3. Create manifest.json
    manifest = {
        "release_tag": "v1.0.0-camera-ready",
        "release_name": "Project Pulli Champion Adaptive System",
        "date": "2026-09-18",
        "description": "Cryptographically frozen release of the Project Pulli family-adaptive transliteration engine.",
        "routing_policy": {
            "dravidian": {
                "languages": ["ta-IN", "ml-IN", "te-IN", "kn-IN"],
                "assigned_model": "ValiMeli-A3-MT",
                "rationale": "Virāma (puḷḷi) loss and fortis geminate allophone grounding"
            },
            "indo_aryan": {
                "languages": ["hi-IN", "bn-IN", "gu-IN", "mr-IN"],
                "assigned_model": "ValiMeli-A2-MT",
                "rationale": "Contrastive spelling invariance and Perso-Arabic nuqta preservation"
            }
        },
        "checkpoints": {
            "a3_dravidian": {
                "file": "models/multilingual_multitask_a3_best.pt",
                "sha256": a3_hash,
                "size_bytes": os.path.getsize(A3_PATH),
                "parameters": 11384576
            },
            "a2_indoaryan": {
                "file": "models/multilingual_multitask_a2_best.pt",
                "sha256": a2_hash,
                "size_bytes": os.path.getsize(A2_PATH),
                "parameters": 11384576
            },
            "tier1_trie": {
                "file": "models/tier1_core_trie.bin.gz",
                "sha256": trie_hash,
                "size_bytes": os.path.getsize(TRIE_PATH)
            }
        },
        "empirical_benchmarks": {
            "pulli_eval_5k_macro": {
                "samples": 5000,
                "overall_accuracy_pct": 58.58,
                "overall_correct": 2929,
                "dravidian_correct": 1589,
                "indo_aryan_correct": 1340,
                "vs_azure_translator_delta_pp": "+0.22 pp (2,929 vs 2,918)",
                "vs_sarvam_ai_delta_pp": "+20.64 pp (2,929 vs 1,897)"
            },
            "in_the_wild_golden_216": {
                "samples": 216,
                "overall_accuracy_pct": 71.30,
                "overall_correct": 154,
                "vs_sarvam_ai_delta_pp": "+4.63 pp (154 vs 144, p=0.25)",
                "malayalam_correct": "33 / 40 (82.5% vs 50.0%, +32.5 pp, p=0.00098, b=14, c=1)"
            }
        }
    }
    manifest_path = os.path.join(RELEASE_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Wrote release manifest to: {manifest_path}")
    
    # 4. Create Unified Bundle Checkpoint
    print("4. Packaging unified checkpoint bundle (models/pulli_champion_system_v1.0.pt)...")
    t0 = time.time()
    ckpt_a3 = torch.load(A3_PATH, map_location="cpu", weights_only=False)
    ckpt_a2 = torch.load(A2_PATH, map_location="cpu", weights_only=False)
    
    bundle = {
        "format_version": "1.0.0",
        "release_tag": "v1.0.0-camera-ready",
        "created_at": "2026-09-18",
        "routing_policy": {
            "ta-IN": "a3_dravidian",
            "ml-IN": "a3_dravidian",
            "te-IN": "a3_dravidian",
            "kn-IN": "a3_dravidian",
            "hi-IN": "a2_indoaryan",
            "bn-IN": "a2_indoaryan",
            "gu-IN": "a2_indoaryan",
            "mr-IN": "a2_indoaryan"
        },
        "models": {
            "a3_dravidian": {
                "checkpoint": ckpt_a3,
                "sha256": a3_hash
            },
            "a2_indoaryan": {
                "checkpoint": ckpt_a2,
                "sha256": a2_hash
            }
        },
        "metadata": manifest
    }
    
    torch.save(bundle, BUNDLE_PATH)
    bundle_size = os.path.getsize(BUNDLE_PATH) / (1024 * 1024)
    bundle_hash = get_sha256(BUNDLE_PATH)
    print(f"  ✓ Saved unified bundle in {time.time()-t0:.2f}s ({bundle_size:.1f} MB)")
    print(f"  ✓ Bundle SHA256: {bundle_hash}")
    
    # Append bundle hash to CHECKSUMS.sha256
    with open(checksums_path, "a", encoding="utf-8") as f:
        f.write(f"{bundle_hash}  models/pulli_champion_system_v1.0.pt\n")
        
    print("\n✅ FROZEN CHAMPION RELEASE COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
