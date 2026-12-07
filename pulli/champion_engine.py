"""
Project Pulli: Frozen Champion System Engine
============================================
Provides an authoritative, reproducible inference interface for the Project Pulli Champion System.
Routes Dravidian scripts (Tamil, Malayalam, Telugu, Kannada) to ValiMeli-A3-MT and
Indo-Aryan scripts (Hindi, Bengali, Gujarati, Marathi) to ValiMeli-A2-MT.

Includes automatic cryptographic verification against frozen SHA-256 release checksums.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import hashlib
import time
from typing import Dict, List, Any, Tuple, Optional

import torch

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from benchmarks.sarvam.eval_golden_suite_all_models import (
    load_inference_model,
    transliterate_text
)
from benchmarks.eval_5k_pan_indic_benchmark import batch_transliterate_inputs

FROZEN_SHA256 = {
    "a3_dravidian": "f9c7f0ca086fd9d85352891935d343b24ed76d7bfb7792975b904f3525036306",
    "a2_indoaryan": "9cf8daf2f8647bf13ced7852be2117401813dea06586a33866243562f0e34527"
}

DRAVIDIAN_LANGS = {"ta-IN", "ml-IN", "te-IN", "kn-IN"}
INDO_ARYAN_LANGS = {"hi-IN", "bn-IN", "gu-IN", "mr-IN"}

class PulliChampionEngine:
    """
    Unified Champion Inference Engine with family-adaptive routing.
    """
    def __init__(self, models_dir: Optional[str] = None, device: Optional[torch.device] = None, verify_checksums: bool = True):
        self.workspace_dir = WORKSPACE_DIR
        self.models_dir = models_dir or os.path.join(self.workspace_dir, "models")
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.verify_checksums = verify_checksums
        
        self.a3_path = os.path.join(self.models_dir, "multilingual_multitask_a3_best.pt")
        self.a2_path = os.path.join(self.models_dir, "multilingual_multitask_a2_best.pt")
        
        if self.verify_checksums:
            self._verify_hashes()
            
        # Load models
        print(f"Loading Pulli Champion System on {self.device}...")
        self.m3, self.sv3, self.tv3 = load_inference_model(self.a3_path, device=self.device)
        self.m2, self.sv2, self.tv2 = load_inference_model(self.a2_path, device=self.device)
        print("  ✓ Dravidian Specialist (A3) and Indo-Aryan Specialist (A2) ready.")
        
    def _verify_hashes(self):
        for name, path, expected in [("A3", self.a3_path, FROZEN_SHA256["a3_dravidian"]),
                                     ("A2", self.a2_path, FROZEN_SHA256["a2_indoaryan"])]:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            actual = h.hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {name} checkpoint!\nExpected: {expected}\nActual:   {actual}")

    def transliterate(self, text: str, lang_code: str) -> str:
        """
        Transliterates Roman input into target Indic script using frozen champion routing.
        """
        if lang_code in DRAVIDIAN_LANGS:
            return transliterate_text(self.m3, self.sv3, self.tv3, text, lang_code, self.device)
        else:
            return transliterate_text(self.m2, self.sv2, self.tv2, text, lang_code, self.device)

    def batch_transliterate(self, items: List[Tuple[str, str]], batch_size: int = 256) -> List[str]:
        """
        Batch transliterates a list of (roman_text, lang_code) tuples with family-adaptive routing.
        """
        dravidian_items = [(idx, it) for idx, it in enumerate(items) if it[1] in DRAVIDIAN_LANGS]
        indo_aryan_items = [(idx, it) for idx, it in enumerate(items) if it[1] not in DRAVIDIAN_LANGS]
        
        results = [""] * len(items)
        
        if dravidian_items:
            d_tuples = [it[1] for it in dravidian_items]
            d_preds = batch_transliterate_inputs(self.m3, self.sv3, self.tv3, d_tuples, device=self.device, batch_size=batch_size)
            for (orig_idx, _), pred in zip(dravidian_items, d_preds):
                results[orig_idx] = pred
                
        if indo_aryan_items:
            ia_tuples = [it[1] for it in indo_aryan_items]
            ia_preds = batch_transliterate_inputs(self.m2, self.sv2, self.tv2, ia_tuples, device=self.device, batch_size=batch_size)
            for (orig_idx, _), pred in zip(indo_aryan_items, ia_preds):
                results[orig_idx] = pred
                
        return results

    @classmethod
    def load_release(cls, release_tag: str = "v1.0.0-camera-ready", device: Optional[torch.device] = None):
        """Helper to instantiate the engine for a release tag."""
        return cls(device=device, verify_checksums=True)
