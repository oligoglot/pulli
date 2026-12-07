#!/usr/bin/env python3
"""
Project Pulli — Comprehensive Benchmark Against Cached Sarvam Transliteration Suite
Compares:
  1. Sarvam AI (Cached Production Responses across 1,326 queries)
  2. ValiMeli-A1-MT (3.2M Base Multi-Task Checkpoint)
  3. ValiMeli-A2-MT (3.2M Vowel-Collapse Augmented Checkpoint)
  4. IndicXlit-A0 (3.2M Multilingual Baseline)

Evaluates on Official Holdout Ground-Truth Partitions:
  - Native Words Exact Match (EM %) & Character Error Rate (CER %)
  - Named Entities Exact Match (EM %)
  - Combined EM % and CER %

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import math
import time
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VALIMELI_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), "valimeli")
DATA_DIR = os.path.join(VALIMELI_DIR, "scratch", "valimeli", "data")
CACHE_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "sarvam_master_cache.json")
REPORT_FILE = os.path.join(WORKSPACE_DIR, "benchmarks", "sarvam", "cached_sarvam_benchmark_results.json")

LANG_CONFIG = {
    "ta-IN": {"iso": "tam", "prefix": "__ta__", "name": "Tamil"},
    "ml-IN": {"iso": "mal", "prefix": "__ml__", "name": "Malayalam"},
    "te-IN": {"iso": "tel", "prefix": "__te__", "name": "Telugu"},
    "kn-IN": {"iso": "kan", "prefix": "__kn__", "name": "Kannada"},
    "hi-IN": {"iso": "hin", "prefix": "__hi__", "name": "Hindi"},
    "bn-IN": {"iso": "ben", "prefix": "__bn__", "name": "Bengali"},
    "gu-IN": {"iso": "guj", "prefix": "__gu__", "name": "Gujarati"},
    "mr-IN": {"iso": "mar", "prefix": "__mr__", "name": "Marathi"}
}

# =====================================================================
# 1. MODEL ARCHITECTURE & VOCAB
# =====================================================================

class MultilingualVocab:
    PAD = "<PAD>"
    SOS = "<SOS>"
    EOS = "<EOS>"
    UNK = "<UNK>"
    def __init__(self):
        self.t2i = {self.PAD: 0, self.SOS: 1, self.EOS: 2, self.UNK: 3}
        self.i2t = {0: self.PAD, 1: self.SOS, 2: self.EOS, 3: self.UNK}
        self.n = 4
    def encode(self, tokens: List[str]) -> List[int]:
        return [self.t2i[self.SOS]] + [self.t2i.get(t, self.t2i[self.UNK]) for t in tokens] + [self.t2i[self.EOS]]
    def decode(self, indices: List[int]) -> str:
        out = []
        for idx in indices:
            if idx in {0, 1}:
                continue
            if idx == 2:
                break
            out.append(self.i2t.get(idx, ""))
        return "".join(out)

import __main__
__main__.MultilingualVocab = MultilingualVocab

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

class InferenceTransformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256, nhead: int = 4, num_layers: int = 6, dim_feedforward: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=256)
        
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, tgt_vocab_size)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def greedy_decode(self, src: torch.Tensor, max_len: int = 35) -> List[List[int]]:
        self.eval()
        device = src.device
        batch_size = src.size(0)
        with torch.no_grad():
            src_mask = (src == 0)
            src_emb = self.pos_encoder(self.src_embed(src) * math.sqrt(self.d_model))
            memory = self.encoder(src_emb, src_key_padding_mask=src_mask)
            tgt_indices = torch.full((batch_size, 1), 1, dtype=torch.long, device=device)
            decoded = [[] for _ in range(batch_size)]
            finished = [False] * batch_size
            for _ in range(max_len):
                tgt_emb = self.pos_encoder(self.tgt_embed(tgt_indices) * math.sqrt(self.d_model))
                causal_mask = self.generate_square_subsequent_mask(tgt_indices.size(1), device)
                out = self.decoder(tgt_emb, memory, tgt_mask=causal_mask, memory_key_padding_mask=src_mask)
                next_tok = self.out_proj(out[:, -1]).argmax(dim=-1)
                for b in range(batch_size):
                    if not finished[b]:
                        tok = next_tok[b].item()
                        if tok == 2:
                            finished[b] = True
                        else:
                            decoded[b].append(tok)
                if all(finished):
                    break
                tgt_indices = torch.cat((tgt_indices, next_tok.unsqueeze(1)), dim=1)
        return decoded

class ModelEvaluator:
    def __init__(self, ckpt_path: str, device: torch.device, name: str):
        self.device = device
        self.name = name
        self.loaded = False
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            self.src_vocab = ckpt["src_vocab"]
            self.tgt_vocab = ckpt["tgt_vocab"]
            self.model = InferenceTransformer(self.src_vocab.n, self.tgt_vocab.n).to(device)
            filtered = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("aux_phono_proj")}
            self.model.load_state_dict(filtered, strict=False)
            self.model.eval()
            self.loaded = True

    def transliterate_batch(self, words: List[str], lang_prefix: str) -> List[str]:
        if not self.loaded or not words:
            return [""] * len(words)
        encoded_list = [self.src_vocab.encode([lang_prefix] + list(w.lower().strip()[:35])) for w in words]
        max_len = max(len(enc) for enc in encoded_list)
        padded = [enc + [0] * (max_len - len(enc)) for enc in encoded_list]
        t = torch.tensor(padded, dtype=torch.long, device=self.device)
        indices = self.model.greedy_decode(t)
        return [self.tgt_vocab.decode(idx) for idx in indices]

# =====================================================================
# 2. METRICS & GROUND TRUTH MAPPING
# =====================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

def calculate_metrics(preds: List[str], refs: List[str], sources: List[str]) -> Dict[str, Any]:
    def _subset(p_list, r_list):
        if not p_list:
            return {"exact_match": 0.0, "cer": 0.0, "count": 0}
        exact = sum(1 for p, r in zip(p_list, r_list) if p.strip().lower() == r.strip().lower())
        dist = sum(levenshtein_distance(p.strip().lower(), r.strip().lower()) for p, r in zip(p_list, r_list))
        chars = sum(len(r.strip().lower()) for r in r_list)
        return {
            "exact_match": (exact / len(p_list)) * 100.0,
            "cer": (dist / max(chars, 1)) * 100.0,
            "count": len(p_list)
        }
        
    nat_p, nat_r = [], []
    ne_p, ne_r = [], []
    for p, r, s in zip(preds, refs, sources):
        if s in {"Dakshina", "AK-Freq", "native"}:
            nat_p.append(p)
            nat_r.append(r)
        else:
            ne_p.append(p)
            ne_r.append(r)
            
    return {
        "combined": _subset(preds, refs),
        "native": _subset(nat_p, nat_r),
        "ner": _subset(ne_p, ne_r)
    }

def load_ground_truth_index(iso: str) -> Dict[str, Tuple[str, str]]:
    """Builds a lookup table: roman -> (indic_ground_truth, source_tag)."""
    index = {}
    path = os.path.join(DATA_DIR, f"extracted_{iso}", f"{iso}_test.json")
    if not os.path.exists(path):
        return index
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                n = obj.get("native word") or obj.get("indic")
                r = obj.get("english word") or obj.get("roman")
                s = obj.get("source", "native")
                if n and r:
                    index[str(r).lower().strip()] = (str(n).strip(), str(s).strip())
            except Exception:
                continue
    return index

# =====================================================================
# 3. BENCHMARK EXECUTION
# =====================================================================

def run_cached_benchmark():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("\n" + "=" * 90)
    print(" PROJECT PULLI — BENCHMARK EVALUATION AGAINST CACHED SARVAM TRANSLITERATION SUITE")
    print(f" Compute Device: {device} | Cache Source: {CACHE_FILE}")
    print("=" * 90)
    
    if not os.path.exists(CACHE_FILE):
        print(f"❌ Error: Cache file not found at {CACHE_FILE}")
        return

    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)
    print(f" -> Loaded {len(cache):,} cached Sarvam API outputs across 8 languages\n")

    # Load models
    models_dir = os.path.join(WORKSPACE_DIR, "models")
    a1_evaluator = ModelEvaluator(os.path.join(models_dir, "multilingual_multitask_scaling_best.pt"), device, "ValiMeli-A1-MT (3.2M)")
    a2_evaluator = ModelEvaluator(os.path.join(models_dir, "multilingual_multitask_a2_best.pt"), device, "ValiMeli-A2-MT (3.2M)")
    a0_evaluator = ModelEvaluator(os.path.join(models_dir, "multilingual_scaling_best.pt"), device, "IndicXlit-A0 (3.2M)")

    print(f" -> Loaded ValiMeli-A1-MT: {'✅' if a1_evaluator.loaded else '❌'}")
    print(f" -> Loaded ValiMeli-A2-MT: {'✅' if a2_evaluator.loaded else '❌'}")
    print(f" -> Loaded IndicXlit-A0:   {'✅' if a0_evaluator.loaded else '❌'}\n")

    full_results = {}
    
    # Process each language
    for lang_code, cfg in LANG_CONFIG.items():
        iso = cfg["iso"]
        pfx = cfg["prefix"]
        lang_name = cfg["name"]
        
        gt_index = load_ground_truth_index(iso)
        
        # Filter queries for this language
        lang_queries = []
        sarvam_preds = []
        ground_truths = []
        sources = []
        
        for k, sarvam_out in cache.items():
            if k.startswith(f"{lang_code}:"):
                roman = k.split(":", 1)[1].strip()
                if roman in gt_index:
                    indic_ref, src_tag = gt_index[roman]
                    lang_queries.append(roman)
                    sarvam_preds.append(sarvam_out.strip())
                    ground_truths.append(indic_ref)
                    sources.append(src_tag)
                    
        if not lang_queries:
            continue

        # In-House Model Predictions
        a1_preds = a1_evaluator.transliterate_batch(lang_queries, pfx) if a1_evaluator.loaded else []
        a2_preds = a2_evaluator.transliterate_batch(lang_queries, pfx) if a2_evaluator.loaded else []
        a0_preds = a0_evaluator.transliterate_batch(lang_queries, pfx) if a0_evaluator.loaded else []

        # Calculate metrics
        m_sarvam = calculate_metrics(sarvam_preds, ground_truths, sources)
        m_a1 = calculate_metrics(a1_preds, ground_truths, sources) if a1_preds else None
        m_a2 = calculate_metrics(a2_preds, ground_truths, sources) if a2_preds else None
        m_a0 = calculate_metrics(a0_preds, ground_truths, sources) if a0_preds else None

        print("-" * 90)
        print(f" 🌐 {lang_name.upper()} ({lang_code}) — {len(lang_queries)} CACHED SAMPLES (Native: {m_sarvam['native']['count']} | NER: {m_sarvam['ner']['count']})")
        print("-" * 90)
        print(f" {'Model / Engine':<32} | {'Native EM %':<12} | {'NER EM %':<10} | {'Combined EM %':<14} | {'CER %':<8}")
        print("-" * 90)
        print(f" {'Sarvam AI (Production API)':<32} | {m_sarvam['native']['exact_match']:<11.2f}% | {m_sarvam['ner']['exact_match']:<9.2f}% | {m_sarvam['combined']['exact_match']:<13.2f}% | {m_sarvam['combined']['cer']:<7.2f}%")
        
        if m_a1 and lang_code == "ta-IN":
            print(f" {'ValiMeli-A1-MT (In-House)':<32} | {m_a1['native']['exact_match']:<11.2f}% | {m_a1['ner']['exact_match']:<9.2f}% | {m_a1['combined']['exact_match']:<13.2f}% | {m_a1['combined']['cer']:<7.2f}%")
            
        if m_a2:
            print(f" {'ValiMeli-A2-MT (In-House)':<32} | {m_a2['native']['exact_match']:<11.2f}% | {m_a2['ner']['exact_match']:<9.2f}% | {m_a2['combined']['exact_match']:<13.2f}% | {m_a2['combined']['cer']:<7.2f}%")
            
        if m_a0:
            print(f" {'IndicXlit-A0 (In-House Baseline)':<32} | {m_a0['native']['exact_match']:<11.2f}% | {m_a0['ner']['exact_match']:<9.2f}% | {m_a0['combined']['exact_match']:<13.2f}% | {m_a0['combined']['cer']:<7.2f}%")
        print()

        full_results[lang_code] = {
            "name": lang_name,
            "sample_count": len(lang_queries),
            "sarvam": m_sarvam,
            "a1_mt": m_a1,
            "a2_mt": m_a2,
            "a0": m_a0
        }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print("=" * 90)
    print(f"⭐ Saved detailed comparison report to: {REPORT_FILE}")
    print("=" * 90 + "\n")

if __name__ == "__main__":
    run_cached_benchmark()
