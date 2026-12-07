#!/usr/bin/env python3
"""
[PRIVATE PULLI BENCHMARK — STRICTLY ISOLATED FROM VALIMELI REPO]
Project Pulli — Comprehensive 8-Language Benchmark: Best In-House Models vs Sarvam AI Production API

Models evaluated per language:
  - Tamil (ta-IN): ValiMeli Multilingual-A1-MT (3.2M Multi-Task Model with Stop-Voicing)
  - Malayalam (ml-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Telugu (te-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Kannada (kn-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Hindi (hi-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Bengali (bn-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Gujarati (gu-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)
  - Marathi (mr-IN): IndicXlit Multilingual-A0 (3.2M Co-Trained Baseline)

Evaluates 250 stratified holdout test pairs per language (2,000 test samples total).
"""

import os
import sys
import json
import math
import time
import random
import urllib.request
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRATCH_DIR = os.path.join(WORKSPACE_DIR, "scratch", "valimeli")
DATA_DIR = os.path.join(SCRATCH_DIR, "data")
RUNS_DIR = os.path.join(SCRATCH_DIR, "runs")
CACHE_FILE = os.path.join(SCRATCH_DIR, "sarvam_master_cache.json")
RESULTS_FILE = os.path.join(SCRATCH_DIR, "sarvam_8lang_benchmark_report.json")

SARVAM_API_URL = "https://api.sarvam.ai/transliterate"

# Load API key
env_path = os.path.join(WORKSPACE_DIR, ".env")
api_key = ""
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            if line.startswith("SARVAM_API_KEY="):
                api_key = line.strip().split("=", 1)[1]
                break

# Load cache
CACHE = {}
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, "r") as f:
            CACHE = json.load(f)
    except Exception:
        CACHE = {}

def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(CACHE, f, ensure_ascii=False, indent=2)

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

class ModelWrapper:
    def __init__(self, checkpoint_path: str, device: torch.device):
        self.device = device
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.src_vocab = ckpt["src_vocab"]
        self.tgt_vocab = ckpt["tgt_vocab"]
        self.model = InferenceTransformer(
            self.src_vocab.n, self.tgt_vocab.n,
            d_model=256, nhead=4, num_layers=6, dim_feedforward=1024
        ).to(device)
        filtered = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("aux_phono_proj")}
        self.model.load_state_dict(filtered, strict=False)
        self.model.eval()

    def transliterate_single(self, text: str, lang_prefix: str) -> str:
        encoded = self.src_vocab.encode([lang_prefix] + list(text.lower().strip()[:35]))
        t = torch.tensor([encoded], dtype=torch.long, device=self.device)
        d = self.model.greedy_decode(t)[0]
        return self.tgt_vocab.decode(d)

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

def query_sarvam(text: str, target_lang: str) -> Tuple[str, float]:
    cache_key = f"{target_lang}:{text.lower().strip()}"
    if cache_key in CACHE:
        return CACHE[cache_key], 0.0

    headers = {"api-subscription-key": api_key, "Content-Type": "application/json"}
    payload = json.dumps({"input": text.strip(), "source_language_code": "en-IN", "target_language_code": target_lang}).encode("utf-8")
    req = urllib.request.Request(SARVAM_API_URL, data=payload, headers=headers, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out = data.get("transliterated_text", "").strip()
            lat = (time.time() - t0) * 1000.0
            CACHE[cache_key] = out
            return out, lat
    except Exception as e:
        return "", 0.0

def load_stratified_samples(lang: str, native_n: int = 125, ne_n: int = 125) -> List[Tuple[str, str, str]]:
    path = os.path.join(DATA_DIR, f"extracted_{lang}", f"{lang}_test.json")
    native_pairs, ne_pairs = [], []
    if not os.path.exists(path):
        return []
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
                    pair = (str(n).strip(), str(r).strip(), str(s).strip())
                    if s in {"Dakshina", "AK-Freq", "native"}:
                        native_pairs.append(pair)
                    else:
                        ne_pairs.append(pair)
            except Exception:
                continue
    random.seed(42)
    random.shuffle(native_pairs)
    random.shuffle(ne_pairs)
    selected = native_pairs[:native_n] + ne_pairs[:ne_n]
    random.shuffle(selected)
    return selected

LANG_SPECS = [
    {"iso": "tam", "code": "ta-IN", "prefix": "__ta__", "name": "Tamil", "use_mt": True},
    {"iso": "mal", "code": "ml-IN", "prefix": "__ml__", "name": "Malayalam", "use_mt": False},
    {"iso": "tel", "code": "te-IN", "prefix": "__te__", "name": "Telugu", "use_mt": False},
    {"iso": "kan", "code": "kn-IN", "prefix": "__kn__", "name": "Kannada", "use_mt": False},
    {"iso": "hin", "code": "hi-IN", "prefix": "__hi__", "name": "Hindi", "use_mt": False},
    {"iso": "ben", "code": "bn-IN", "prefix": "__bn__", "name": "Bengali", "use_mt": False},
    {"iso": "guj", "code": "gu-IN", "prefix": "__gu__", "name": "Gujarati", "use_mt": False},
    {"iso": "mar", "code": "mr-IN", "prefix": "__mr__", "name": "Marathi", "use_mt": False},
]

def run_benchmark():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading Models on Device: {device}...")
    
    # Load A1-MT for Tamil
    mt_model = ModelWrapper(os.path.join(RUNS_DIR, "multilingual_multitask_scaling_best.pt"), device)
    # Load A0 Baseline for other 7 languages
    a0_model = ModelWrapper(os.path.join(RUNS_DIR, "multilingual_scaling_best.pt"), device)
    
    print("\n" + "=" * 90)
    print(" PROJECT PULLI — 8-LANGUAGE BENCHMARK MATRIX (BEST IN-HOUSE MODELS VS SARVAM AI API)")
    print("=" * 90)
    
    all_results = {}
    
    for spec in LANG_SPECS:
        iso = spec["iso"]
        code = spec["code"]
        pfx = spec["prefix"]
        name = spec["name"]
        use_mt = spec["use_mt"]
        model = mt_model if use_mt else a0_model
        model_name = "ValiMeli-A1-MT" if use_mt else "IndicXlit-A0 (3.2M)"
        
        samples = load_stratified_samples(iso, native_n=125, ne_n=125)
        print(f"\nEvaluating {name} ({code}) with {model_name} on {len(samples)} samples...", flush=True)
        
        o_preds, s_preds, refs, sources, latencies = [], [], [], [], []
        
        for idx, (indic, roman, src) in enumerate(samples):
            o_out = model.transliterate_single(roman, lang_prefix=pfx)
            s_out, lat = query_sarvam(roman, code)
            if lat > 0:
                latencies.append(lat)
                time.sleep(0.02)
                
            o_preds.append(o_out)
            s_preds.append(s_out)
            refs.append(indic)
            sources.append(src)
            
        save_cache()
        
        def _calc(preds, tag_filter=None):
            sub_p, sub_r = [], []
            for p, r, s in zip(preds, refs, sources):
                is_nat = (s in {"Dakshina", "AK-Freq", "native"})
                if tag_filter == "native" and not is_nat:
                    continue
                if tag_filter == "ne" and is_nat:
                    continue
                sub_p.append(p)
                sub_r.append(r)
            if not sub_p:
                return {"em": 0.0, "cer": 0.0, "n": 0}
            em = sum(1 for p, r in zip(sub_p, sub_r) if p.strip().lower() == r.strip().lower()) / len(sub_p) * 100.0
            ed = sum(levenshtein_distance(p.strip().lower(), r.strip().lower()) for p, r in zip(sub_p, sub_r))
            ch = sum(len(r.strip().lower()) for r in sub_r)
            return {"em": em, "cer": (ed / max(ch, 1)) * 100.0, "n": len(sub_p)}
            
        o_comb = _calc(o_preds)
        o_nat = _calc(o_preds, "native")
        o_ne = _calc(o_preds, "ne")
        
        s_comb = _calc(s_preds)
        s_nat = _calc(s_preds, "native")
        s_ne = _calc(s_preds, "ne")
        
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        
        print(f" ► [{name.upper()}] Results (250 Samples):")
        print(f"    In-House ({model_name}): Combined EM: {o_comb['em']:5.2f}% | Native EM: {o_nat['em']:5.2f}% | NER EM: {o_ne['em']:5.2f}% | CER: {o_comb['cer']:5.2f}%")
        print(f"    Sarvam AI Production:   Combined EM: {s_comb['em']:5.2f}% | Native EM: {s_nat['em']:5.2f}% | NER EM: {s_ne['em']:5.2f}% | CER: {s_comb['cer']:5.2f}% (Lat: {avg_lat:.1f}ms)")
        
        all_results[iso] = {
            "name": name,
            "code": code,
            "model_used": model_name,
            "in_house": {"combined": o_comb, "native": o_nat, "ner": o_ne},
            "sarvam": {"combined": s_comb, "native": s_nat, "ner": s_ne, "avg_latency_ms": avg_lat}
        }
        
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n⭐ Completed full 8-language benchmark report saved to {RESULTS_FILE}!\n")

if __name__ == "__main__":
    run_benchmark()
