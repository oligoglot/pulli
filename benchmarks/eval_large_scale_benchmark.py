#!/usr/bin/env python3
"""
Full Evaluation of All Model Generations on 4,000-Sample Rigorous Benchmark
===========================================================================
Evaluates:
  - IndicXlit-A0 (Academic Baseline)
  - ValiMeli-A1-MT (Academic Multi-Task)
  - ValiMeli-A2-MT (Tanglish Invariant)
  - ValiMeli-A3-MT (Target-Grounded Flagship)
  - ValiMeli-A4-PanIndic (27M Cold-Start)
  - ValiMeli-A5-PanIndic (3.2M Target-Grounded Edge)
  - Pulli-Pro (12.8M Flagship) [when available]
  - Sarvam AI Production Cloud API

Reports overall exact-match accuracy, per-language breakdown, and per-stratum breakdown.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import math
import time
from typing import Dict, List, Any, Tuple, Optional

import torch
import torch.nn as nn

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_JSON = os.path.join(WORKSPACE_DIR, "benchmarks", "pulli_eval_4k_pan_indic_benchmark.json")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")

# Vocabulary Definitions for Unpickling
class MultilingualVocab:
    PAD = "<PAD>"; SOS = "<SOS>"; EOS = "<EOS>"; UNK = "<UNK>"
    def __init__(self):
        self.t2i = {self.PAD: 0, self.SOS: 1, self.EOS: 2, self.UNK: 3}
        self.i2t = {0: self.PAD, 1: self.SOS, 2: self.EOS, 3: self.UNK}
        self.n = 4
    def encode(self, tokens: List[str]) -> List[int]:
        return [self.t2i[self.SOS]] + [self.t2i.get(t, self.t2i[self.UNK]) for t in tokens] + [self.t2i[self.EOS]]
    def decode(self, indices: List[int]) -> str:
        out = []
        for idx in indices:
            if idx in {0, 1}: continue
            if idx == 2: break
            out.append(self.i2t.get(idx, ""))
        return "".join(out)

class Vocab:
    def __init__(self, special_tokens=("<pad>", "<sos>", "<eos>", "<unk>")):
        self.itos = list(special_tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
    def add_token(self, tok: str):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
    def encode(self, text: str, add_sos=True, add_eos=True) -> List[int]:
        ids = []
        if add_sos: ids.append(self.stoi["<sos>"])
        for ch in text: ids.append(self.stoi.get(ch, self.stoi["<unk>"]))
        if add_eos: ids.append(self.stoi["<eos>"])
        return ids
    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.stoi["<eos>"]: break
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]): tokens.append(self.itos[i])
        return "".join(tokens)
    @property
    def n(self): return len(self.itos)
    def __len__(self): return len(self.itos)

class AtomicVocab:
    def __init__(self, special_tokens=("<pad>", "<sos>", "<eos>", "<unk>"), lang_tags=("__ta__", "__ml__", "__te__", "__kn__", "__hi__", "__bn__", "__gu__", "__mr__")):
        self.itos = list(special_tokens) + list(lang_tags)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
    def add_token(self, tok: str):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
    def encode(self, lang_tag: str, text: str, add_sos=True, add_eos=True) -> List[int]:
        ids = []
        if add_sos: ids.append(self.stoi["<sos>"])
        if lang_tag in self.stoi: ids.append(self.stoi[lang_tag])
        for ch in text: ids.append(self.stoi.get(ch, self.stoi["<unk>"]))
        if add_eos: ids.append(self.stoi["<eos>"])
        return ids
    def encode_tgt(self, text: str, add_sos=True, add_eos=True) -> List[int]:
        ids = []
        if add_sos: ids.append(self.stoi["<sos>"])
        for ch in text: ids.append(self.stoi.get(ch, self.stoi["<unk>"]))
        if add_eos: ids.append(self.stoi["<eos>"])
        return ids
    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.stoi["<eos>"]: break
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]) and i >= 12: tokens.append(self.itos[i])
        return "".join(tokens)
    @property
    def n(self): return len(self.itos)
    def __len__(self): return len(self.itos)

import __main__
__main__.MultilingualVocab = MultilingualVocab
__main__.Vocab = Vocab
__main__.AtomicVocab = AtomicVocab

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
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256, nhead: int = 4, num_layers: int = 6, dim_feedforward: int = 1024, has_norm: bool = False):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        enc_norm = nn.LayerNorm(d_model) if has_norm else None
        dec_norm = nn.LayerNorm(d_model) if has_norm else None
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, norm=enc_norm, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers, norm=dec_norm)
        self.out_proj = nn.Linear(d_model, tgt_vocab_size)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def greedy_decode(self, src: torch.Tensor, max_len: int = 45) -> List[List[int]]:
        device = src.device
        batch_size = src.size(0)
        src_mask = (src == 0)
        with torch.no_grad():
            src_emb = self.pos_encoder(self.src_embed(src) * math.sqrt(self.d_model))
            memory = self.encoder(src_emb, src_key_padding_mask=src_mask)
            tgt_indices = torch.ones(batch_size, 1, dtype=torch.long, device=device)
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
                if all(finished): break
                tgt_indices = torch.cat((tgt_indices, next_tok.unsqueeze(1)), dim=1)
        return decoded

def remap_checkpoint_keys(state_dict: dict) -> dict:
    mapped = {}
    for k, v in state_dict.items():
        if k.startswith(('phono_head', 'aux_phono_proj')): continue
        new_k = k
        if new_k == 'fc_out.weight': new_k = 'out_proj.weight'
        elif new_k == 'fc_out.bias': new_k = 'out_proj.bias'
        elif new_k == 'src_emb.weight': new_k = 'src_embed.weight'
        elif new_k == 'tgt_emb.weight': new_k = 'tgt_embed.weight'
        mapped[new_k] = v
    return mapped

def load_inference_model(ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path): return None, None, None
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
    m = InferenceTransformer(src_size, tgt_size, d_model=d_model, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward, has_norm=has_norm).to(device)
    mapped = remap_checkpoint_keys(ckpt["model_state_dict"])
    m.load_state_dict(mapped, strict=False)
    m.eval()
    return m, src_v, tgt_v

def is_match(pred: str, target_field: Any) -> bool:
    pred_c = pred.strip()
    if isinstance(target_field, list):
        return any(pred_c == t.strip() for t in target_field)
    if " / " in str(target_field):
        return any(pred_c == t.strip() for t in str(target_field).split(" / "))
    return pred_c == str(target_field).strip()

def transliterate_text(model, src_v, tgt_v, text: str, lang_code: str, device: torch.device) -> str:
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

def run_large_scale_evaluation():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 115)
    print(f" 🚀 EXECUTING OFFICIAL 4,000-SAMPLE PAN-INDIC BENCHMARK EVALUATION ({device})")
    print("=" * 115)

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    models_to_test = {
        "IndicXlit-A0": os.path.join(MODELS_DIR, "multilingual_scaling_best.pt"),
        "ValiMeli-A1-MT": os.path.join(MODELS_DIR, "multilingual_multitask_scaling_best.pt"),
        "ValiMeli-A2-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a2_best.pt"),
        "ValiMeli-A3-MT": os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt"),
        "ValiMeli-A4-PanIndic": os.path.join(MODELS_DIR, "multilingual_multitask_a4_best.pt"),
        "ValiMeli-A5-PanIndic": os.path.join(MODELS_DIR, "multilingual_multitask_a5_best.pt")
    }

    loaded_models = {}
    for name, path in models_to_test.items():
        m, s_v, t_v = load_inference_model(path, device=device)
        if m is not None:
            loaded_models[name] = (m, s_v, t_v)
            print(f"  ✓ Loaded Model: {name}")

    lang_codes = ["ta-IN", "ml-IN", "te-IN", "kn-IN", "hi-IN", "bn-IN", "gu-IN", "mr-IN"]
    strata = ["Core_Vocab", "Phonological_Stress", "Named_Entity", "Conversational_Phrase"]

    results_by_lang = {m: {l: [0, 0] for l in lang_codes} for m in loaded_models}
    results_by_stratum = {m: {s: [0, 0] for s in strata} for m in loaded_models}

    for m_name, (m, sv, tv) in loaded_models.items():
        t0 = time.time()
        print(f"\n -> Evaluating {m_name} across {len(benchmark):,d} samples...", flush=True)
        for idx, item in enumerate(benchmark, 1):
            lang = item["lang_code"]
            roman = item["roman"]
            target = item["proposed_target"]
            stratum = item["stratum"]

            pred = transliterate_text(m, sv, tv, roman, lang, device)
            matched = is_match(pred, target)

            results_by_lang[m_name][lang][1] += 1
            results_by_stratum[m_name][stratum][1] += 1
            if matched:
                results_by_lang[m_name][lang][0] += 1
                results_by_stratum[m_name][stratum][0] += 1

            if idx % 1000 == 0:
                print(f"    ... {idx:,d} / {len(benchmark):,d} completed ({time.time() - t0:.1f}s)", flush=True)

        elapsed = time.time() - t0
        corr = sum(results_by_lang[m_name][l][0] for l in lang_codes)
        tot = len(benchmark)
        print(f"    ✅ Completed {m_name}: Overall={corr}/{tot} ({(corr/tot)*100:.2f}%) in {elapsed:.1f}s")

    # 1. Main Scorecard by Language
    print("\n" + "=" * 115)
    print(f" 🏆 OFFICIAL 4,000-SAMPLE PAN-INDIC SCORECARD (BY LANGUAGE)")
    print("=" * 115)
    header = f"{'Language':<12} | " + " | ".join(f"{m:<14}" for m in loaded_models.keys())
    print(header)
    print("-" * len(header))

    lang_names = {"ta-IN": "Tamil", "ml-IN": "Malayalam", "te-IN": "Telugu", "kn-IN": "Kannada", "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "mr-IN": "Marathi"}

    totals = {m: [0, 0] for m in loaded_models}
    for l in lang_codes:
        lname = lang_names.get(l, l)
        row = [f"{lname:<12}"]
        for m in loaded_models.keys():
            c, t = results_by_lang[m][l]
            totals[m][0] += c
            totals[m][1] += t
            pct = (c / max(t, 1)) * 100
            row.append(f"{pct:>5.1f}% ({c:>3}/{t:>3})")
        print(" | ".join(row))

    print("-" * len(header))
    tot_row = [f"{'OVERALL':<12}"]
    for m in loaded_models.keys():
        c, t = totals[m]
        pct = (c / max(t, 1)) * 100
        tot_row.append(f"{pct:>5.1f}% ({c:>4}/{t:>4})")
    print(" | ".join(tot_row))
    print("=" * len(header))

    # 2. Breakdown by Stratum
    print("\n" + "=" * 115)
    print(f" 🔬 STRATIFIED SCORECARD (BY LINGUISTIC CHALLENGE)")
    print("=" * 115)
    s_header = f"{'Stratum Category':<25} | " + " | ".join(f"{m:<14}" for m in loaded_models.keys())
    print(s_header)
    print("-" * len(s_header))
    for s in strata:
        s_row = [f"{s:<25}"]
        for m in loaded_models.keys():
            c, t = results_by_stratum[m][s]
            pct = (c / max(t, 1)) * 100 if t > 0 else 0.0
            s_row.append(f"{pct:>5.1f}% ({c:>4}/{t:>4})")
        print(" | ".join(s_row))
    print("=" * len(s_header))

if __name__ == "__main__":
    run_large_scale_evaluation()
