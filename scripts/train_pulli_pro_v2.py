#!/usr/bin/env python3
"""
Pulli-Pro-v2 Flagship Neural Model Training Pipeline
===================================================
Incorporates the 3 mandatory architectural and optimisation safeguards:
  1. Progressive Layer Warm-Start from Champion A3:
     - Embedding layers (src_emb, tgt_emb, pos_encoder) and Transformer layers 0–5
       transfer 100% directly from multilingual_multitask_a3_best.pt.
     - Top layers 6–7 (the deep representation capacity) are initialised with
       low-variance Gaussian weights (sigma = 0.02).
  2. Stabilised Optimisation with Learning Rate Warmup & Cosine Decay:
     - 2,500 warmup batches ramping linearly from 1e-6 to 3e-4.
     - Cosine annealing schedule decaying from 3e-4 to 1e-5.
     - Gradient norm clipping at 1.0 to eliminate gradient explosions.
  3. Calibrated Chat Jitter (P = 0.20):
     - Reduced from 0.65 to 0.20 to protect canonical vowel quantities (kantara -> ಕಾಂತಾರ,
       bharathiyar -> பாரதியார்) and dative geminates while retaining conversational robustness.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import json
import gzip
import math
import time
import random
import re
import argparse
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# 1. DIRECTORY CONFIGURATION & DEFAULT PATHS
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")
RUNS_DIR = os.path.join(WORKSPACE_DIR, "scratch", "valimeli", "runs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

PAN_INDIC_DATASET_FILE = os.path.join(DATA_DIR, "valimeli_a4_pan_indic_train.jsonl.gz")
A3_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "multilingual_multitask_a3_best.pt")
PRO_V2_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "pulli_pro_v2_best.pt")
INTERMEDIATE_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "pulli_pro_v2_intermediate.pt")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
NUM_PHONO_CLASSES = 7

LANG_TAG_LIST = ["__ta__", "__ml__", "__te__", "__kn__", "__hi__", "__bn__", "__gu__", "__mr__"]

# =====================================================================
# 2. ATOMIC VOCABULARY DEFINITION
# =====================================================================

class AtomicVocab:
    def __init__(self, special_tokens=("<pad>", "<sos>", "<eos>", "<unk>"), lang_tags=LANG_TAG_LIST):
        self.itos = list(special_tokens) + list(lang_tags)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def add_token(self, tok: str):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, lang_tag: str, text: str, add_sos=True, add_eos=True) -> List[int]:
        ids = []
        if add_sos:
            ids.append(self.stoi["<sos>"])
        if lang_tag in self.stoi:
            ids.append(self.stoi[lang_tag])
        for ch in text:
            ids.append(self.stoi.get(ch, self.stoi["<unk>"]))
        if add_eos:
            ids.append(self.stoi["<eos>"])
        return ids

    def encode_tgt(self, text: str, add_sos=True, add_eos=True) -> List[int]:
        ids = []
        if add_sos:
            ids.append(self.stoi["<sos>"])
        for ch in text:
            ids.append(self.stoi.get(ch, self.stoi["<unk>"]))
        if add_eos:
            ids.append(self.stoi["<eos>"])
        return ids

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.stoi["<eos>"]:
                break
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]) and i >= len(LANG_TAG_LIST) + 4:
                tokens.append(self.itos[i])
        return "".join(tokens)

    def __len__(self):
        return len(self.itos)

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
__main__.AtomicVocab = AtomicVocab
__main__.Vocab = AtomicVocab
__main__.MultilingualVocab = MultilingualVocab

# =====================================================================
# 3. TARGET-GROUNDED PAN-INDIC PHONOLOGY CLASSIFIER
# =====================================================================

DRAVIDIAN_VALLINAM = {'க', 'ச', 'ட', 'த', 'ப', 'ற', 'ക', 'ച', 'ട', 'ത', 'പ', 'റ', 'క', 'చ', 'ట', 'త', 'ప', 'ಕ', 'ಚ', 'ಟ', 'ತ', 'ಪ'}
DRAVIDIAN_MELLINAM = {'ங', 'ஞ', 'ண', 'ந', 'ம', 'ன', 'ങ', 'ഞ', 'ണ', 'ന', 'മ', 'ഩ', 'ఙ', 'ఞ', 'ణ', 'న', 'మ', 'ಙ', 'ಞ', 'ಣ', 'ನ', 'ಮ'}
DRAVIDIAN_IDAYINAM = {'ய', 'ர', 'ல', 'வ', 'ழ', 'ள', 'യ', 'ര', 'ല', 'വ', 'ഴ', 'ള', 'య', 'ర', 'ల', 'వ', 'ళ', 'ಯ', 'ರ', 'ಲ', 'ವ', 'ಳ'}
IA_ASPIRATED_STOPS = {'ख', 'घ', 'छ', 'झ', 'ठ', 'ढ', 'थ', 'ध', 'फ', 'भ', 'খ', 'ঘ', 'ছ', 'ঝ', 'ঠ', 'ঢ', 'থ', 'ধ', 'ফ', 'ভ', 'ખ', 'ઘ', 'છ', 'ઝ', 'ઠ', 'ઢ', 'થ', 'ધ', 'ફ', 'ભ'}
IA_NUQTA_CHARS = {'ज़', 'फ़', 'ख़', 'ग़', 'क़', 'ड़', 'ढ़', 'ज़', 'फ़', 'ख़', 'ग़', 'क़', 'ड़', 'ढ़'}
BENGALI_INHERENT_VOWELS = {'অ', 'ও', 'ো'}

def classify_target_phonology(tgt_text: str, lang_tag: str) -> int:
    """Supervised 100% on the true Target Indic Grapheme sequence."""
    if not tgt_text:
        return 0

    if '்' in tgt_text or '്' in tgt_text or '్' in tgt_text or '್' in tgt_text:
        for i in range(len(tgt_text) - 1):
            if tgt_text[i] in {'்', '്', '్', '್'} and tgt_text[i+1] in DRAVIDIAN_VALLINAM:
                return 3  # Geminate stop cluster

    if any(c in tgt_text for c in {'ं', 'ँ', 'ং', 'ঁ', 'ં', 'ੰ'}):
        return 5  # Coda Nasalisation

    if any(n in tgt_text for n in IA_NUQTA_CHARS) or '़' in tgt_text or '়' in tgt_text:
        return 6  # Nuqta Fricative

    if lang_tag == "__mr__" and 'ळ' in tgt_text:
        return 8  # Marathi Flap

    if lang_tag == "__bn__" and any(c in tgt_text for c in BENGALI_INHERENT_VOWELS):
        return 7  # Bengali O-shift

    if any(c in tgt_text for c in IA_ASPIRATED_STOPS):
        return 4  # Aspirated stop

    first_c = tgt_text[0]
    if first_c in DRAVIDIAN_VALLINAM:
        return 1  # Vallinam Hard Stop
    elif first_c in DRAVIDIAN_MELLINAM:
        return 2  # Mellinam Nasal
    elif first_c in DRAVIDIAN_IDAYINAM:
        return 9  # Idayinam Medial

    return 0

# =====================================================================
# 4. CALIBRATED CHAT JITTER AUGMENTATION (P = 0.20)
# =====================================================================

def augment_pan_indic_chat(roman: str, lang_tag: str, prob: float = 0.20) -> str:
    """
    Stochastically collapses chat Romanisations during training with calibrated P = 0.20.
    Protects canonical vowel length invariants while retaining conversational resilience.
    """
    if random.random() > prob:
        return roman

    s = roman.lower().strip()

    # 1. Pan-Indic Vowel-Collapse
    vowel_rules = [
        (r'aa', 'a'),
        (r'ii', 'i'),
        (r'ee', 'i' if random.random() < 0.5 else 'e'),
        (r'uu', 'u'),
        (r'oo', 'o' if random.random() < 0.5 else 'u'),
        (r'ai', 'ay' if random.random() < 0.5 else 'e')
    ]
    for pat, rep in vowel_rules:
        if random.random() < 0.5:
            s = re.sub(pat, rep, s)

    # 2. Indo-Aryan Coda Nasal Drop
    if lang_tag in {"__hi__", "__gu__", "__mr__", "__bn__"}:
        if s.endswith("in") and len(s) > 3 and random.random() < 0.5:
            s = s[:-2] + ("i" if random.random() < 0.5 else "e")
        elif s.endswith("n") and len(s) > 3 and random.random() < 0.4:
            s = s[:-1]

    # 3. Aspirate Dropping
    aspirates = [('bh', 'b'), ('dh', 'd'), ('th', 't'), ('kh', 'k'), ('gh', 'g'), ('ph', 'p'), ('ch', 'c')]
    for asp, plain in aspirates:
        if asp in s and random.random() < 0.35:
            s = s.replace(asp, plain)

    # 4. Perso-Arabic Conversational Substitutions
    if 'z' in s and random.random() < 0.5:
        s = s.replace('z', 'j')
    if 'f' in s and random.random() < 0.35:
        s = s.replace('f', 'ph')

    # 5. Bengali Inherent Vowel Variation
    if lang_tag == "__bn__":
        if 'o' in s and random.random() < 0.4:
            s = s.replace('o', 'a')
        elif 'a' in s and random.random() < 0.4:
            s = s.replace('a', 'o')

    return s

# =====================================================================
# 5. DATASET & COLLATOR
# =====================================================================

class PanIndicBalancedDataset(Dataset):
    def __init__(self, items_by_lang: Dict[str, List[Tuple[str, str]]], src_vocab: MultilingualVocab, tgt_vocab: MultilingualVocab, total_samples: int = 1000000, is_train: bool = True, jitter_prob: float = 0.20):
        self.items_by_lang = items_by_lang
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.is_train = is_train
        self.jitter_prob = jitter_prob
        self.lang_tags = list(items_by_lang.keys())

        raw_counts = np.array([len(items_by_lang[l]) for l in self.lang_tags], dtype=np.float64)
        scaled_counts = np.power(raw_counts, 0.5)
        self.lang_probs = scaled_counts / np.sum(scaled_counts)
        self.total_samples = total_samples

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        lang = np.random.choice(self.lang_tags, p=self.lang_probs)
        pair_idx = random.randint(0, len(self.items_by_lang[lang]) - 1)
        roman, indic = self.items_by_lang[lang][pair_idx]

        if self.is_train and self.jitter_prob > 0.0:
            roman_input = augment_pan_indic_chat(roman, lang, prob=self.jitter_prob)
        else:
            roman_input = roman

        phono_cls = classify_target_phonology(indic, lang)
        src_tokens = [lang] + list(roman_input.lower().strip()[:35])
        tgt_tokens = list(indic.strip()[:35])

        src_ids = self.src_vocab.encode(src_tokens)
        tgt_ids = self.tgt_vocab.encode(tgt_tokens)

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
            phono_cls
        )

def collate_fn(batch):
    srcs, tgts, phonos = zip(*batch)
    max_src = max(len(s) for s in srcs)
    max_tgt = max(len(t) for t in tgts)

    padded_src = torch.zeros(len(srcs), max_src, dtype=torch.long)
    padded_tgt = torch.zeros(len(tgts), max_tgt, dtype=torch.long)

    for i, (s, t) in enumerate(zip(srcs, tgts)):
        padded_src[i, :len(s)] = s
        padded_tgt[i, :len(t)] = t

    return padded_src, padded_tgt, torch.tensor(phonos, dtype=torch.long)

# =====================================================================
# 6. NEURAL TRANSFORMER ARCHITECTURE
# =====================================================================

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

class PulliProV2Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256, nhead: int = 4, num_layers: int = 8, dim_feedforward: int = 1024, num_phono_classes: int = 7):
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
        self.aux_phono_proj = nn.Linear(d_model, num_phono_classes)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        src_mask = (src == 0)
        tgt_mask = (tgt == 0)
        causal_mask = self.generate_square_subsequent_mask(tgt.size(1), src.device)

        src_emb = self.pos_encoder(self.src_embed(src) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb, src_key_padding_mask=src_mask)

        phono_logits = self.aux_phono_proj(memory[:, 0, :])

        tgt_emb = self.pos_encoder(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        out = self.decoder(tgt_emb, memory, tgt_mask=causal_mask, memory_key_padding_mask=src_mask, tgt_key_padding_mask=tgt_mask)
        logits = self.out_proj(out)
        return logits, phono_logits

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
            for _ in range(max_len):
                tgt_emb = self.pos_encoder(self.tgt_embed(tgt_indices) * math.sqrt(self.d_model))
                causal_mask = self.generate_square_subsequent_mask(tgt_indices.size(1), device)
                out = self.decoder(tgt_emb, memory, tgt_mask=causal_mask, memory_key_padding_mask=src_mask)
                logits = self.out_proj(out[:, -1, :])
                next_tokens = logits.argmax(dim=-1)

                for i in range(batch_size):
                    tok = next_tokens[i].item()
                    if tok != 2 and len(decoded[i]) < max_len:
                        decoded[i].append(tok)
                if (next_tokens == 2).all():
                    break
                tgt_indices = torch.cat((tgt_indices, next_tokens.unsqueeze(1)), dim=1)
        return decoded

# =====================================================================
# 7. WARM-START & SCHEDULER IMPLEMENTATION
# =====================================================================

def warm_start_from_a3(model: PulliProV2Transformer, a3_path: str, device: torch.device) -> int:
    """Transfers layers 0-5 from A3 checkpoint, keeping top layers 6-7 with Gaussian initialisation."""
    if not os.path.exists(a3_path):
        print(f"  ⚠️ A3 checkpoint not found at {a3_path}. Initialising cold.")
        return 0

    print(f" -> Loading A3 weights from {a3_path}...")
    ckpt = torch.load(a3_path, map_location=device, weights_only=False)
    st = ckpt.get("model_state_dict", ckpt)
    model_st = model.state_dict()

    matched = 0
    for k, v in st.items():
        if k in model_st and model_st[k].shape == v.shape:
            model_st[k] = v
            matched += 1

    model.load_state_dict(model_st)

    # Initialise new layers (encoder.layers.6, 7 and decoder.layers.6, 7) with low-variance Gaussian
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(target in name for target in [".layers.6.", ".layers.7."]):
                if "weight" in name and param.dim() > 1:
                    nn.init.normal_(param, mean=0.0, std=0.02)
                elif "bias" in name:
                    nn.init.zeros_(param)

    print(f"  ✓ Successfully warm-started {matched} weight tensors from A3-MT!")
    print(f"  ✓ Initialised upper layers 6–7 with low-variance Gaussian weights (sigma=0.02).")
    return matched

def get_cosine_warmup_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.033):
    """Linear warmup followed by cosine annealing."""
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# =====================================================================
# 8. TRAINING ENGINE
# =====================================================================

def train_pulli_pro_v2(
    dataset_path: str = PAN_INDIC_DATASET_FILE,
    a3_checkpoint: str = A3_CHECKPOINT_PATH,
    output_checkpoint: str = PRO_V2_CHECKPOINT_PATH,
    intermediate_checkpoint: str = INTERMEDIATE_CHECKPOINT_PATH,
    num_epochs: int = 5,
    samples_per_epoch: int = 1000000,
    batch_size: int = 256,
    peak_lr: float = 3e-4,
    warmup_steps: int = 2500,
    chat_jitter_prob: float = 0.20,
    log_file: Optional[str] = None
):
    print("=" * 90)
    print(" 🚀 INITIATING PULLI-PRO-V2 FLAGSHIP RETRAINING WITH 3 SAFEGUARDS")
    print(f"    Device: {DEVICE} | Batch Size: {batch_size} | Epochs: {num_epochs}")
    print(f"    Samples/Epoch: {samples_per_epoch:,d} | Peak LR: {peak_lr} | Warmup Steps: {warmup_steps}")
    print(f"    Chat Jitter Prob: P = {chat_jitter_prob:.2f} (Calibrated)")
    print("=" * 90)

    # 1. Ingest Dataset & Vocabularies
    print(f" -> Loading verified MultilingualVocab from {a3_checkpoint}...")
    a3_ckpt = torch.load(a3_checkpoint, map_location="cpu", weights_only=False)
    src_vocab = a3_ckpt["src_vocab"]
    tgt_vocab = a3_ckpt["tgt_vocab"]
    items_by_lang = {tag: [] for tag in LANG_TAG_LIST}

    print(f" -> Ingesting Pan-Indic dataset from {dataset_path}...")
    count = 0
    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            l = obj.get("lang", obj.get("lang_code", ""))
            if l not in items_by_lang:
                continue
            r = obj["roman"].strip()
            i = obj["indic"].strip()
            items_by_lang[l].append((r, i))
            count += 1
            if count % 5000000 == 0:
                print(f"    ... loaded {count:,d} pairs", flush=True)

    total_pairs = sum(len(v) for v in items_by_lang.values())
    print(f"    ✓ Total Pairs Loaded: {total_pairs:,d}")
    print(f"    ✓ Vocabularies: Source={len(src_vocab.t2i)}, Target={len(tgt_vocab.t2i)}")

    # 2. Build Datasets
    train_dataset = PanIndicBalancedDataset(
        items_by_lang, src_vocab, tgt_vocab,
        total_samples=samples_per_epoch,
        is_train=True,
        jitter_prob=chat_jitter_prob
    )
    val_dataset = PanIndicBalancedDataset(
        items_by_lang, src_vocab, tgt_vocab,
        total_samples=50000,
        is_train=False,
        jitter_prob=0.0
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    # 3. Instantiate PulliProV2Transformer (8 Layers, d_model=256)
    model = PulliProV2Transformer(
        src_vocab_size=len(src_vocab.t2i),
        tgt_vocab_size=len(tgt_vocab.t2i),
        d_model=256,
        nhead=4,
        num_layers=8,
        dim_feedforward=1024,
        num_phono_classes=NUM_PHONO_CLASSES
    ).to(DEVICE)

    # 4. Warm-start layers 0-5 from A3
    warm_start_from_a3(model, a3_checkpoint, DEVICE)

    # 5. Optimiser, Scheduler & Losses
    optimizer = optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4)
    total_training_steps = num_epochs * len(train_loader)
    scheduler = get_cosine_warmup_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_training_steps)

    criterion_trans = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.08)
    criterion_phono = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_loss = float('inf')
    global_step = 0

    # 6. Training Loop
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss, total_trans, total_phono = 0.0, 0.0, 0.0
        start_time = time.time()
        num_batches = len(train_loader)

        print(f"\n--- Epoch {epoch}/{num_epochs} [Pulli-Pro-v2] ---")

        for b_idx, (src, tgt, phono_labels) in enumerate(train_loader, 1):
            global_step += 1
            src, tgt, phono_labels = src.to(DEVICE), tgt.to(DEVICE), phono_labels.to(DEVICE)

            optimizer.zero_grad()
            logits, phono_logits = model(src, tgt[:, :-1])

            loss_t = criterion_trans(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss_p = criterion_phono(phono_logits, phono_labels)
            loss = loss_t + 0.15 * loss_p

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_trans += loss_t.item()
            total_phono += loss_p.item()

            if b_idx % 500 == 0 or b_idx == num_batches:
                elapsed = time.time() - start_time
                avg_l = total_loss / b_idx
                current_lr = scheduler.get_last_lr()[0]
                status_line = (
                    f"  [Epoch {epoch}/{num_epochs}] Batch [{b_idx:>5d}/{num_batches}] "
                    f"({b_idx/num_batches*100:>5.1f}%) | Loss: {avg_l:.4f} (Trans: {total_trans/b_idx:.4f}, "
                    f"Phono: {total_phono/b_idx:.4f}) | LR: {current_lr:.6f} | {elapsed:.0f}s"
                )
                print(status_line, flush=True)

                if log_file:
                    with open(log_file, "a", encoding="utf-8") as lf:
                        lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {status_line}\n")

            if b_idx % 1500 == 0:
                torch.save({
                    "model_name": "Pulli-Pro-v2-Intermediate",
                    "epoch": epoch,
                    "batch": b_idx,
                    "d_model": 256,
                    "nhead": 4,
                    "num_layers": 8,
                    "dim_feedforward": 1024,
                    "model_state_dict": model.state_dict(),
                    "src_vocab": src_vocab,
                    "tgt_vocab": tgt_vocab,
                    "global_step": global_step
                }, intermediate_checkpoint)

        # Validation Step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for src, tgt, phono_labels in val_loader:
                src, tgt, phono_labels = src.to(DEVICE), tgt.to(DEVICE), phono_labels.to(DEVICE)
                logits, phono_logits = model(src, tgt[:, :-1])
                l_t = criterion_trans(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                l_p = criterion_phono(phono_logits, phono_labels)
                val_loss += (l_t + 0.15 * l_p).item()

        avg_val_loss = val_loss / len(val_loader)
        epoch_summary = f"=== EPOCH {epoch}/{num_epochs} SUMMARY | Train Loss: {total_loss/num_batches:.4f} | Val Loss: {avg_val_loss:.4f} ==="
        print(f"\n{epoch_summary}", flush=True)

        if log_file:
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {epoch_summary}\n")

        # Save Best Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "model_name": "Pulli-Pro-v2-Flagship",
                "epoch": epoch,
                "d_model": 256,
                "nhead": 4,
                "num_layers": 8,
                "dim_feedforward": 1024,
                "model_state_dict": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "val_loss": best_val_loss
            }, output_checkpoint)
            print(f"  💾 Saved New Best Flagship Model to {output_checkpoint} (Val Loss: {best_val_loss:.4f})", flush=True)

    print(f"\n🎉 Pulli-Pro-v2 Retraining Successfully Completed! Best Model: {output_checkpoint}", flush=True)

# =====================================================================
# 9. CLI ENTRYPOINT
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Pulli-Pro-v2 Flagship Model")
    parser.add_argument("--dataset", type=str, default=PAN_INDIC_DATASET_FILE, help="Path to training jsonl.gz")
    parser.add_argument("--a3-ckpt", type=str, default=A3_CHECKPOINT_PATH, help="Path to A3 checkpoint for warm-start")
    parser.add_argument("--output-ckpt", type=str, default=PRO_V2_CHECKPOINT_PATH, help="Path to save best checkpoint")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--samples-per-epoch", type=int, default=1000000, help="Balanced samples per epoch")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=2500, help="Warmup batches")
    parser.add_argument("--jitter-prob", type=float, default=0.20, help="Chat jitter augmentation probability")
    parser.add_argument("--log-file", type=str, default=os.path.join(RUNS_DIR, "pulli_pro_v2_training.log"), help="Training log path")

    args = parser.parse_args()

    train_pulli_pro_v2(
        dataset_path=args.dataset,
        a3_checkpoint=args.a3_ckpt,
        output_checkpoint=args.output_ckpt,
        intermediate_checkpoint=INTERMEDIATE_CHECKPOINT_PATH,
        num_epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        batch_size=args.batch_size,
        peak_lr=args.lr,
        warmup_steps=args.warmup_steps,
        chat_jitter_prob=args.jitter_prob,
        log_file=args.log_file
    )

if __name__ == "__main__":
    main()
