"""
Project Pulli (புள்ளி) — Production Multi-Tier Transliteration Pipeline
========================================================================
Combines:
  Tier 1: Sub-microsecond Prefix Trie (172k verified anchors)
  Tier 1.5: Morphological Stem-and-Clitic Transducer (CDIAL & DEDR Etyma)
  Tier 1.8: Contextual Bigram Minimal-Pair Disambiguator (Sub-microsecond)
  Tier 2: Neural Character Transformer Fallback (A3 Dravidian & A2/A5 Indo-Aryan)

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import sys
import math
import time
import re
import gzip
import pickle
import json
import logging
from typing import List, Tuple, Dict, Any, Optional

logger = logging.getLogger("pulli.pipeline")

# Pulli modules
from pulli.trie import SubMillisecondPrefixTrie, TrieNode
from pulli.disambiguation import ContextualBigramDisambiguator
from pulli.morphology import MorphologicalTransducer
from pulli.phonotactics import SussmanYipPhonotacticEngine, PhonologicalStratum

# Optional PyTorch for Tier-2 Neural Fallback
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

# =====================================================================
# 1. VOCABULARY COMPATIBILITY (Required for Checkpoint Unpickling)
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
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]):
                tokens.append(self.itos[i])
        return "".join(tokens)

    @property
    def n(self):
        return len(self.itos)

    def __len__(self):
        return len(self.itos)

class AtomicVocab:
    def __init__(self, special_tokens=("<pad>", "<sos>", "<eos>", "<unk>"), lang_tags=("__ta__", "__ml__", "__te__", "__kn__", "__hi__", "__bn__", "__gu__", "__mr__")):
        self.itos = list(special_tokens) + list(lang_tags)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def add_token(self, tok: str):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, lang_tag: str, text: str, add_sos=False, add_eos=True) -> List[int]:
        ids = []
        if add_sos:
            ids.append(self.stoi["<sos>"])
        if lang_tag in self.stoi:
            ids.append(self.stoi[lang_tag])
        else:
            ids.append(self.stoi["<unk>"])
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
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]) and not (i < len(self.itos) and self.itos[i].startswith("__")):
                tokens.append(self.itos[i])
        return "".join(tokens)

    @property
    def n(self):
        return len(self.itos)

    def __len__(self):
        return len(self.itos)

# Expose to main module for pickle loading
import __main__
__main__.MultilingualVocab = MultilingualVocab
__main__.Vocab = Vocab
__main__.AtomicVocab = AtomicVocab


# =====================================================================
# 2. NEURAL TRANSFORMER ARCHITECTURE (Optional Tier 2)
# =====================================================================

if TORCH_AVAILABLE:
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
            self.pos_encoder = PositionalEncoding(d_model, max_len=256)
            
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
            dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
            enc_norm = nn.LayerNorm(d_model) if has_norm else None
            dec_norm = nn.LayerNorm(d_model) if has_norm else None
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, norm=enc_norm, enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers, norm=dec_norm)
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
else:
    InferenceTransformer = None


# =====================================================================
# 3. PRAGMATIC CONVERSATIONAL OVERLAYS
# =====================================================================

DEFAULT_PRAGMATIC_OVERLAY = {
    "hi-IN": {
        "tum": "तुम", "tu": "तू", "tera": "तेरा", "tere": "तेरे", "teri": "तेरी",
        "tumhe": "तुम्हें", "tumhein": "तुम्हें", "tumhara": "तुम्हारा", "tumhare": "तुम्हारे", "tumhari": "तुम्हारी",
        "tumko": "तुमको", "tujhe": "तुझे", "tujhko": "तुझको",
        "aap": "आप", "ap": "आप", "aapka": "आपका", "aapke": "आपके", "aapki": "आपकी", "aapko": "आपको", "aapne": "आपने",
        "mai": "मैं", "main": "मैं", "hum": "हम", "ham": "हम", "humko": "हमको",
        "mera": "मेरा", "mere": "मेरे", "meri": "मेरी", "hamara": "हमारा", "hamare": "हमारे", "hamari": "हमारी",
        "mujhe": "मुझे", "mujhko": "मुझको", "apna": "अपना", "apne": "अपने", "apni": "अपनी",
        "ye": "ये", "yeh": "यह", "wo": "वो", "woh": "वह", "voh": "वह",
        "iska": "इसका", "iske": "इसके", "iski": "इसकी", "uska": "उसका", "uske": "उसके", "uski": "उसकी",
        "isse": "इससे", "usse": "उससे", "isko": "इसको", "usko": "उसको",
        "ache": "अच्छे", "acche": "अच्छे", "achhe": "अच्छे", "acha": "अच्छा", "accha": "अच्छा", "achha": "अच्छा",
        "achi": "अच्छी", "acchi": "अच्छी", "achhi": "अच्छी",
        "saccha": "सच्चा", "sacha": "सच्चा", "sacchi": "सच्ची", "sachi": "सच्ची",
        "baccha": "बच्चा", "bacha": "बच्चा", "bacche": "बच्चे", "bache": "बच्चे",
        "nai": "नहीं", "nahi": "नहीं", "nahin": "नहीं", "mat": "मत", "na": "ना",
        "kahan": "कहाँ", "kaha": "कहाँ", "yahan": "यहाँ", "yaha": "यहाँ", "wahan": "वहाँ", "vahan": "वहाँ",
        "jahan": "जहाँ", "yahin": "यहीं", "wahin": "वहीं",
        "kya": "क्या", "kyun": "क्यों", "kyu": "क्यों", "kyon": "क्यों",
        "kab": "कब", "jab": "जब", "tab": "तब",
        "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी",
        "kitna": "कितना", "kitne": "कितने", "kitni": "कितनी",
        "bahut": "बहुत", "bohot": "बहुत", "bhot": "बहुत",
        "thoda": "थोड़ा", "thode": "थोड़े", "thodi": "थोड़ी", "zyada": "ज़्यादा", "jyada": "ज़्यादा",
        "pata": "पता", "theek": "ठीक", "thik": "ठीक", "haan": "हाँ", "ha": "हाँ",
        "bhi": "भी", "toh": "तो", "to": "तो", "hi": "ही",
        "hai": "है", "hain": "हैं", "ho": "हो", "hoon": "हूँ", "hun": "हूँ",
        "tha": "था", "the": "थे", "thi": "थी",
        "raha": "रहा", "rahe": "रहे", "rahi": "रही",
        "gaya": "गया", "gaye": "गए", "gayi": "गई",
        "aaya": "आया", "aaye": "आए", "aayi": "आई",
        "kar": "कर", "karo": "करो", "karein": "करें", "karen": "करें", "kare": "करे",
        "karta": "करता", "karte": "करते", "karti": "करती", "kiya": "किया", "kiye": "किए", "ki": "की",
        "bol": "बोल", "bolo": "बोलो", "bole": "बोले", "bolna": "बोलना", "bola": "बोला",
        "de": "दे", "do": "दो", "dein": "दें", "dena": "देना", "diya": "दिया",
        "le": "ले", "lo": "लो", "lein": "लें", "lena": "लेना", "liya": "लिया",
        "ja": "जा", "jao": "जाओ", "jaao": "जाओ", "jaana": "जाना", "jayenge": "जाएंगे", "jaenge": "जाएंगे",
        "chal": "चल", "chalo": "चलो", "chalenge": "चलेंगे", "chala": "चला", "chale": "चले", "chali": "चली",
        "aao": "आओ", "aajao": "आजाओ", "aa": "आ",
        "kal": "कल", "aaj": "आज", "parson": "परसों", "parso": "परसों",
        "dil": "दिल", "deal": "डील",
        "ladki": "लड़की", "ladka": "लड़का", "ladke": "लड़के", "ladkiyan": "लड़कियां",
        "dekhu": "देखूं", "dekhun": "देखूं", "ole": "ओले", "deewana": "दीवाना",
        "safar": "सफ़र", "thanks": "थैंक्स", "thank": "थैंक",
        "yaar": "यार", "bhai": "भाई", "dost": "दोस्त", "arey": "अरे", "arrey": "अरे", "arre": "अरे", "oye": "ओए",
        "abe": "अबे", "abey": "अबे", "bey": "बे",
        "naudi": "नॉटी", "nauti": "नॉटी", "naughty": "नॉटी",
        "haule": "हौले", "hole": "होले",
        "pagla": "पगला", "pagli": "पगली", "pagal": "पागल",
        "zindagi": "ज़िंदगी", "zarurat": "ज़रूरत", "zaroorat": "ज़रूरत", "zaroor": "ज़रूर",
        "shukriya": "शुक्रिया", "dhanyawad": "धन्यवाद", "namaste": "नमस्ते", "namaskar": "नमस्कार"

    },
    "mr-IN": {
        "tumhi": "तुम्ही", "tu": "तू", "tula": "तुला",
        "kasa": "कसा", "kase": "कसे", "kashi": "कशी",
        "aahes": "आहेस", "aahat": "आहात", "ahe": "आहे",
        "chhan": "छान", "khup": "खूप", "kay": "काय", "kothe": "कुठे",
        "mangalwar": "मंगळवार", "shukrawar": "शुक्रवार", "namaskar": "नमस्कार"
    },
    "ta-IN": {
        "tamil": "தமிழ்", "thamizh": "தமிழ்", "tamizh": "தமிழ்", "thamil": "தமிழ்",
        "dhamizh": "தமிழ்", "damizh": "தமிழ்",
        "sanga": "சங்க", "sangam": "சங்கம்", "sankam": "சங்கம்", "sanka": "சங்க",
        "ilakkanam": "இலக்கணம்", "illakanam": "இலக்கணம்", "ilakanam": "இலக்கணம்",
        "ilakkana": "இலக்கண", "illakana": "இலக்கண", "ilakana": "இலக்கண",
        "solladeergal": "சொல்லாதீர்கள்", "solladheergal": "சொல்லாதீர்கள்", "solladhirgal": "சொல்லாதீர்கள்",
        "sollatheergal": "சொல்லாதீர்கள்", "solladeerga": "சொல்லாதீர்கள்",
        "solladheenga": "சொல்லாதீங்க", "solladeenga": "சொல்லாதீங்க",
        "solladhe": "சொல்லாதே", "solladha": "சொல்லாத", "sollatha": "சொல்லாத", "solladhey": "சொல்லாதே",
        "solladeer": "சொல்லாதீர்", "solladhir": "சொல்லாதீர்",
        "poi": "போய்", "solla": "சொல்ல", "polama": "போலாமா", "polam": "போலாம்",
        "po": "போ", "vaa": "வா", "va": "வா", "aama": "ஆமா", "aam": "ஆம்", "illa": "இல்ல", "illai": "இல்லை",
        "mokka": "மொக்க", "podadha": "போடாத", "poodadha": "போடாத",
        "appadi": "அப்படி", "podu": "போடு",
        "vilayadadha": "விளையாடாத", "vilayada": "விளையாட",
        "veetuku": "வீட்டுக்கு", "veettukku": "வீட்டுக்கு",
        "theedhum": "தீதும்", "nandrum": "நன்றும்",
        "verithanamana": "வெறித்தனமான", "aatam": "ஆட்டம்"
    },

    "te-IN": {
        "raavali": "రావాలి", "baahubali": "బాహుబలి", "cinema": "సినిమా",
        "meeru": "మీరు", "ela": "ఎలా", "unnaru": "ఉన్నారు",
        "namaskaram": "నమస్కారం", "dhanyavaadalu": "ధన్యవాదాలు"
    },
    "kn-IN": {
        "neevu": "ನೀವು", "hegiddeera": "ಹೇಗಿದ್ದೀರ", "hegiddira": "ಹೇಗಿದ್ದೀರ",
        "namaskara": "ನಮಸ್ಕಾರ", "kantara": "ಕಾಂತಾರ"
    },
    "ml-IN": {
        "kambani": "കമ്പനി", "aano": "ആണോ", "ithu": "ഇതു",
        "manichitrathazhu": "മണിച്ചിത്രത്താഴ്"
    },
    "bn-IN": {
        "nomoshkar": "নমস্কার", "apni": "আপনি", "kemon": "কেমন", "achhen": "আছেন",
        "shonar": "সোনার", "bangla": "বাংলা"
    },
    "gu-IN": {
        "kemcho": "કેમ છો", "majama": "મજામાં", "amdavad": "અમદાવાદ"
    }
}

SINGLE_CHAR_FALLBACK: Dict[str, Dict[str, str]] = {
    "ta-IN": {
        "a": "அ", "b": "ப", "c": "ச", "d": "த", "e": "எ", "f": "ப",
        "g": "க", "h": "ஹ", "i": "இ", "j": "ஜ", "k": "க", "l": "ல",
        "m": "ம", "n": "ந", "o": "ஒ", "p": "ப", "q": "க", "r": "ர",
        "s": "ச", "t": "த", "u": "உ", "v": "வ", "w": "வ", "x": "க்ஸ்",
        "y": "ய", "z": "ச"
    },
    "hi-IN": {
        "a": "अ", "b": "ब", "c": "च", "d": "द", "e": "ए", "f": "फ़",
        "g": "ग", "h": "ह", "i": "इ", "j": "ज", "k": "क", "l": "ल",
        "m": "म", "n": "न", "o": "ओ", "p": "प", "q": "क", "r": "र",
        "s": "स", "t": "त", "u": "उ", "v": "व", "w": "व", "x": "क्स",
        "y": "य", "z": "ज़"
    },
    "ml-IN": {
        "a": "അ", "b": "ബ", "c": "ച", "d": "ദ", "e": "എ", "f": "ഫ",
        "g": "ഗ", "h": "ഹ", "i": "ഇ", "j": "ജ", "k": "ക", "l": "ല",
        "m": "മ", "n": "ന", "o": "ഒ", "p": "പ", "q": "ക", "r": "ര",
        "s": "സ", "t": "ത", "u": "ഉ", "v": "വ", "w": "വ", "x": "ക്സ്",
        "y": "യ", "z": "സ"
    },
    "te-IN": {
        "a": "అ", "b": "బ", "c": "చ", "d": "ద", "e": "ఎ", "f": "ఫ",
        "g": "గ", "h": "హ", "i": "ఇ", "j": "జ", "k": "క", "l": "ల",
        "m": "మ", "n": "న", "o": "ఒ", "p": "ప", "q": "క", "r": "ర",
        "s": "స", "t": "త", "u": "ఉ", "v": "వ", "w": "వ", "x": "క్స్",
        "y": "య", "z": "స"
    },
    "kn-IN": {
        "a": "ಅ", "b": "ಬ", "c": "ಚ", "d": "ದ", "e": "ಎ", "f": "ಫ",
        "g": "ಗ", "h": "ಹ", "i": "ಇ", "j": "ಜ", "k": "ಕ", "l": "ಲ",
        "m": "ಮ", "n": "ನ", "o": "ಒ", "p": "ಪ", "q": "ಕ", "r": "ರ",
        "s": "ಸ", "t": "ತ", "u": "ಉ", "v": "ವ", "w": "ವ", "x": "ಕ್ಸ್",
        "y": "ಯ", "z": "ಸ"
    },
    "bn-IN": {
        "a": "অ", "b": "ব", "c": "চ", "d": "দ", "e": "এ", "f": "ফ",
        "g": "গ", "h": "হ", "i": "ই", "j": "জ", "k": "ক", "l": "ল",
        "m": "ম", "n": "ন", "o": "ও", "p": "প", "q": "ক", "r": "র",
        "s": "স", "t": "ত", "u": "উ", "v": "ভ", "w": "ও", "x": "ক্স",
        "y": "য", "z": "য"
    },
    "gu-IN": {
        "a": "અ", "b": "બ", "c": "ચ", "d": "દ", "e": "એ", "f": "ફ",
        "g": "ગ", "h": "હ", "i": "ઇ", "j": "જ", "k": "ક", "l": "લ",
        "m": "મ", "n": "ન", "o": "ઓ", "p": "પ", "q": "ક", "r": "ર",
        "s": "સ", "t": "ત", "u": "ઉ", "v": "વ", "w": "વ", "x": "ક્સ",
        "y": "ય", "z": "ઝ"
    },
    "mr-IN": {
        "a": "अ", "b": "ब", "c": "च", "d": "द", "e": "ए", "f": "फ",
        "g": "ग", "h": "ह", "i": "इ", "j": "ज", "k": "क", "l": "ल",
        "m": "म", "n": "न", "o": "ओ", "p": "प", "q": "क", "r": "र",
    }
}


# =====================================================================
# 3.5 CURATED MINIMAL PAIRS & PRAGMATIC INTENT GLOSSES
# =====================================================================

COMMON_MINIMAL_PAIRS = {
    "ta-IN": {
        "poi": ["பொய்", "போய்", "பாய்"],
        "kal": ["கல்", "கால்"],
        "padam": ["படம்", "பாடம்"],
        "kodu": ["கொடு", "கோடு"],
        "puli": ["புலி", "புளி"],
        "thee": ["தீ", "தே"],
        "valai": ["வலை", "வாழை", "வளை"],
        "kooda": ["கூட", "கோட"],
        "kan": ["கண்", "கான்"],
    },
    "hi-IN": {
        "kal": ["कल", "काल"],
        "dil": ["दिल", "डील"],
        "din": ["दिन", "दीन"],
        "kahan": ["कहाँ", "कहा"],
        "pata": ["पता", "पत्ता"],
        "mai": ["मैं", "मई"],
        "mangalwar": ["मंगलवार", "मङ्गलवार"],
    },
    "mr-IN": {
        "mangalwar": ["मंगळवार", "मंगलवार", "मङ्गलवार"],
        "kal": ["काल", "कल"],
        "pani": ["पाणी", "पानी"],
        "aani": ["आणि", "आनी"],
        "ghara": ["घरा", "घर"],
    },
    "ml-IN": {
        "kooda": ["കൂടെ", "കൂട"],
        "puli": ["പുലി", "പുളി"],
        "kodu": ["കൊടു", "കോട്"],
    },
    "te-IN": {
        "kal": ["కల్", "కాల్"],
        "padam": ["పదం", "పాదం"],
    },
    "kn-IN": {
        "kal": ["ಕಲ್", "ಕಾಲ್"],
        "kodu": ["ಕೊಡು", "ಕೋಡು"],
    }
}

MINIMAL_PAIR_GLOSSES = {
    "poi": {"பொய்": "lie / untrue", "போய்": "having gone / departed", "பாய்": "mat / leap"},
    "kal": {"கல்": "stone", "கால்": "leg / quarter", "कल": "yesterday / tomorrow", "काल": "time / epoch"},
    "dil": {"दिल": "heart / feeling", "डील": "business deal"},
    "padam": {"படம்": "picture / movie", "பாடம்": "lesson / study", "పదం": "word / verse", "పాదం": "foot / step"},
    "puli": {"புலி": "tiger", "புளி": "tamarind / sour", "പുലി": "tiger", "പുളി": "tamarind / sour"},
    "din": {"दिन": "day", "दीन": "humble / impoverished"},
    "mangalwar": {
        "मंगळवार": "Tuesday (Marathi ळ)",
        "मंगलवार": "Tuesday (Tatsama ल)",
        "मङ्गलवार": "Tuesday (Classical ङ्)"
    },
    "pani": {"पाणी": "water (Marathi णी)", "पानी": "water (Hindi/common)"},
    "aani": {"आणि": "and (Marathi णि)", "आनी": "and (colloquial)"},
}


# =====================================================================
# 4. PULLI HYBRID PRODUCTION ENGINE
# =====================================================================

class PulliProductionEngine:
    """
    Sub-millisecond Multi-Tier Pan-Indic Transliteration Pipeline.
    Evaluates:
      1. Pragmatic Conversational Overlays (< 0.001 ms)
      2. Tier-1 Prefix Trie (172,000 verified anchors, < 0.001 ms)
      3. Morphological Stem-and-Clitic Transducer (CDIAL & DEDR etyma, < 0.01 ms)
      4. Contextual Bigram Minimal-Pair Disambiguator (< 0.005 ms)
      5. Optional Tier-2 Transformer Fallback (< 10.0 ms)
    """
    def __init__(self, models_dir: Optional[str] = None, data_dir: Optional[str] = None, enable_neural: bool = True):
        # Resolve paths
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if models_dir is None:
            models_dir = os.path.join(base_dir, "models")
        if data_dir is None:
            data_dir = os.path.join(base_dir, "data")

        self.models_dir = models_dir
        self.data_dir = data_dir
        self.enable_neural = enable_neural and TORCH_AVAILABLE
        self.device = torch.device("cpu") if TORCH_AVAILABLE else None

        # 1. Load Tier-1 Prefix Trie
        self.tier1_tries: Dict[str, SubMillisecondPrefixTrie] = {}
        tier1_bin = os.path.join(models_dir, "tier1_core_trie.bin.gz")
        if os.path.exists(tier1_bin):
            try:
                t0 = time.perf_counter()
                with gzip.open(tier1_bin, "rb") as f:
                    self.tier1_tries = pickle.load(f)
                
                # Ingest Pragmatic Conversational Overlays into Tier-1 Tries
                for l_code, pairs in DEFAULT_PRAGMATIC_OVERLAY.items():
                    if l_code in self.tier1_tries:
                        for k, v in pairs.items():
                            self.tier1_tries[l_code].insert(k, v)
                
                # Ingest external Hinglish pragmatic lexicon if available
                hinglish_json = os.path.join(data_dir, "lexicon", "hinglish_conversational_pragmatic_lexicon.json")
                if os.path.exists(hinglish_json) and "hi-IN" in self.tier1_tries:
                    with open(hinglish_json, "r", encoding="utf-8") as f:
                        h_data = json.load(f)
                        lex = h_data.get("lexicon", {})
                        for cat, cat_items in lex.items():
                            if isinstance(cat_items, dict):
                                for r_key, i_val in cat_items.items():
                                    self.tier1_tries["hi-IN"].insert(r_key.lower(), i_val)
                                    
            except Exception as e:
                print(f"[Pulli] Warning loading Tier-1 Trie: {e}")

        # 2. Contextual Bigram Disambiguator
        self.bigram_disambiguator = None
        bin_path = os.path.join(models_dir, "indic_bigrams_corpus.bin")
        ambig_path = os.path.join(models_dir, "indic_ambiguity_index.json.gz")
        if os.path.exists(bin_path) and os.path.exists(ambig_path):
            try:
                self.bigram_disambiguator = ContextualBigramDisambiguator(
                    binary_path=bin_path,
                    ambiguity_path=ambig_path
                )
            except Exception as e:
                print(f"[Pulli] Warning loading Bigram Disambiguator: {e}")

        # 3. Morphological Stem-and-Clitic Transducer
        try:
            self.morph = MorphologicalTransducer()
        except Exception as e:
            self.morph = None
            print(f"[Pulli] Warning loading Morphological Transducer: {e}")

        # 4. Sussman-Yip Neuro-Symbolic Phonotactic Engine
        self.phonotactics = SussmanYipPhonotacticEngine(verbose=False)

        # 5. Optional Tier-2 Neural Transformers
        self.a3 = None
        self.a2 = None
        if self.enable_neural and TORCH_AVAILABLE:
            try:
                a3_path = os.path.join(models_dir, "multilingual_multitask_a3_best.pt")
                if os.path.exists(a3_path):
                    ckpt_a3 = torch.load(a3_path, map_location=self.device, weights_only=False)
                    src_v_a3 = ckpt_a3["src_vocab"]
                    tgt_v_a3 = ckpt_a3["tgt_vocab"]
                    m_a3 = InferenceTransformer(src_v_a3.n, tgt_v_a3.n, has_norm=False).to(self.device)
                    filtered_a3 = {k: v for k, v in ckpt_a3["model_state_dict"].items() if not k.startswith(("aux_phono_proj", "phono_head"))}
                    m_a3.load_state_dict(filtered_a3, strict=False)
                    m_a3.eval()
                    self.a3 = (m_a3, src_v_a3, tgt_v_a3)

                a2_path = os.path.join(models_dir, "multilingual_multitask_a2_best.pt")
                if os.path.exists(a2_path):
                    ckpt_a2 = torch.load(a2_path, map_location=self.device, weights_only=False)
                    src_v_a2 = ckpt_a2["src_vocab"]
                    tgt_v_a2 = ckpt_a2["tgt_vocab"]
                    m_a2 = InferenceTransformer(src_v_a2.n, tgt_v_a2.n).to(self.device)
                    filtered_a2 = {k: v for k, v in ckpt_a2["model_state_dict"].items() if not k.startswith("aux_phono_proj")}
                    m_a2.load_state_dict(filtered_a2, strict=False)
                    m_a2.eval()
                    self.a2 = (m_a2, src_v_a2, tgt_v_a2)
            except Exception as e:
                print(f"[Pulli] Warning loading Tier-2 Transformers: {e}")

    def transliterate(self, text: str, lang_code: str) -> Tuple[str, float]:
        """
        Transliterates a single query string or phrase in sub-millisecond time.
        """
        if not text or not text.strip():
            return "", 0.0

        pfx_map = {
            "bn-IN": "__bn__", "gu-IN": "__gu__", "hi-IN": "__hi__", "kn-IN": "__kn__",
            "ml-IN": "__ml__", "mr-IN": "__mr__", "ta-IN": "__ta__", "te-IN": "__te__"
        }
        prefix = pfx_map.get(lang_code, "__ta__")
        
        # Family-adaptive champion routing
        if lang_code in ("ta-IN", "ml-IN", "te-IN", "kn-IN"):
            neural_pack = self.a3
        else:
            neural_pack = self.a2

        t0 = time.perf_counter()
        tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", text)
        word_indices = [i for i, t in enumerate(tokens) if re.match(r"^[a-zA-Z]+$", t)]

        if not word_indices:
            return text, (time.perf_counter() - t0) * 1000.0

        words = [tokens[i] for i in word_indices]
        decoded_words = []
        lang_trie = self.tier1_tries.get(lang_code)

        # Step 1: Pragmatic Overlay + Single-Char Map + Tier-1 Trie + Morphological Transducer + Neural Fallback
        for w in words:
            w_low = w.lower()
            overlay_match = DEFAULT_PRAGMATIC_OVERLAY.get(lang_code, {}).get(w_low)
            single_char_match = SINGLE_CHAR_FALLBACK.get(lang_code, {}).get(w_low) if len(w_low) == 1 else None
            trie_match = lang_trie.exact_search(w_low) if lang_trie is not None else None
            morph_match = self.morph.transduce_token(w_low, lang_code) if self.morph is not None else None

            if overlay_match:
                decoded_words.append(overlay_match)
            elif single_char_match:
                decoded_words.append(single_char_match)
            elif trie_match:
                decoded_words.append(trie_match)
            elif morph_match:
                decoded_words.append(morph_match)
            elif neural_pack is not None:
                model, src_v, tgt_v = neural_pack
                if hasattr(src_v, "encode") and "lang_tag" in getattr(src_v.encode, "__code__", type("", (), {"co_varnames": ()})).co_varnames:
                    enc = src_v.encode(prefix, w_low[:35], add_sos=False, add_eos=True)
                elif hasattr(src_v, "t2i"):
                    enc = src_v.encode([prefix] + list(w_low[:35]))
                else:
                    enc = src_v.encode(f"{prefix} {w_low[:35]}", add_sos=False, add_eos=True)
                    
                tensor = torch.tensor([enc], dtype=torch.long, device=self.device)
                dec_idx = model.greedy_decode(tensor, max_len=45)
                decoded_words.append(tgt_v.decode(dec_idx[0]))
            else:
                # Direct phonetic fallback when neural models are omitted
                decoded_words.append(w)

        # Step 2: Contextual Bigram Minimal-Pair Disambiguation
        if self.bigram_disambiguator and len(decoded_words) > 1:
            for w_pos, w_raw in enumerate(words):
                w_norm = w_raw.lower()
                prev_w = decoded_words[w_pos - 1] if w_pos > 0 else None
                next_w = decoded_words[w_pos + 1] if w_pos < len(decoded_words) - 1 else None
                decoded_words[w_pos] = self.bigram_disambiguator.disambiguate_token(
                    token=w_norm,
                    lang_code=lang_code,
                    prev_word=prev_w,
                    next_word=next_w,
                    default_word=decoded_words[w_pos]
                )

        # Step 3: Sussman-Yip Neuro-Symbolic Phonotactic Filter & Invariant Repair
        if self.phonotactics:
            for w_pos in range(len(decoded_words)):
                repaired, _ = self.phonotactics.repair_and_filter(
                    roman_input=words[w_pos],
                    proposed_indic=decoded_words[w_pos],
                    lang_code=lang_code
                )
                decoded_words[w_pos] = repaired

        out_tokens = list(tokens)
        for idx, dw in zip(word_indices, decoded_words):
            out_tokens[idx] = dw

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return "".join(out_tokens), latency_ms

    def transliterate_with_candidates(self, text: str, lang_code: str) -> Dict[str, Any]:
        """
        Human-in-the-Loop Predictive IME Transliteration API.
        Emits:
          1. Certified Top-1 surface text (< 0.1 ms)
          2. Interactive Top-K Candidate Strip with hotkeys
          3. Ambiguity Index Flags for minimal pairs (e.g. poi, kal, dil)
          4. Sussman-Yip phonotactic compliance audit
          5. Did-You-Mean intent recommendation
        """
        top_text, lat_ms = self.transliterate(text, lang_code)
        
        tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", text)
        word_tokens = [t for t in tokens if re.match(r"^[a-zA-Z]+$", t)]
        
        candidates_per_word = []
        ambiguity_flags = []
        lang_ambig = self.bigram_disambiguator.ambiguity_index.get(lang_code, {}) if self.bigram_disambiguator else {}

        for w in word_tokens:
            w_low = w.lower()
            word_top, _ = self.transliterate(w, lang_code)
            
            # Combine curated minimal pairs with Ambiguity Index candidates
            curated_cands = list(COMMON_MINIMAL_PAIRS.get(lang_code, {}).get(w_low, []))
            ambig_cands = list(curated_cands)
            for c in lang_ambig.get(w_low, []):
                if c not in ambig_cands:
                    ambig_cands.append(c)

            cands = [word_top]
            for c in ambig_cands:
                if c not in cands and not re.match(r"^[a-zA-Z\s]+$", c):
                    cands.append(c)
            
            is_ambig = len(ambig_cands) > 1
            gloss_map = MINIMAL_PAIR_GLOSSES.get(w_low, {})
            if is_ambig:
                alt_list = [c for c in ambig_cands if c != word_top]
                alt_glosses = [f"{c} ({gloss_map.get(c, 'alt')})" if c in gloss_map else c for c in alt_list]
                chosen_gloss = f"{word_top} ({gloss_map.get(word_top, 'default')})" if word_top in gloss_map else word_top
                ambiguity_flags.append({
                    "token": w,
                    "chosen": word_top,
                    "chosen_gloss": chosen_gloss,
                    "alternatives": alt_list,
                    "alternatives_with_gloss": alt_glosses,
                    "reason": "HIGH_ENTROPY_MINIMAL_PAIR"
                })

            audit = self.phonotactics.audit_phonotactics(word_top, lang_code) if self.phonotactics else {}
            cands_with_labels = []
            for idx, c in enumerate(cands[:4]):
                label = f"{c} ({gloss_map[c]})" if c in gloss_map else c
                cands_with_labels.append({"index": idx + 1, "text": c, "display": label})

            candidates_per_word.append({
                "raw_token": w,
                "top_prediction": word_top,
                "candidates": cands[:4],
                "candidates_annotated": cands_with_labels,
                "is_ambiguous": is_ambig,
                "phonotactic_stratum": audit.get("stratum", "NATIVE").name if hasattr(audit.get("stratum", None), "name") else "NATIVE",
                "is_phonotactically_valid": audit.get("is_valid", True)
            })

        did_you_mean = None
        if ambiguity_flags and len(word_tokens) <= 1:
            flag0 = ambiguity_flags[0]
            alt_sample = flag0["alternatives_with_gloss"][0] if flag0["alternatives_with_gloss"] else flag0["alternatives"][0]
            did_you_mean = f"Did you mean: {alt_sample}? Current default: {flag0['chosen_gloss']}."

        logger.info(f"[Pulli::Candidates] Input: '{text}' -> Top: '{top_text}' ({lat_ms:.2f}ms) | Ambiguous tokens: {len(ambiguity_flags)}")

        return {
            "text": top_text,
            "latency_ms": lat_ms,
            "words": candidates_per_word,
            "ambiguity_flags": ambiguity_flags,
            "has_ambiguity": did_you_mean is not None,
            "did_you_mean": did_you_mean
        }


_DEFAULT_ENGINE: Optional[PulliProductionEngine] = None


def get_engine() -> PulliProductionEngine:
    """Retrieve or initialise the shared singleton PulliProductionEngine."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = PulliProductionEngine()
    return _DEFAULT_ENGINE


def transliterate(text: str, lang_code: str) -> Tuple[str, float]:
    """Module-level convenience transliteration helper."""
    return get_engine().transliterate(text, lang_code)


def transliterate_with_candidates(text: str, lang_code: str) -> Dict[str, Any]:
    """Module-level convenience candidate-aware transliteration helper."""
    return get_engine().transliterate_with_candidates(text, lang_code)

