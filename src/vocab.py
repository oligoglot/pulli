"""
Vocabulary Management & Language Steering Tokens for Project Pulli
Location: pulli/src/vocab.py

Handles tokenization and language steering prefix codes across all 8 Indic languages:
  - __ta__ : Tamil
  - __ml__ : Malayalam
  - __te__ : Telugu
  - __kn__ : Kannada
  - __hi__ : Hindi
  - __bn__ : Bengali
  - __gu__ : Gujarati
  - __mr__ : Marathi
"""

from typing import List, Dict, Optional

# Language steering tags for multilingual Indic processing
LANG_TAGS = [
    "__ta__", "__ml__", "__te__", "__kn__",
    "__hi__", "__bn__", "__gu__", "__mr__"
]

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"] + LANG_TAGS

class PulliVocab:
    def __init__(self, special_tokens: Optional[List[str]] = None):
        self.itos = list(special_tokens or SPECIAL_TOKENS)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def add_token(self, tok: str):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, tokens: List[str], add_sos: bool = True, add_eos: bool = True) -> List[int]:
        ids = []
        if add_sos:
            ids.append(self.stoi["<sos>"])
        for t in tokens:
            ids.append(self.stoi.get(t, self.stoi["<unk>"]))
        if add_eos:
            ids.append(self.stoi["<eos>"])
        return ids

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for i in ids:
            if i == self.stoi["<eos>"]:
                break
            if i not in (self.stoi["<pad>"], self.stoi["<sos>"]):
                tok_str = self.itos[i]
                if not (tok_str.startswith("__") and tok_str.endswith("__")):
                    tokens.append(tok_str)
        return "".join(tokens)

    def __len__(self):
        return len(self.itos)
