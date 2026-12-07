"""
Project Pulli (புள்ளி) — Phonetic Lattice & Allophony Engine
Generates phonotactic variants for South Asian Stop Allophony (ValiMeli rules)
and colloquial Romanization mappings (Manipuri, Telugu, Tamil, Malayalam, Hindi).

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import re
from typing import List, Set

class IndicPhonetics:
    """
    Phonetic transformations for cross-script Indian language search.
    Handles non-deterministic Romanisation (e.g. 'thambi', 'thamby', 'tamby').
    """
    
    # Stop voicing equivalences (Voiceless <-> Voiced <-> Aspirated)
    STOP_FAMILIES = [
        {'k', 'g', 'kh', 'gh', 'c', 'q'},
        {'s', 'ch', 'sh', 'zh', 'j'},
        {'t', 'd', 'th', 'dh'},
        {'p', 'b', 'ph', 'bh', 'f', 'v', 'w'},
        {'r', 'l', 'zh', 'll', 'rr'}
    ]
    
    DIGRAPHS = [
        ('sh', '$'),
        ('ch', 'C'),
        ('th', 'T'),
        ('dh', 'D'),
        ('zh', 'Z'),
        ('kh', 'K'),
        ('gh', 'G'),
        ('ph', 'F'),
        ('bh', 'B'),
        ('aa', 'A'),
        ('ee', 'I'),
        ('oo', 'U'),
        ('ai', 'E'),
        ('au', 'O'),
        ('ou', 'O'),
    ]

    @classmethod
    def normalize_vowels(cls, text: str) -> str:
        """Collapses long/short vowel ambiguities (e.g. 'paadam' -> 'padam', 'kaadhal' -> 'kadhal')."""
        text = text.lower().strip()
        text = re.sub(r'ee+', 'i', text)
        text = re.sub(r'oo+', 'u', text)
        text = re.sub(r'aa+', 'a', text)
        text = re.sub(r'ii+', 'i', text)
        text = re.sub(r'uu+', 'u', text)
        text = re.sub(r'y$', 'i', text)  # e.g., 'thamby' -> 'thambi'
        return text

    @classmethod
    def get_phonetic_fingerprint(cls, text: str) -> str:
        """
        Produces a canonical phonetic hash for ultra-fast candidate indexing.
        Invariance across fortis/lenis stop alternations and double consonants.
        """
        text = cls.normalize_vowels(text)
        text = re.sub(r'([b-df-hj-np-tv-z])\1+', r'\1', text)
        
        for dg, rep in cls.DIGRAPHS:
            text = text.replace(dg, rep)
            
        replacements = {
            'g': 'k', 'K': 'k', 'G': 'k', 'q': 'k',
            'd': 't', 'D': 't', 'T': 't',
            'b': 'p', 'B': 'p', 'v': 'p', 'w': 'p', 'f': 'p', 'F': 'p',
            'j': 's', 'C': 's', '$': 's', 'Z': 'l',
            'I': 'i', 'U': 'u', 'A': 'a', 'E': 'e', 'O': 'o'
        }
        
        fingerprint = "".join(replacements.get(c, c) for c in text)
        return fingerprint

    @classmethod
    def indic_soundex(cls, text: str) -> str:
        """
        Indic Soundex Algorithm — 20-Group Phonetic Equivalence Encoder
        Based on the phonetic grouping algorithm by Santhosh Thottingal & LibIndic / SMC.
        Reference: https://github.com/libindic/soundex (LGPL / MIT License)
        Credit: Santhosh Thottingal (Swathanthra Malayalam Computing / LibIndic).

        Phonetic Rules:
          1. Ignore halants/viramas so half-consonants match full consonants.
          2. Short and long vowels & matras map to a single group (e and ee are equal).
          3. Consonant families (vargas: ka, cha, ta, tha, pa) form unified groups.
          4. Group ra & Ra (ர, ற / ര, റ / र, ऱ).
          5. Group la, La & zha (ல, ள, ழ / ല, ള, ഴ / ल, ळ, ऴ).
          6. Group sa, Sa & sha (ஶ, ஷ, ஸ / ശ, ഷ, സ / श, ष, स).
          7. Total of 20 distinct phonetic equivalence classes.
        """
        if not text:
            return ""

        digits = []
        for ch in text:
            code = ord(ch)

            # Check Indic Unicode blocks (Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam)
            is_indic = False
            for block_start in (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00):
                if block_start <= code <= block_start + 0x7F:
                    is_indic = True
                    offset = code - block_start

                    # Rule 1: Ignore Halants / Viramas (e.g. 0x4D in all Indic blocks)
                    if offset == 0x4D:
                        break

                    # Rule 2: Vowels & Matras (Group 0)
                    if 0x04 <= offset <= 0x14 or 0x3E <= offset <= 0x4C:
                        digits.append('0')
                    # Rule 3: Velar / Ka-vargam: ka, kha, ga, gha, nga (Group 1)
                    elif 0x15 <= offset <= 0x19:
                        digits.append('1')
                    # Rule 3: Palatal / Cha-vargam: cha, chha, ja, jha, nya (Group 2)
                    elif 0x1A <= offset <= 0x1E:
                        digits.append('2')
                    # Rule 3: Retroflex / Ta-vargam: Ta, Tha, Da, Dha, Na (Group 3)
                    elif 0x1F <= offset <= 0x23:
                        digits.append('3')
                    # Rule 3: Dental / Tha-vargam: ta, tha, da, dha, na (Group 4)
                    elif 0x24 <= offset <= 0x28 or offset == 0x29:
                        digits.append('4')
                    # Rule 3: Labial / Pa-vargam: pa, pha, ba, bha, ma (Group 5)
                    elif 0x2A <= offset <= 0x2E:
                        digits.append('5')
                    # Ya (Group 6)
                    elif offset == 0x2F:
                        digits.append('6')
                    # Rule 4: Group ra & Ra (Group 7)
                    elif offset in {0x30, 0x31, 0x71}:
                        digits.append('7')
                    # Rule 5: Group la, La & zha (Group 8)
                    elif offset in {0x32, 0x33, 0x34, 0x72, 0x73, 0x74, 0x75, 0x76}:
                        digits.append('8')
                    # Va (Group 9)
                    elif offset == 0x35:
                        digits.append('9')
                    # Rule 6: Group sa, Sa, sha (Group 10 -> 'A')
                    elif offset in {0x36, 0x37, 0x38}:
                        digits.append('A')
                    # Ha (Group 11 -> 'B')
                    elif offset == 0x39:
                        digits.append('B')
                    # Anusvara / Candrabindu (Group 12 -> 'C')
                    elif offset in {0x01, 0x02}:
                        digits.append('C')
                    # Visarga / Aytham ஃ (Group 13 -> 'D')
                    elif offset == 0x03:
                        digits.append('D')
                    # Chillu / Additional forms (Group 14 -> 'E')
                    elif 0x7A <= offset <= 0x7F:
                        digits.append('E')
                    break

            if not is_indic:
                # Romanised / Tanglish phoneme mapping following Santhosh's 20-group logic
                c = ch.lower()
                if c in 'aeiou':
                    digits.append('0')
                elif c in 'kgq':
                    digits.append('1')
                elif c in 'cj':
                    digits.append('2')
                elif c in 'td':
                    digits.append('4')
                elif c in 'pb':
                    digits.append('5')
                elif c == 'y':
                    digits.append('6')
                elif c == 'r':
                    digits.append('7')  # ra, Ra
                elif c in 'lz':
                    digits.append('8')  # la, La, zha
                elif c in 'vwf':
                    digits.append('9')  # va
                elif c in 'sh':
                    digits.append('A')  # sa, Sa, sha
                elif c == 'h':
                    digits.append('B')  # ha
                elif c in 'nm':
                    digits.append('C')  # nasals / anusvara

        # Collapse consecutive identical codes (Soundex standard deduplication)
        collapsed = []
        for d in digits:
            if not collapsed or collapsed[-1] != d:
                collapsed.append(d)

        return "".join(collapsed)

class PhoneticLatticeGenerator:
    """
    Generates a search lattice of plausible phonetic spelling hypotheses
    from a noisy search query.
    """
    @classmethod
    def generate_allophonic_variants(cls, query: str) -> Set[str]:
        clean = query.lower().strip()
        candidates = {clean, IndicPhonetics.normalize_vowels(clean)}
        
        # Intervocalic and post-nasal stop alternations
        if 'd' in clean:
            candidates.add(clean.replace('d', 't'))
            candidates.add(clean.replace('d', 'dh'))
            candidates.add(clean.replace('d', 'th'))
        if 't' in clean:
            candidates.add(clean.replace('t', 'd'))
            candidates.add(clean.replace('t', 'th'))
        if 'k' in clean:
            candidates.add(clean.replace('k', 'g'))
        if 'g' in clean:
            candidates.add(clean.replace('g', 'k'))
        if 'p' in clean:
            candidates.add(clean.replace('p', 'b'))
            candidates.add(clean.replace('p', 'v'))
        if 'b' in clean:
            candidates.add(clean.replace('b', 'p'))
        if 'v' in clean:
            candidates.add(clean.replace('v', 'w'))
            candidates.add(clean.replace('v', 'b'))
        if 'w' in clean:
            candidates.add(clean.replace('w', 'v'))
        if 'zh' in clean:
            candidates.add(clean.replace('zh', 'l'))
            candidates.add(clean.replace('zh', 'z'))
            
        return candidates

    expand_query = generate_allophonic_variants

PhoneticLattice = PhoneticLatticeGenerator
