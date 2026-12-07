"""
PulliAugment: Phonologically Grounded Multi-Spelling Data Augmentor for Tamil & Indic
Location: pulli/src/augment.py

Synthesizes empirical human Latin spelling permutations during training
based on measured disagreement rates (Dakshina + Theedhum Nandrum FIRE 2020).
"""

import random
from typing import List, Set, Dict

class PulliAugment:
    # Grounded on measured empirical disagreement rates
    POST_NASAL_MAP = {
        'ந்த': ['nth', 'ndh', 'nd', 'nt'],
        'ண்ட': ['nd', 'nt', 'ndd', 'tt'],
        'ங்க': ['ng', 'ngg', 'nk', 'nq'],
        'ம்ப': ['mb', 'mp', 'mbh'],
        'ஞ்ச': ['nj', 'nch', 'ny', 'ns'],
        'ன்ற': ['ndr', 'nr', 'ntr', 'ndhr']
    }
    
    INTERVOCALIC_MAP = {
        'த': ['th', 'd', 'dh', 't'],
        'ட': ['d', 't', 'th', 'dd'],
        'க': ['g', 'k', 'gh', 'h'],
        'ப': ['b', 'p', 'v', 'bh'],
        'ச': ['s', 'ch', 'c', 'j', 'z'],
        'ற': ['r', 'rr', 'tr', 'dr']
    }
    
    SPECIAL_MAP = {
        'ழ': ['zh', 'z', 'l', 'r', 'll'],
        'ள': ['l', 'll', 'L'],
        'ண': ['n', 'nn', 'N'],
        'ன': ['n', 'nn'],
        'ஞ': ['gn', 'nj', 'ny', 'n']
    }
    
    GEMINATE_MAP = {
        'க்க': ['kk', 'k', 'ck'],
        'ச்ச': ['cch', 'ch', 'sch'],
        'ட்ட': ['tt', 't'],
        'த்த': ['tth', 'th', 'tt'],
        'ப்ப': ['pp', 'p'],
        'ற்ற': ['ttr', 'tr', 'tt']
    }

    @classmethod
    def generate_variants(cls, base_roman: str, indic_word: str, max_variants: int = 8) -> List[str]:
        """
        Takes a canonical base Roman string and its Indic/Tamil Unicode word,
        returning a list of natural human spelling variations.
        """
        variants = {base_roman.lower().strip()}
        
        # 1. Post-nasal cluster expansions
        for indic_cluster, roman_opts in cls.POST_NASAL_MAP.items():
            if indic_cluster in indic_word:
                new_vars = set()
                for v in variants:
                    for opt_from in roman_opts:
                        if opt_from in v:
                            for opt_to in roman_opts:
                                new_vars.add(v.replace(opt_from, opt_to))
                variants.update(new_vars)
                
        # 2. Special consonant expansions (ழ/ள/ற/ண)
        for indic_char, roman_opts in cls.SPECIAL_MAP.items():
            if indic_char in indic_word:
                new_vars = set()
                for v in variants:
                    for opt_from in roman_opts:
                        if opt_from in v:
                            for opt_to in roman_opts:
                                new_vars.add(v.replace(opt_from, opt_to))
                variants.update(new_vars)
                
        # 3. Intervocalic expansions
        for indic_char, roman_opts in cls.INTERVOCALIC_MAP.items():
            if indic_char in indic_word:
                new_vars = set()
                for v in variants:
                    for opt_from in roman_opts:
                        if opt_from in v:
                            for opt_to in roman_opts:
                                new_vars.add(v.replace(opt_from, opt_to))
                variants.update(new_vars)
                
        # 4. Geminate expansions
        for indic_gem, roman_opts in cls.GEMINATE_MAP.items():
            if indic_gem in indic_word:
                new_vars = set()
                for v in variants:
                    for opt_from in roman_opts:
                        if opt_from in v:
                            for opt_to in roman_opts:
                                new_vars.add(v.replace(opt_from, opt_to))
                variants.update(new_vars)

        result = list(variants)
        random.shuffle(result)
        return result[:max_variants]
