#!/usr/bin/env python3
"""
Project Pulli — Sussman-Yip Neuro-Symbolic Phonotactic Filter & Acceptor
Provides feature-geometric autosegmental constraints and stratified phonotactic
validation based on Tolkāppiyan and Pāṇinian structural invariants.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import re
import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional, Tuple, Set

logger = logging.getLogger("pulli.phonotactics")


class PhonologicalStratum(Enum):
    """Core-periphery lexical strata (Itô & Mester, 1995; Tolkāppiyam)."""
    STRATUM_0_NATIVE = 0     # Core native vocabulary (Strict Tolkāppiyam / Dravidian)
    STRATUM_1_TATSAMA = 1    # Classical borrowings (Indo-Aryan, Sanskrit, Prakrit)
    STRATUM_2_FOREIGN = 2    # Modern loanwords, Tanglish/Hinglish slang, global borrowings


@dataclass
class ArticulatoryFeatureBundle:
    """Distinctive feature bundle for autosegmental tier representation."""
    char: str
    is_consonant: bool
    is_vowel: bool
    is_pulli: bool
    manner: str       # 'stop', 'nasal', 'liquid', 'approximant', 'fricative', 'vowel'
    place: str        # 'labial', 'dental', 'alveolar', 'retroflex', 'palatal', 'velar', 'glottal'
    voicing: str      # 'unvoiced', 'voiced', 'neutral'
    stratum: PhonologicalStratum


class SussmanYipPhonotacticEngine:
    """
    Sub-millisecond Neuro-Symbolic Phonotactic Machine.
    Evaluates proposed Indic surface strings against formal feature-geometric
    combinatorial tiers, enforcing structural invariants and repairing unprincipled
    neural hallucinations.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._init_tamil_geometry()

    def _init_tamil_geometry(self):
        """Initialises Tolkāppiyan articulatory feature tiers for Tamil."""
        # Vallinam (Hard Stops)
        self.vallinam = {'க', 'ச', 'ட', 'த', 'ப', 'ற'}
        # Mellinam (Soft Nasals)
        self.mellinam = {'ங', 'ஞ', 'ண', 'ந', 'ம', 'ன'}
        # Idayinam (Medials / Approximants / Liquids)
        self.idayinam = {'ய', 'ர', 'ல', 'வ', 'ழ', 'ள'}
        # Grantha Obstruents (Stratum 1 & 2)
        self.grantha = {'ஜ', 'ஷ', 'ஸ', 'ஹ', 'க்ஷ', 'ஶ'}
        # Pure Virama (Pulli)
        self.virama = '்'
        # Independent Vowels
        self.vowels = {'அ', 'ஆ', 'இ', 'ஈ', 'உ', 'ஊ', 'எ', 'ஏ', 'ஐ', 'ஒ', 'ஓ', 'ஔ'}
        # Dependent Vowel Signs
        self.vowel_signs = {'ா', 'ி', 'ீ', 'ு', 'ூ', 'ெ', 'ே', 'ை', 'ொ', 'ோ', 'ௌ'}

        # Homorganic Place Harmony (Mellinam -> Vallinam)
        self.homorganic_nasal_stop_map = {
            'ங': 'க',  # Velar:   ங் + க
            'ஞ': 'ச',  # Palatal: ஞ் + ச
            'ண': 'ட',  # Retroflex: ண் + ட
            'ந': 'த',  # Dental:  ந் + த
            'ம': 'ப',  # Labial:  ம் + ப
            'ன': 'ற',  # Alveolar: ன் + ற
        }

        # Prohibited Word-Initial Consonants in Core Dravidian (Tolkāppiyam Mutaleluttu)
        self.prohibited_initial_native = {'ட', 'ண', 'ர', 'ல', 'ழ', 'ள', 'ற', 'ன'}

        # Legal Geminate Stops (Uṭanilai Mayakkam)
        self.legal_geminate_stops = {'க்க', 'ச்ச', 'ட்ட', 'த்த', 'ப்ப', 'ற்ற'}

    def decompose_aksharas(self, text: str) -> List[str]:
        """Decomposes an Indic string into phonetic akshara grapheme clusters."""
        clusters = []
        curr = ""
        for ch in text:
            if ch in self.vowel_signs or ch == self.virama:
                curr += ch
            else:
                if curr:
                    clusters.append(curr)
                curr = ch
        if curr:
            clusters.append(curr)
        return clusters

    def detect_autoregressive_loop(self, text: str) -> Tuple[bool, str]:
        """
        Detects and collapses pathological autoregressive token loops.
        Example: 'பிபி' -> 'ப' / 'பி', 'டிடிடி' -> 'டி'
        """
        aksharas = self.decompose_aksharas(text)
        if len(aksharas) >= 2:
            # Check for identical adjacent aksharas repeating without morphological justification
            if all(a == aksharas[0] for a in aksharas) and len(aksharas[0]) <= 2:
                base_c = aksharas[0][0]
                collapsed = base_c
                if self.verbose:
                    logger.debug(f"[Pulli::Phonotactics] Collapsed autoregressive loop '{text}' -> '{collapsed}'")
                return True, collapsed

        # Regex check for repeating Latin/Indic character runs
        loop_pattern = re.compile(r"(.+?)\1{2,}")
        match = loop_pattern.fullmatch(text)
        if match:
            collapsed = match.group(1)
            return True, collapsed

        return False, text

    def audit_phonotactics(self, indic_text: str, lang_code: str = "ta-IN") -> Dict[str, any]:
        """
        Audits a surface string against formal phonotactic invariants.
        Returns compliance metrics, violated constraints (if any), and stratum classification.
        """
        if not indic_text or lang_code != "ta-IN":
            return {"is_valid": True, "stratum": PhonologicalStratum.STRATUM_0_NATIVE, "violations": []}

        violations = []
        stratum = PhonologicalStratum.STRATUM_0_NATIVE
        aksharas = self.decompose_aksharas(indic_text)

        # Check 1: Grantha letters trigger Stratum 1 or 2
        if any(any(g in a for g in self.grantha) for a in aksharas):
            stratum = PhonologicalStratum.STRATUM_1_TATSAMA

        # Check 2: Word-initial consonant constraint (Tolkāppiyam Mutaleluttu)
        if aksharas:
            first_base = aksharas[0][0]
            if first_base in self.prohibited_initial_native:
                # In native stratum, words cannot start with retroflexes or liquids
                if stratum == PhonologicalStratum.STRATUM_0_NATIVE:
                    violations.append(f"ILLEGAL_INITIAL_CONSONANT: *#{first_base}")
                    stratum = PhonologicalStratum.STRATUM_2_FOREIGN

        # Check 3: Cluster Mayakkam Harmony across adjacent aksharas
        for i in range(len(aksharas) - 1):
            a1, a2 = aksharas[i], aksharas[i + 1]
            if self.virama in a1:
                c1 = a1[0]
                c2 = a2[0]

                # Stop + Stop cluster: Must be an identical geminate in native stratum
                if c1 in self.vallinam and c2 in self.vallinam:
                    if c1 != c2:
                        violations.append(f"ILLEGAL_HETEROGENEOUS_STOP_CLUSTER: *{c1}்{c2}")
                        stratum = PhonologicalStratum.STRATUM_2_FOREIGN

                # Nasal + Stop cluster: Must obey homorganic place harmony
                if c1 in self.mellinam and c2 in self.vallinam:
                    expected_stop = self.homorganic_nasal_stop_map.get(c1)
                    if expected_stop != c2:
                        violations.append(f"NASAL_STOP_HARMONY_VIOLATION: *{c1}்{c2} (expected {c1}்{expected_stop})")

        is_valid = (len(violations) == 0)
        audit_res = {
            "is_valid": is_valid,
            "stratum": stratum,
            "violations": violations,
            "akshara_count": len(aksharas),
        }
        if self.verbose and violations:
            logger.info(f"[Sussman-Yip::Phonotactics] Audit '{indic_text}' [{lang_code}]: Stratum {stratum.name}, Violations: {violations}")
        return audit_res

    def repair_and_filter(self, roman_input: str, proposed_indic: str, lang_code: str = "ta-IN") -> Tuple[str, Dict[str, any]]:
        """
        Sussman-Yip Filter: Invariant-preserving repair and certification of proposed output.
        """
        if not proposed_indic:
            return proposed_indic, {"repaired": False, "violations": []}

        t_clean = proposed_indic.strip()

        # Step 1: Detect and collapse autoregressive loops (e.g. 'P' -> 'பிபி' -> 'ப')
        is_loop, collapsed = self.detect_autoregressive_loop(t_clean)
        if is_loop:
            audit = self.audit_phonotactics(collapsed, lang_code)
            if self.verbose:
                logger.info(f"[Sussman-Yip::LoopCollapse] Input: '{roman_input}' | Collapsed stutter loop '{t_clean}' -> '{collapsed}'")
            return collapsed, {"repaired": True, "reason": "LOOP_COLLAPSE", "audit": audit}

        # Step 2: Audit phonotactics
        audit = self.audit_phonotactics(t_clean, lang_code)

        # Step 3: Prothetic repair for initial liquids if requested in native context
        # (e.g., '#rtam' -> 'இர்தம்' / 'இரத்தம்' according to Tolkāppiyan vaṭacol rules)
        # Note: Do not prepend prothetic vowel if the Roman input has a standard CV onset (e.g. 'romba' -> 'ரொம்ப')
        if "ILLEGAL_INITIAL_CONSONANT" in str(audit["violations"]):
            first_c = t_clean[0]
            r_low = roman_input.lower().strip()
            is_modern_cv = (r_low.startswith(('r', 'l')) and len(r_low) > 1 and r_low[1] in {'a', 'e', 'i', 'o', 'u'}) or r_low == "romba"
            if first_c in {'ர', 'ல', 'ழ', 'ள'} and not is_modern_cv:
                # Apply Tolkāppiyan prothetic vowel rule: prepend 'இ'
                repaired = "இ" + t_clean
                new_audit = self.audit_phonotactics(repaired, lang_code)
                if self.verbose:
                    logger.info(f"[Sussman-Yip::ProtheticRepair] Input: '{roman_input}' | Repaired illegal onset *#{first_c} -> '{repaired}'")
                return repaired, {"repaired": True, "reason": "PROTHETIC_REPAIR", "audit": new_audit}

        return t_clean, {"repaired": False, "audit": audit}
