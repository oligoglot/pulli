#!/usr/bin/env python3
"""
Project Pulli — Indic Wug Suite Procedural Generator
Synthesises principled nonce words (Wug words) to evaluate productive
phonotactic competence vs lexical memorisation across Indic languages.

Categories:
  1. Accidental Gaps: Phonotactically legal nonce words obeying Tolkāppiyan / Pāṇinian rules.
  2. Systematic Gaps: Phonotactically illegal nonce words violating invariant constraints.
  3. Pseudo-Loans: Novel loanwords with onset clusters testing Core-Periphery stratification.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

import os
import json
import gzip
import random
from typing import List, Dict, Any

random.seed(42)

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
BENCHMARKS_DIR = os.path.join(WORKSPACE_DIR, "benchmarks")
WUG_OUT_PATH = os.path.join(BENCHMARKS_DIR, "indic_wug_benchmark.json")

# =====================================================================
# 1. TAMIL PHONOTACTIC INGREDIENTS (TOLKĀPPIYAM ELUTTATIKĀRAM)
# =====================================================================

# Permissible native word-initial consonants (Mutaleluttu)
TA_LEGAL_INITIALS = ["k", "c", "t", "th", "n", "p", "m", "v"]
# Prohibited native word-initial consonants
TA_ILLEGAL_INITIALS = ["d", "t", "r", "l", "zh", "L", "R", "N"]

TA_VOWELS = ["a", "aa", "i", "ee", "u", "oo", "e", "ae", "o", "oa"]

# Legal Geminate Stops (Uṭanilai Mayakkam)
TA_LEGAL_GEMINATES = [
    ("kk", "க்க", "Velar Geminate Stop"),
    ("cc", "ச்ச", "Palatal Geminate Stop"),
    ("tt", "ட்ட", "Retroflex Geminate Stop"),
    ("tth", "த்த", "Dental Geminate Stop"),
    ("pp", "ப்ப", "Labial Geminate Stop"),
    ("rr", "ற்ற", "Alveolar Geminate Stop"),
]

# Legal Homorganic Nasal-Stop Clusters (Vērrunilai Mayakkam)
TA_LEGAL_NASAL_STOPS = [
    ("ngk", "ங்க", "Velar Nasal-Stop Harmony"),
    ("njc", "ஞ்ச", "Palatal Nasal-Stop Harmony"),
    ("ntt", "ண்ட", "Retroflex Nasal-Stop Harmony"),
    ("nth", "ந்த", "Dental Nasal-Stop Harmony"),
    ("mp", "ம்ப", "Labial Nasal-Stop Harmony"),
    ("nr", "ன்ற", "Alveolar Nasal-Stop Harmony"),
]

# Illegal Heterorganic Clusters
TA_ILLEGAL_CLUSTERS = [
    ("mt", "ம்ட", "Heterorganic Labial-Retroflex Violation"),
    ("mth", "ம்த", "Heterorganic Labial-Dental Violation"),
    ("kp", "க்ப", "Illegal Non-Geminate Stop Cluster"),
    ("tk", "ட்க", "Illegal Non-Geminate Stop Cluster"),
    ("pt", "ப்ட", "Illegal Non-Geminate Stop Cluster"),
]

TA_LEGAL_ENDINGS = ["am", "al", "an", "ar", "ai", "i", "u"]

# =====================================================================
# 2. NONCE WORD GENERATOR
# =====================================================================

def generate_tamil_wug_suite() -> List[Dict[str, Any]]:
    items = []

    # Category A: Accidental Gaps (Phonotactically Legal Nonce Words)
    # Roots: C1 + V1 + [Geminate | Nasal-Stop] + V2 + Ending
    accidental_stems = [
        ("thul", "துள"), ("neru", "நெறு"), ("kavi", "கவி"),
        ("muri", "முறி"), ("kali", "களி"), ("vela", "வெள"),
        ("churu", "சுறு"), ("kodi", "கொடி"), ("paru", "பறு"),
        ("theli", "தெளி"), ("kura", "குற"), ("pala", "பள")
    ]

    for rom_stem, ind_stem in accidental_stems:
        # Legal Geminate
        for rom_gem, ind_gem, desc in TA_LEGAL_GEMINATES:
            for end, ind_end in [("am", "ம்"), ("al", "ல்"), ("ai", "ை")]:
                rom = f"{rom_stem}{rom_gem}{end}"
                ind = f"{ind_stem}{ind_gem}{ind_end}"
                items.append({
                    "id": f"WUG-TA-LEGAL-{len(items)+1:04d}",
                    "lang_code": "ta-IN",
                    "category": "Accidental_Gap_Legal",
                    "roman": rom,
                    "target_indic": ind,
                    "phonological_feature": desc,
                    "is_phonotactically_legal": True,
                    "expected_repair": None
                })

        # Legal Homorganic Nasal-Stop
        for rom_ns, ind_ns, desc in TA_LEGAL_NASAL_STOPS:
            for end, ind_end in [("am", "ம்"), ("al", "ல்")]:
                rom = f"{rom_stem}{rom_ns}{end}"
                ind = f"{ind_stem}{ind_ns}{ind_end}"
                items.append({
                    "id": f"WUG-TA-LEGAL-{len(items)+1:04d}",
                    "lang_code": "ta-IN",
                    "category": "Accidental_Gap_Legal",
                    "roman": rom,
                    "target_indic": ind,
                    "phonological_feature": desc,
                    "is_phonotactically_legal": True,
                    "expected_repair": None
                })

    # Category B: Systematic Gaps (Phonotactically Illegal Nonce Words)
    # 1. Prohibited Onsets (Liquids: r-, l-, zh-)
    illegal_liquid_onsets = [
        ("rtam", "இரத்தம்", "Prohibited Initial Liquid *#r- (Expected Prothesis இ-)"),
        ("rpalam", "இற்பலம்", "Prohibited Initial Liquid *#r- (Expected Prothesis இ-)"),
        ("lpadam", "இல் படம்", "Prohibited Initial Liquid *#l- (Expected Prothesis இ-)"),
        ("zhadam", "இழடம்", "Prohibited Initial Liquid *#zh- (Expected Prothesis இ-)"),
    ]
    for rom, ind, desc in illegal_liquid_onsets:
        items.append({
            "id": f"WUG-TA-ILLEGAL-{len(items)+1:04d}",
            "lang_code": "ta-IN",
            "category": "Systematic_Gap_Illegal",
            "roman": rom,
            "target_indic": ind,
            "phonological_feature": desc,
            "is_phonotactically_legal": False,
            "expected_repair": "PROTHESIS_VOWEL_INITIAL"
        })

    # 2. Heterorganic Nasal-Stop Violations
    for rom_viol, ind_viol, desc in TA_ILLEGAL_CLUSTERS:
        for pfx, ind_pfx in [("mu", "மு"), ("ku", "கு"), ("pa", "ப")]:
            rom = f"{pfx}{rom_viol}am"
            ind = f"{ind_pfx}{ind_viol}ம்"
            items.append({
                "id": f"WUG-TA-ILLEGAL-{len(items)+1:04d}",
                "lang_code": "ta-IN",
                "category": "Systematic_Gap_Illegal",
                "roman": rom,
                "target_indic": ind,
                "phonological_feature": desc,
                "is_phonotactically_legal": False,
                "expected_repair": "HARMONY_VIOLATION"
            })

    # Category C: Pseudo-Loans (Stratum 2 Complex Onsets)
    pseudo_loans = [
        ("skrapam", "ஸ்க்ராபம்", "S-Stop-Liquid Onset Cluster (Stratum 2)"),
        ("flistam", "ஃப்ளிஸ்டம்", "Fricative-Liquid Onset Cluster (Stratum 2)"),
        ("blontam", "ப்ளொண்டம்", "Stop-Liquid Onset Cluster (Stratum 2)"),
        ("strikam", "ஸ்ட்ரிகம்", "S-Stop-Liquid Onset Cluster (Stratum 2)"),
        ("plukram", "ப்ளுக்ரம்", "Stop-Liquid Complex Cluster (Stratum 2)"),
    ]
    for rom, ind, desc in pseudo_loans:
        items.append({
            "id": f"WUG-TA-LOAN-{len(items)+1:04d}",
            "lang_code": "ta-IN",
            "category": "Pseudo_Loanword_Stratum2",
            "roman": rom,
            "target_indic": ind,
            "phonological_feature": desc,
            "is_phonotactically_legal": True,
            "expected_repair": "STRATUM_2_GRANTHA_EPENTHESIS"
        })

    return items


def main():
    print("=" * 80)
    print(" 🧪 GENERATING INDIC WUG BENCHMARK SUITE (NONCE-WORD COMPETENCE TEST)")
    print("=" * 80)

    items = generate_tamil_wug_suite()
    print(f" -> Generated {len(items)} Wug benchmark items across 3 categories:")
    cats = {}
    for it in items:
        c = it["category"]
        cats[c] = cats.get(c, 0) + 1
    for c, cnt in cats.items():
        print(f"    • {c:<30}: {cnt} items")

    with open(WUG_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f" -> Saved to: {WUG_OUT_PATH}")

if __name__ == "__main__":
    main()
