"""
Pulli Multi-Tier Evaluation Suite (PulliBench)
Location: pulli/src/evaluate_bench.py

Decouples strict Exact Match (EM %) from allophonic/dialectal equivalence
matching (homophones ன/ந, ள/ல, ற/ர, and lossy vowel lengths).
"""

import torch
from typing import List, Tuple, Dict, Any, Optional

def is_allophonically_equivalent(pred: str, target: str) -> bool:
    """
    Evaluates in-the-wild robustness allowing dialectal homophones (ன/ந, ள/ல, ற/ர)
    and superficial whitespace/vowel length variations.
    """
    if pred.strip() == target.strip():
        return True
        
    def collapse(s: str) -> str:
        s_c = s.strip()
        # Homophonic consonant collapses
        s_c = s_c.replace('ன', 'ந').replace('ள', 'ல').replace('ற', 'ர')
        # Homophonic pulli / anusvara collapses
        s_c = s_c.replace('ங்', 'ம்').replace('ந்', 'ம்')
        # Whitespace collapse
        s_c = s_c.replace(' ', '')
        return s_c
        
    return collapse(pred) == collapse(target)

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

def evaluate_tier(model, dataloader, device: torch.device, task_prefix: str = "__canonical__") -> Dict[str, Any]:
    """
    Runs multi-tier evaluation across a PyTorch dataloader.
    """
    model.eval()
    exact_matches = 0
    allophonic_matches = 0
    total = 0
    total_edit_dist = 0
    total_ref_chars = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:
                src_tensor, _, raw_indic, raw_roman = batch
            elif len(batch) == 3:
                src_tensor, tgt_tensor, _ = batch
                raw_indic = [model.tgt_vocab.decode(t.tolist()) for t in tgt_tensor]
                raw_roman = [model.src_vocab.decode(s.tolist()) for s in src_tensor]
            else:
                continue

            src_tensor = src_tensor.to(device)
            if hasattr(model, "generate"):
                preds = model.generate(src_tensor, prefix=task_prefix)
            elif hasattr(model, "greedy_decode"):
                indices = model.greedy_decode(src_tensor)
                preds = [model.tgt_vocab.decode(idx) for idx in indices]
            else:
                preds = [""] * len(raw_indic)
            
            for p, ref in zip(preds, raw_indic):
                total += 1
                p_c = p.strip()
                ref_c = ref.strip()
                if p_c == ref_c:
                    exact_matches += 1
                if is_allophonically_equivalent(p_c, ref_c):
                    allophonic_matches += 1
                    
                total_edit_dist += levenshtein_distance(p_c, ref_c)
                total_ref_chars += max(len(ref_c), 1)
                    
    return {
        "exact_match_acc": round((exact_matches / max(total, 1)) * 100, 2),
        "allophonic_equiv_acc": round((allophonic_matches / max(total, 1)) * 100, 2),
        "character_error_rate": round((total_edit_dist / max(total_ref_chars, 1)) * 100, 2),
        "total_samples": total
    }
