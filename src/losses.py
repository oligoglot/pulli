"""
Phonetic Invariance Loss for Pulli Latin Encoder
Location: pulli/src/losses.py

Applies supervised InfoNCE contrastive loss over projected encoder pooled embeddings
so that all Roman spelling permutations of the same Indic lemma collapse into an
identical invariant representation in latent space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PulliPhoneticContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_proj: torch.Tensor, word_type_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_proj: [Batch_Size, Dim] (Projected encoder pooled representations)
            word_type_ids: [Batch_Size] (Integer ID indicating unique Indic lemma)
        Returns:
            loss: Scalar InfoNCE loss
        """
        z_norm = F.normalize(z_proj, dim=-1)
        sim_matrix = torch.matmul(z_norm, z_norm.T) / self.temperature
        
        # Binary mask for positive pairs sharing the exact same lemma ID
        labels_eq = torch.eq(word_type_ids.unsqueeze(1), word_type_ids.unsqueeze(0)).float()
        diag_mask = torch.eye(labels_eq.shape[0], device=labels_eq.device)
        positive_mask = labels_eq - diag_mask
        
        # If no positive pairs exist in the batch, return 0 loss with grad
        if positive_mask.sum() == 0:
            return torch.tensor(0.0, device=z_proj.device, requires_grad=True)
            
        exp_sim = torch.exp(sim_matrix) * (1.0 - diag_mask)
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (positive_mask.sum(dim=1) + 1e-8)
        loss = -mean_log_prob_pos.mean()
        return loss
