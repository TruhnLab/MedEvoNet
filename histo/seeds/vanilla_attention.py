#!/usr/bin/env python3
"""
Initial program for WSI classification using vanilla self-attention MIL.

This model uses standard multi-head self-attention (O(N^2) complexity) between
patches before pooling, allowing patches to exchange information. This is in
contrast to ABMIL which computes attention weights independently per patch (O(N)).

Input: [batch_size, num_patches, 1024] - UNI patch embeddings
Output: [batch_size, 2] - class logits for binary classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VanillaAttentionMIL(nn.Module):
    """
    Vanilla self-attention MIL classifier.

    Architecture:
    1. Linear projection from UNI embedding space to hidden dim
    2. Multi-head self-attention between all patches (O(N^2))
    3. Attention-weighted pooling to aggregate into slide representation
    4. Classification head

    The N^2 self-attention allows patches to contextualize each other,
    capturing inter-patch relationships that ABMIL misses.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Project from UNI embedding space to working dimension
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Self-attention: each patch attends to all other patches (N^2)
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Feedforward after self-attention
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Attention pooling: learn which patches matter for classification
        self.pool_attn = nn.Linear(hidden_dim, 1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, num_patches, 1024] - patch embeddings
            mask: [batch_size, num_patches] - True for valid patches

        Returns:
            logits: [batch_size, 2]
        """
        B, N, _ = x.shape

        if mask is None:
            mask = torch.ones(B, N, dtype=torch.bool, device=x.device)

        # Project to hidden dimension
        h = self.proj(x)  # [B, N, hidden_dim]

        # Self-attention between all patches (O(N^2))
        # key_padding_mask: True means IGNORE this position
        h_attn, _ = self.self_attn(h, h, h, key_padding_mask=~mask)
        h = self.norm1(h + h_attn)

        # Feedforward
        h = self.norm2(h + self.ff(h))

        # Attention-weighted pooling
        attn_scores = self.pool_attn(h)  # [B, N, 1]
        attn_scores = attn_scores.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)  # [B, N, 1]

        pooled = (attn_weights * h).sum(dim=1)  # [B, hidden_dim]

        # Classify
        logits = self.classifier(pooled)  # [B, 2]
        return logits


def create_model():
    """
    Factory function to create the vanilla attention MIL classifier.

    This function is called by OpenEvolve to instantiate the model.
    The LLM can modify this architecture to improve performance.

    Returns:
        nn.Module: The MIL classifier model
    """
    return VanillaAttentionMIL(
        input_dim=1024,     # UNI embedding dimension (fixed)
        hidden_dim=256,     # Hidden dimension
        num_heads=4,        # Number of attention heads
        num_classes=2,      # Binary classification (fixed)
        dropout=0.2,
    )


if __name__ == "__main__":
    # Test the model
    print("Testing Vanilla Self-Attention MIL Classifier (O(N^2))...")

    model = create_model()
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")

    # Test with moderate bag size (N^2 memory scales quadratically)
    batch_size = 2
    num_patches = 5000
    x = torch.randn(batch_size, num_patches, 1024)
    mask = torch.ones(batch_size, num_patches, dtype=torch.bool)
    mask[0, 4000:] = False  # Simulate variable length

    with torch.no_grad():
        logits = model(x, mask)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Output: {logits}")
    print("\nModel architecture:")
    print(model)
