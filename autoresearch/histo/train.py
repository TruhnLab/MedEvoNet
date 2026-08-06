#!/usr/bin/env python3
"""autoresearch candidate architecture - histopathology (MIL on UNI features).

This is the ONLY file the search edits. The greedy driver
(``run_autoresearch.sh``) asks the LLM to modify the model definition below,
strictly between the two EVOLVE-BLOCK markers; ``prepare.py`` then trains and
scores it with the repository's frozen histopathology trainer, so every
candidate is evaluated identically to the evolutionary track.

Seed: a simple but well-established mean-pooling MIL aggregator. Patch
embeddings are projected and aggregated by a mask-aware mean over patches, with
no learned attention (MI-Net style; Wang et al. 2018). This is the shared,
trainable baseline both search methods start from.

Contract: keep a module-level ``create_model()`` returning an ``nn.Module``
whose forward is ``forward(self, x, mask=None) -> [B, 2]``, where ``x`` is
``[B, num_patches, 1024]`` UNI embeddings. Use only torch; add no new
dependencies.
"""

import torch
import torch.nn as nn


# === EVOLVE-BLOCK START ===
class MeanPooling(nn.Module):
    """Mask-aware mean pooling over patches (MI-Net style embedding-level mean).

    No attention: all valid patches are weighted equally (1/N).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.25):
        super().__init__()

        # Feature projection — identical to the ABMIL starter.
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, num_patches, input_dim]
            mask: [batch_size, num_patches] - True for valid patches

        Returns:
            pooled: [batch_size, hidden_dim]
        """
        h = self.feature_proj(x)  # [B, N, hidden_dim]

        if mask is None:
            return h.mean(dim=1)

        # Masked mean: sum over valid patches / number of valid patches.
        m = mask.unsqueeze(-1).to(h.dtype)          # [B, N, 1]
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return pooled  # [B, hidden_dim]


class MILClassifier(nn.Module):
    """Mean-pooling MIL classifier for WSI classification.

    1. Feature projection with ReLU and dropout
    2. Uniform mean pooling over patches (no attention)
    3. Classification head with dropout
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        num_classes: int = 2,
        dropout: float = 0.25
    ):
        super().__init__()

        self.pool = MeanPooling(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # Classification head — identical to the ABMIL starter.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        pooled = self.pool(x, mask)      # [B, hidden_dim]
        return self.classifier(pooled)   # [B, num_classes]


def create_model():
    """Factory called by OpenEvolve / autoresearch to instantiate the model."""
    return MILClassifier(
        input_dim=1024,   # UNI embedding dimension (fixed)
        hidden_dim=512,   # matches the ABMIL starter
        num_classes=2,    # binary classification (fixed)
        dropout=0.25
    )
# === EVOLVE-BLOCK END ===


if __name__ == "__main__":
    print("Testing mean-pooling MIL classifier...")
    model = create_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(2, 10000, 1024)
    mask = torch.ones(2, 10000, dtype=torch.bool)
    mask[0, 8000:] = False

    with torch.no_grad():
        logits = model(x, mask)
    print(f"Input {tuple(x.shape)} -> output {tuple(logits.shape)}")
