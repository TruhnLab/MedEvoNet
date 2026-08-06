"""autoresearch candidate architecture — MedMNIST.

This is the ONLY file the search edits. The greedy driver
(``run_autoresearch.sh``) asks the LLM to modify ``create_model()`` below,
strictly between the two EVOLVE-BLOCK markers; ``prepare.py`` then trains and
scores the result with the repository's frozen MedMNIST trainer, so every
candidate is evaluated identically to the evolutionary track.

Contract: keep a module-level ``create_model()`` that returns an ``nn.Module``
ending in an ``nn.Linear`` (its output dimension is adapted per dataset). Use
only torch / torchvision; add no new dependencies.
"""

import torch.nn as nn


# === EVOLVE-BLOCK START ===
def create_model():
    """Seed: a simple 3-layer CNN for 224x224 RGB MedMNIST images."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),   # -> 112x112x32

        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),   # -> 56x56x64

        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),   # -> 28x28x128

        nn.AdaptiveAvgPool2d((7, 7)),
        nn.Flatten(),
        nn.Linear(128 * 7 * 7, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 7),   # output dim adapted per dataset
    )
# === EVOLVE-BLOCK END ===
