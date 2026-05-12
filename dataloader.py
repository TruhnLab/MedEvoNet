"""MedMNIST data loading utilities.

Centralises the five MedMNIST datasets used by MedEvoNet, the transform
pipeline (grayscale → RGB, normalise to [-1, 1]), and an in-memory cache so
repeated evaluations during evolution do not pay disk-load cost.

The `MEDMNIST_ROOT` environment variable can be set to point at a fast
node-local scratch directory; otherwise the medmnist library default
(`~/.medmnist`) is used.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import DermaMNIST, ChestMNIST, OCTMNIST, PneumoniaMNIST, BreastMNIST


class GrayscaleToRGB:
    """Repeat single-channel images across 3 channels so the same model
    architecture can be trained on grayscale and RGB datasets without changes."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) == 1:
            return x.repeat(3, 1, 1)
        return x


# (display name, MedMNIST class, num_classes, task_type) for the five datasets
# used in MedEvoNet's 2D classification track.
DATASETS_CONFIG = [
    ('DermaMNIST', DermaMNIST, 7, 'multi-class'),
    ('ChestMNIST', ChestMNIST, 14, 'multi-label'),
    ('OCTMNIST', OCTMNIST, 4, 'multi-class'),
    ('PneumoniaMNIST', PneumoniaMNIST, 2, 'binary'),
    ('BreastMNIST', BreastMNIST, 2, 'binary'),
]

_MEDMNIST_ROOT = os.environ.get('MEDMNIST_ROOT') or None


def _dataset_kwargs() -> dict:
    kw = {'download': True, 'size': 224}
    if _MEDMNIST_ROOT:
        kw['root'] = _MEDMNIST_ROOT
    return kw


def make_transform() -> transforms.Compose:
    """Standard MedMNIST transform: PIL → tensor → grayscale-promote → mean/std=0.5."""
    return transforms.Compose([
        transforms.ToTensor(),
        GrayscaleToRGB(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


_DATASET_CACHE: Dict[str, dict] = {}


def load_and_cache_datasets(verbose: bool = False, use_cache: bool = True) -> None:
    """Pre-load all five datasets into RAM. Skipped if `use_cache=False` so
    multiprocessing evaluators can avoid the (large) duplicated memory footprint.

    Note: cache lives at module level inside the current process. In a forked
    evaluator pool each worker maintains its own copy.
    """
    if not use_cache:
        return
    if _DATASET_CACHE:
        return

    transform = make_transform()
    try:
        if verbose:
            print("Loading and caching MedMNIST datasets in RAM ...")
        for name, ds_class, num_classes, task_type in DATASETS_CONFIG:
            if verbose:
                print(f"  loading {name} ...")
            kw = _dataset_kwargs()
            _DATASET_CACHE[name] = {
                'train': ds_class(split='train', transform=transform, **kw),
                'val':   ds_class(split='val',   transform=transform, **kw),
                'test':  ds_class(split='test',  transform=transform, **kw),
                'num_classes': num_classes,
                'task_type': task_type,
            }
        if verbose:
            print(f"✓ cached {len(DATASETS_CONFIG)} datasets")
    except Exception as exc:
        if verbose:
            print(f"⚠ caching failed ({exc}); datasets will be loaded per call")
        _DATASET_CACHE.clear()


def get_loaders(
    dataset_name: str,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, int, str]:
    """Return (train_loader, val_loader, test_loader, num_classes, task_type)
    for a single MedMNIST dataset, honouring the module-level cache."""

    if dataset_name in _DATASET_CACHE:
        c = _DATASET_CACHE[dataset_name]
        train_data, val_data, test_data = c['train'], c['val'], c['test']
        num_classes, task_type = c['num_classes'], c['task_type']
    else:
        ds_class = next(dc for dn, dc, _, _ in DATASETS_CONFIG if dn == dataset_name)
        num_classes = next(nc for dn, _, nc, _ in DATASETS_CONFIG if dn == dataset_name)
        task_type   = next(tt for dn, _, _, tt in DATASETS_CONFIG if dn == dataset_name)
        transform = make_transform()
        kw = _dataset_kwargs()
        train_data = ds_class(split='train', transform=transform, **kw)
        val_data   = ds_class(split='val',   transform=transform, **kw)
        test_data  = ds_class(split='test',  transform=transform, **kw)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_data,  batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, num_classes, task_type
