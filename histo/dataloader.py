#!/usr/bin/env python3
"""
Dataloader for histopathology datasets with pre-extracted UNI features.

Supports multiple datasets:
- TCGA-BRCA: Breast cancer subtyping (IDC vs ILC)
- TCGA-NSCLC: Lung cancer subtyping (LUAD vs LUSC)
- CPTAC-NSCLC: Lung cancer subtyping (LUAD vs LUSC) - external validation

Features: 1024-dimensional embeddings from UNI model for each patch
"""

import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class DatasetConfig:
    """Configuration for a histopathology dataset."""
    name: str
    data_dir: str
    label_csv: str
    label_map: Dict[str, int]
    class_names: Tuple[str, str]


# --- Data locations (see DATA.md) --------------------------------------------
# Pre-extracted UNI features live under one subdirectory per cohort, each
# holding one `<slide>.pt` tensor of shape [num_patches, 1024]:
#     $MEDEVONET_HISTO_FEATURES/{brca,nsclc,cptac}/<slide>.pt
# Override the root with the MEDEVONET_HISTO_FEATURES environment variable;
# it defaults to ./features next to this file.
_HERE = os.path.dirname(os.path.abspath(__file__))
_FEATURES_ROOT = os.environ.get('MEDEVONET_HISTO_FEATURES', os.path.join(_HERE, 'features'))
# The cohort split CSVs (columns: case, slide, label, fold) are bundled in the
# repository, so the train/validation/test folds are reproducible out of the box.
_LABELS_DIR = os.path.join(_HERE, 'labels')

DATASET_CONFIGS = {
    'brca': DatasetConfig(
        name='TCGA-BRCA',
        data_dir=os.path.join(_FEATURES_ROOT, 'brca'),
        label_csv=os.path.join(_LABELS_DIR, 'tcga_brca_labels.csv'),
        label_map={'IDC': 0, 'ILC': 1},
        class_names=('IDC', 'ILC')
    ),
    'nsclc': DatasetConfig(
        name='TCGA-NSCLC',
        data_dir=os.path.join(_FEATURES_ROOT, 'nsclc'),
        label_csv=os.path.join(_LABELS_DIR, 'tcga_nsclc_labels.csv'),
        label_map={'LUAD': 0, 'LUSC': 1},
        class_names=('LUAD', 'LUSC')
    ),
    'cptac': DatasetConfig(
        name='CPTAC-NSCLC',
        data_dir=os.path.join(_FEATURES_ROOT, 'cptac'),
        label_csv=os.path.join(_LABELS_DIR, 'cptac_nsclc_labels.csv'),
        label_map={'LUAD': 0, 'LUSC': 1},
        class_names=('LUAD', 'LUSC')
    ),
}

# Default dataset (for backwards compatibility)
DEFAULT_DATASET = 'brca'
DEFAULT_DATA_DIR = DATASET_CONFIGS['brca'].data_dir
DEFAULT_LABEL_CSV = DATASET_CONFIGS['brca'].label_csv


class HistoDataset(Dataset):
    """
    Generic dataset for WSI classification using pre-extracted UNI features.

    Each sample is a bag of patch embeddings from a single WSI.
    The model must aggregate these embeddings to produce a slide-level prediction.

    Args:
        data_dir: Path to the directory containing .pt feature files
        label_csv: Path to CSV file with columns: case, slide, label, fold
        split: One of 'train', 'val', or 'test'
        label_map: Dictionary mapping label strings to integers
        dataset_name: Name of the dataset (for logging)
        verbose: Whether to print loading info
    """

    FEATURE_DIM = 1024  # UNI embedding dimension

    def __init__(
        self,
        data_dir: str,
        label_csv: str,
        split: str = 'train',
        label_map: Optional[Dict[str, int]] = None,
        dataset_name: str = 'Unknown',
        verbose: bool = True
    ):
        self.data_dir = data_dir
        self.split = split
        self.label_map = label_map or {'class0': 0, 'class1': 1}
        self.dataset_name = dataset_name

        # Load labels
        df = pd.read_csv(label_csv)
        df = df[df['fold'] == split].reset_index(drop=True)

        # Verify files exist and build sample list
        self.samples = []
        for _, row in df.iterrows():
            pt_file = os.path.join(data_dir, f"{row['slide']}.pt")
            if os.path.exists(pt_file):
                self.samples.append({
                    'case_id': row['case'],
                    'slide_id': row['slide'],
                    'label': self.label_map[row['label']],
                    'pt_file': pt_file
                })

        if verbose:
            class0_count = sum(1 for s in self.samples if s['label'] == 0)
            class1_count = sum(1 for s in self.samples if s['label'] == 1)
            class_names = list(self.label_map.keys())
            print(f"[{dataset_name}/{split}] Loaded {len(self.samples)} slides "
                  f"({class_names[0]}: {class0_count}, {class_names[1]}: {class1_count})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Returns:
            features: Tensor of shape [num_patches, 1024]
            label: Integer label (0 or 1)
            slide_id: String identifier for the slide
        """
        sample = self.samples[idx]
        features = torch.load(sample['pt_file'], weights_only=True)
        return features, sample['label'], sample['slide_id']


# Backwards compatibility alias
BRCADataset = HistoDataset


def collate_fn(batch: List[Tuple[torch.Tensor, int, str]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Custom collate function to handle variable-length bags.

    Pads all bags to the maximum length in the batch.

    Returns:
        features: Tensor of shape [batch_size, max_len, 1024]
        labels: Tensor of shape [batch_size]
        mask: Boolean tensor of shape [batch_size, max_len] (True = valid patch)
        slide_ids: List of slide identifiers
    """
    features_list, labels, slide_ids = zip(*batch)

    # Find max length in this batch
    max_len = max(f.shape[0] for f in features_list)
    batch_size = len(features_list)
    feature_dim = features_list[0].shape[1]

    # Pad features and create mask
    padded_features = torch.zeros(batch_size, max_len, feature_dim)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, features in enumerate(features_list):
        length = features.shape[0]
        padded_features[i, :length] = features
        mask[i, :length] = True

    labels = torch.tensor(labels, dtype=torch.long)

    return padded_features, labels, mask, list(slide_ids)


def get_dataset(
    dataset_key: str,
    split: str = 'train',
    verbose: bool = True
) -> HistoDataset:
    """
    Get a dataset by key.

    Args:
        dataset_key: One of 'brca', 'nsclc', 'cptac'
        split: One of 'train', 'val', 'test'
        verbose: Whether to print loading info

    Returns:
        HistoDataset instance
    """
    if dataset_key not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_key}. Available: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[dataset_key]
    return HistoDataset(
        data_dir=config.data_dir,
        label_csv=config.label_csv,
        split=split,
        label_map=config.label_map,
        dataset_name=config.name,
        verbose=verbose
    )


def get_dataloaders(
    data_dir: str,
    label_csv: str,
    batch_size: int = 1,
    num_workers: int = 4,
    label_map: Optional[Dict[str, int]] = None,
    dataset_name: str = 'Unknown'
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for train, val, and test splits.

    Args:
        data_dir: Path to the directory containing .pt feature files
        label_csv: Path to CSV file with labels
        batch_size: Batch size (default 1 due to variable bag sizes)
        num_workers: Number of data loading workers
        label_map: Dictionary mapping label strings to integers
        dataset_name: Name of the dataset (for logging)

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    dataloaders = {}

    for split in ['train', 'val', 'test']:
        dataset = HistoDataset(
            data_dir=data_dir,
            label_csv=label_csv,
            split=split,
            label_map=label_map,
            dataset_name=dataset_name
        )

        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )

    return dataloaders


def get_dataloaders_by_key(
    dataset_key: str,
    batch_size: int = 1,
    num_workers: int = 4
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for a dataset by key.

    Args:
        dataset_key: One of 'brca', 'nsclc', 'cptac'
        batch_size: Batch size
        num_workers: Number of data loading workers

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    if dataset_key not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_key}. Available: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[dataset_key]
    return get_dataloaders(
        data_dir=config.data_dir,
        label_csv=config.label_csv,
        batch_size=batch_size,
        num_workers=num_workers,
        label_map=config.label_map,
        dataset_name=config.name
    )


def get_all_datasets() -> List[str]:
    """Return list of all available dataset keys."""
    return list(DATASET_CONFIGS.keys())


if __name__ == "__main__":
    # Test all datasets
    print("Testing Histopathology Dataloaders...")
    print("=" * 60)

    for dataset_key in DATASET_CONFIGS:
        config = DATASET_CONFIGS[dataset_key]
        print(f"\n{config.name}")
        print(f"  Data dir: {config.data_dir}")
        print(f"  Labels: {config.label_csv}")
        print(f"  Classes: {config.class_names}")
        print()

        try:
            dataloaders = get_dataloaders_by_key(
                dataset_key=dataset_key,
                batch_size=2,
                num_workers=0  # For testing
            )

            # Test train split
            train_loader = dataloaders['train']
            features, labels, mask, slide_ids = next(iter(train_loader))
            print(f"  Train batch - Features: {features.shape}, Labels: {labels.tolist()}")
            print(f"  Valid patches: {mask.sum(dim=1).tolist()}")

        except Exception as e:
            print(f"  Error: {e}")

        print("-" * 60)
