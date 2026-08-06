#!/usr/bin/env python3
"""
Training and evaluation functions for WSI classification using MIL.

Supports multi-GPU training across multiple datasets:
- TCGA-BRCA: Breast cancer subtyping (IDC vs ILC)
- TCGA-NSCLC: Lung cancer subtyping (LUAD vs LUSC)
- CPTAC-NSCLC: Lung cancer subtyping (LUAD vs LUSC)

Training strategy:
  - Trains each dataset sequentially
  - Uses DistributedDataParallel (DDP) for efficient multi-GPU training
  - Each GPU runs in its own process for optimal performance
  - Automatic GPU memory filtering (excludes GPUs with < 75% max memory)
  - 3-5x faster than DataParallel with better GPU utilization
  - Uses validation set only for model selection and fitness (no test set leakage)
  - Test set predictions are captured in the artifact bundle but do not
    inform OpenEvolve's fitness — only val AUC is exposed to selection.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score
import importlib.util
import random
import os
import socket
import time
import json
from pathlib import Path
from typing import Dict, Optional, List
import traceback

from dataloader import (
    HistoDataset, collate_fn, DATASET_CONFIGS, get_all_datasets
)

# Set multiprocessing start method for DDP
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_free_port() -> int:
    """Find a free port for DDP communication."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


def setup_ddp(rank: int, world_size: int, gpu_id: int, port: str = "12355"):
    """Initialize distributed training process group."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port

    # Set environment variables for better NCCL stability
    os.environ['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = '1'

    # Initialize process group with timeout
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank,
        timeout=torch.distributed.timedelta(seconds=1800)  # 30 min timeout
    )

    # Set device for this process using the actual GPU ID
    torch.cuda.set_device(gpu_id)


def cleanup_ddp():
    """Clean up distributed training process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def compute_metrics(model: nn.Module, dataloader: DataLoader, device: str) -> Dict[str, float]:
    """
    Compute evaluation metrics on a dataset.

    Returns:
        Dictionary with AUC, accuracy, and balanced accuracy
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for features, labels, mask, _ in dataloader:
            features = features.to(device)
            mask = mask.to(device)

            outputs = model(features, mask)
            probs = torch.softmax(outputs, dim=1)

            all_probs.append(probs[:, 1].cpu().numpy())
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # Compute metrics
    auc = roc_auc_score(all_labels, all_probs)
    acc = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    return {
        'auc': float(auc),
        'accuracy': float(acc),
        'balanced_accuracy': float(balanced_acc)
    }


def _summarize_train_curve(epoch_history: list) -> tuple:
    """From an epoch_history list (each row has train_auc/val_auc/epoch),
    return (train_auc_at_best_val_epoch, compact_curve_str). The curve is
    subsampled to up to 5 checkpoints across training so the prompt stays
    readable. NEVER includes test_auc — only train and val.
    """
    if not epoch_history:
        return 0.0, ''
    best = max(epoch_history, key=lambda e: e.get('val_auc', 0.0))
    train_at_best = float(best.get('train_auc', 0.0))
    n = len(epoch_history)
    # Up to 5 checkpoints: first, ~1/4, ~1/2, ~3/4, last (deduped, in order)
    idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    parts = []
    for i in idxs:
        e = epoch_history[i]
        parts.append(f"ep{int(e.get('epoch', i + 1)):02d}=tr{float(e.get('train_auc', 0)):.3f}/va{float(e.get('val_auc', 0)):.3f}")
    return train_at_best, ", ".join(parts)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str
) -> float:
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0
    num_batches = 0

    for features, labels, mask, _ in dataloader:
        features = features.to(device)
        labels = labels.to(device)
        mask = mask.to(device)

        optimizer.zero_grad()
        outputs = model(features, mask)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def train_single_dataset_ddp_worker(
    rank: int,
    world_size: int,
    return_dict: dict,
    program_path: str,
    dataset_key: str,
    device_ids: List[int],
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-4,
    seed: int = 42,
    port: str = "12355"
):
    """
    DDP worker process for training on one GPU.

    Args:
        rank: Rank of this process (0 to world_size-1)
        world_size: Total number of processes
        return_dict: Shared dictionary to store results
        device_ids: List of GPU IDs to use (rank indexes into this)
        port: Port for distributed communication
    """
    try:
        # Map rank to actual GPU ID FIRST
        gpu_id = device_ids[rank]
        device = f'cuda:{gpu_id}'

        # Set up distributed training with correct GPU ID
        setup_ddp(rank, world_size, gpu_id, port)

        # Set seed with rank offset for reproducibility
        set_seed(seed + rank)

        # Only rank 0 prints
        verbose = (rank == 0)

        if verbose:
            print(f"[{dataset_key}] Using DDP with {world_size} GPUs: {device_ids}")

        # Load model
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        model = program.create_model().to(device)

        # Wrap in DDP. find_unused_parameters=True guards against LLM-generated
        # models that register layers in __init__ but never call them in forward
        # — without it, DDP hangs/crashes at the second gradient reduction.
        model = DDP(model, device_ids=[gpu_id], output_device=gpu_id,
                    find_unused_parameters=True)

        params = sum(p.numel() for p in model.parameters())

        if verbose:
            print(f"[{dataset_key}] Model loaded, {params:,} params (DDP on {world_size} GPUs)")

        # Synchronize all processes after model loading
        dist.barrier()

        # Get dataset config
        config = DATASET_CONFIGS[dataset_key]

        # Create datasets (test set loaded for metrics logging only)
        train_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'train',
            config.label_map, config.name, verbose=verbose
        )
        val_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'val',
            config.label_map, config.name, verbose=verbose
        )
        test_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'test',
            config.label_map, config.name, verbose=verbose
        )

        # Create distributed sampler for training only
        # Val/test use full dataset (no DistributedSampler) so rank 0
        # evaluates on ALL samples, not just 1/N of them
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )

        # Dynamically adjust batch size based on dataset characteristics
        # BRCA and NSCLC have much larger bags than CPTAC, so reduce batch size
        adjusted_batch_size = batch_size
        if dataset_key == 'brca':
            # BRCA has ~23k patches/bag, reduce batch size by 4x
            adjusted_batch_size = max(1, batch_size // 4)
            if verbose:
                print(f"[{dataset_key}] Adjusted batch size: {batch_size} → {adjusted_batch_size} (large bags)")
        elif dataset_key == 'nsclc':
            # NSCLC has ~40k patches/bag, reduce batch size by 8x
            adjusted_batch_size = max(1, batch_size // 8)
            if verbose:
                print(f"[{dataset_key}] Adjusted batch size: {batch_size} → {adjusted_batch_size} (very large bags)")

        # Create dataloaders
        # Train: uses DistributedSampler so each rank gets a unique partition
        # Val/Test: NO sampler — full dataset on every rank, only rank 0 evaluates
        train_loader = DataLoader(
            train_dataset, batch_size=adjusted_batch_size, sampler=train_sampler,
            num_workers=4, collate_fn=collate_fn, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=adjusted_batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=adjusted_batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn, pin_memory=True
        )

        # Compute class weights
        num_class0 = sum(1 for s in train_dataset.samples if s['label'] == 0)
        num_class1 = sum(1 for s in train_dataset.samples if s['label'] == 1)
        total = num_class0 + num_class1
        class_weights = torch.tensor([num_class1 / total, num_class0 / total]).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        if verbose:
            print(f"[{dataset_key}] Starting training loop for {epochs} epochs")

        # Training loop
        best_val_auc = 0.0
        best_model_state = None
        epoch_history = []

        for epoch in range(epochs):
            # Set epoch for sampler (important for proper shuffling)
            train_sampler.set_epoch(epoch)

            if verbose and epoch == 0:
                print(f"[{dataset_key}] Epoch 1 starting, loading first batch...")

            # Train
            model.train()
            total_loss = 0
            num_batches = 0

            try:
                for batch_idx, (features, labels, mask, _) in enumerate(train_loader):
                    if verbose and epoch == 0 and batch_idx == 0:
                        print(f"[{dataset_key}] First batch loaded successfully, shape: {features.shape}")

                    features = features.to(device)
                    labels = labels.to(device)
                    mask = mask.to(device)

                    optimizer.zero_grad()
                    outputs = model(features, mask)
                    loss = criterion(outputs, labels)
                    loss.backward()

                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                    optimizer.step()

                    total_loss += loss.item()
                    num_batches += 1

            except Exception as batch_error:
                error_msg = f"Batch iteration error at epoch {epoch+1}, batch {num_batches}: {str(batch_error)}"
                if verbose:
                    print(f"[{dataset_key}] {error_msg}")
                    traceback.print_exc()
                raise RuntimeError(error_msg) from batch_error

            train_loss = total_loss / num_batches if num_batches > 0 else 0
            scheduler.step()

            # Evaluate every 2 epochs or last epoch (only rank 0)
            if rank == 0 and ((epoch + 1) % 2 == 0 or (epoch + 1) == epochs):
                val_metrics = compute_metrics(model, val_loader, device)
                test_metrics = compute_metrics(model, test_loader, device)
                train_metrics = compute_metrics(model, train_loader, device)

                if val_metrics['auc'] > best_val_auc:
                    best_val_auc = val_metrics['auc']
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                epoch_history.append({
                    'epoch': epoch + 1,
                    'train_loss': float(train_loss),
                    'train_auc': train_metrics['auc'],
                    'train_accuracy': train_metrics['accuracy'],
                    'train_balanced_accuracy': train_metrics['balanced_accuracy'],
                    'val_auc': val_metrics['auc'],
                    'val_accuracy': val_metrics['accuracy'],
                    'val_balanced_accuracy': val_metrics['balanced_accuracy'],
                    'test_auc': test_metrics['auc'],
                    'test_accuracy': test_metrics['accuracy'],
                    'test_balanced_accuracy': test_metrics['balanced_accuracy'],
                })

                if verbose:
                    print(f"[{dataset_key}] Epoch {epoch+1}/{epochs} | "
                          f"Loss: {train_loss:.4f} | Val AUC: {val_metrics['auc']:.4f}")

        # Only rank 0 evaluates final metrics and collects predictions
        if rank == 0:
            # Load best model
            if best_model_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

            # Return val metrics only to OpenEvolve (test is NOT exposed)
            val_metrics = compute_metrics(model, val_loader, device)

            # Collect predictions at best-val epoch for downstream bootstrap
            def _collect(loader):
                model.eval()
                probs_list, labels_list = [], []
                with torch.no_grad():
                    for features, labels, mask, _ in loader:
                        features = features.to(device); mask = mask.to(device)
                        outputs = model(features, mask)
                        probs = torch.softmax(outputs, dim=1)
                        probs_list.append(probs[:, 1].cpu().numpy())
                        labels_list.append(labels.numpy())
                return np.concatenate(probs_list), np.concatenate(labels_list)

            val_probs, val_labels = _collect(val_loader)
            test_probs, test_labels = _collect(test_loader)

            train_auc_at_best, epoch_curve = _summarize_train_curve(epoch_history)
            result = {
                'dataset': dataset_key,
                'auc': val_metrics['auc'],
                'accuracy': val_metrics['accuracy'],
                'balanced_accuracy': val_metrics['balanced_accuracy'],
                'val_auc': val_metrics['auc'],
                'train_auc': train_auc_at_best,
                'epoch_curve': epoch_curve,
                'params': params,
            }

            return_dict[dataset_key] = result
            return_dict[f'{dataset_key}_history'] = epoch_history
            return_dict[f'{dataset_key}_preds'] = {
                'val_probs': val_probs, 'val_labels': val_labels,
                'test_probs': test_probs, 'test_labels': test_labels,
            }

        # Explicitly delete large objects before cleanup
        del model, optimizer, scheduler, train_loader, val_loader, test_loader
        del train_dataset, val_dataset, test_dataset
        if best_model_state is not None:
            del best_model_state

        # Force GPU memory release
        torch.cuda.empty_cache()

        # Clean up DDP
        cleanup_ddp()

    except Exception as e:
        error_msg = f"[{dataset_key}] DDP Worker {rank} FATAL ERROR: {str(e)}\n{traceback.format_exc()}"
        print(error_msg, flush=True)

        # Write error to stderr as well to ensure it's captured
        import sys
        sys.stderr.write(error_msg + "\n")
        sys.stderr.flush()

        if rank == 0:
            return_dict[dataset_key] = {
                'dataset': dataset_key,
                'auc': 0.0,
                'accuracy': 0.0,
                'balanced_accuracy': 0.0,
                'val_auc': 0.0,
                'train_auc': 0.0,
                'epoch_curve': '',
                'params': 1e9,
                'error': str(e)
            }

        # Clean up GPU memory even on error
        try:
            torch.cuda.empty_cache()
        except:
            pass

        # Ensure DDP cleanup happens
        try:
            cleanup_ddp()
        except:
            pass

        # Exit process cleanly
        sys.exit(1)


def train_single_dataset(
    program_path: str,
    dataset_key: str,
    gpu_id: int,
    epochs: int = 20,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-4,
    seed: int = 42,
    verbose: bool = False,
    use_data_parallel: bool = False,
    device_ids: Optional[List[int]] = None
) -> Dict:
    """
    Train and evaluate on a single dataset using a specific GPU.

    Args:
        program_path: Path to the program file containing create_model()
        dataset_key: Dataset key ('brca', 'nsclc', 'cptac')
        gpu_id: GPU index to use
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
        weight_decay: Weight decay
        seed: Random seed
        verbose: Whether to print progress

    Returns:
        Dictionary with metrics
    """
    try:
        set_seed(seed)
        device = f'cuda:{gpu_id}'

        # Load model
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        model = program.create_model()

        # Use DataParallel if multiple GPUs are specified
        if use_data_parallel and device_ids and len(device_ids) > 1:
            if verbose:
                print(f"[{dataset_key}] Using DataParallel on GPUs: {device_ids}")
            model = nn.DataParallel(model, device_ids=device_ids)
            model = model.to(f'cuda:{device_ids[0]}')
            device = f'cuda:{device_ids[0]}'  # Primary device
        else:
            model = model.to(device)

        params = sum(p.numel() for p in model.parameters())

        if verbose:
            if use_data_parallel and device_ids and len(device_ids) > 1:
                print(f"[{dataset_key}] Model loaded, {params:,} params (DataParallel on {len(device_ids)} GPUs)")
            else:
                print(f"[{dataset_key}/GPU{gpu_id}] Model loaded, {params:,} params")

        # Get dataset config
        config = DATASET_CONFIGS[dataset_key]

        # Create datasets (test set loaded for metrics logging only)
        train_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'train',
            config.label_map, config.name, verbose=verbose
        )
        val_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'val',
            config.label_map, config.name, verbose=verbose
        )
        test_dataset = HistoDataset(
            config.data_dir, config.label_csv, 'test',
            config.label_map, config.name, verbose=verbose
        )

        # Create dataloaders
        # Increase effective batch size when using DataParallel
        effective_batch_size = batch_size * len(device_ids) if use_data_parallel and device_ids else batch_size

        train_loader = DataLoader(
            train_dataset, batch_size=effective_batch_size, shuffle=True,
            num_workers=8, collate_fn=collate_fn, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=effective_batch_size, shuffle=False,
            num_workers=8, collate_fn=collate_fn, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=effective_batch_size, shuffle=False,
            num_workers=8, collate_fn=collate_fn, pin_memory=True
        )

        # Compute class weights
        num_class0 = sum(1 for s in train_dataset.samples if s['label'] == 0)
        num_class1 = sum(1 for s in train_dataset.samples if s['label'] == 1)
        total = num_class0 + num_class1
        class_weights = torch.tensor([num_class1 / total, num_class0 / total]).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Training loop
        best_val_auc = 0.0
        best_model_state = None
        epoch_history = []

        for epoch in range(epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            scheduler.step()

            # Evaluate every 2 epochs or last epoch
            if (epoch + 1) % 2 == 0 or (epoch + 1) == epochs:
                val_metrics = compute_metrics(model, val_loader, device)
                test_metrics = compute_metrics(model, test_loader, device)
                train_metrics = compute_metrics(model, train_loader, device)

                if val_metrics['auc'] > best_val_auc:
                    best_val_auc = val_metrics['auc']
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                epoch_history.append({
                    'epoch': epoch + 1,
                    'train_loss': float(train_loss),
                    'train_auc': train_metrics['auc'],
                    'train_accuracy': train_metrics['accuracy'],
                    'train_balanced_accuracy': train_metrics['balanced_accuracy'],
                    'val_auc': val_metrics['auc'],
                    'val_accuracy': val_metrics['accuracy'],
                    'val_balanced_accuracy': val_metrics['balanced_accuracy'],
                    'test_auc': test_metrics['auc'],
                    'test_accuracy': test_metrics['accuracy'],
                    'test_balanced_accuracy': test_metrics['balanced_accuracy'],
                })

                if verbose:
                    print(f"[{dataset_key}] Epoch {epoch+1}/{epochs} | "
                          f"Loss: {train_loss:.4f} | Val AUC: {val_metrics['auc']:.4f}")

        # Load best model and evaluate on validation set only for OpenEvolve
        if best_model_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

        val_metrics = compute_metrics(model, val_loader, device)

        train_auc_at_best, epoch_curve = _summarize_train_curve(epoch_history)
        return {
            'dataset': dataset_key,
            'auc': val_metrics['auc'],
            'accuracy': val_metrics['accuracy'],
            'balanced_accuracy': val_metrics['balanced_accuracy'],
            'val_auc': val_metrics['auc'],
            'train_auc': train_auc_at_best,
            'epoch_curve': epoch_curve,
            'params': params,
            'epoch_history': epoch_history,
        }

    except Exception as e:
        if verbose:
            traceback.print_exc()
        return {
            'dataset': dataset_key,
            'auc': 0.0,
            'accuracy': 0.0,
            'balanced_accuracy': 0.0,
            'val_auc': 0.0,
            'train_auc': 0.0,
            'epoch_curve': '',
            'params': 1e9,
            'error': str(e)
        }


def train_and_evaluate(
    program_path: str,
    epochs: int = 20,
    verbose: bool = False,
    seed: int = 42,
    batch_size: int = 16,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-4,
    datasets: Optional[List[str]] = None,
    num_gpus: Optional[int] = None,
    metrics_log_dir: str = 'metrics_log',
    **_  # Accept extra kwargs for backwards compatibility (device, etc.)
) -> Dict:
    """
    Train and evaluate a MIL model on multiple histopathology datasets.

    Uses DistributedDataParallel (DDP) for efficient multi-GPU training.
    Trains each dataset sequentially using all available GPUs.

    Args:
        program_path: Path to the program file containing create_model()
        epochs: Number of training epochs per dataset
        verbose: Whether to print training progress
        seed: Random seed for reproducibility
        batch_size: Batch size per GPU (effective batch = batch_size × num_gpus)
        learning_rate: Learning rate for optimizer
        weight_decay: Weight decay for regularization
        datasets: List of dataset keys to use (default: all)
        num_gpus: Number of GPUs to use (default: auto-detect and filter)

    Returns:
        Dictionary with averaged metrics across datasets
    """
    # Determine datasets to use
    if datasets is None:
        datasets = get_all_datasets()  # ['brca', 'nsclc', 'cptac']

    # Filter GPUs by memory capacity (exclude GPUs with < 75% memory of the largest GPU)
    import os
    total_gpus = torch.cuda.device_count()

    if total_gpus == 0:
        raise RuntimeError("No GPUs available for training")

    # Get memory info for all GPUs
    gpu_memory = []
    for i in range(total_gpus):
        props = torch.cuda.get_device_properties(i)
        gpu_memory.append({
            'id': i,
            'name': props.name,
            'total_memory': props.total_memory,
            'memory_gb': props.total_memory / (1024**3)
        })

    # Find GPU with max memory
    max_memory = max(gpu['total_memory'] for gpu in gpu_memory)

    # Filter GPUs: keep those with >= 75% of max memory
    filtered_gpus = [
        gpu for gpu in gpu_memory
        if gpu['total_memory'] >= 0.75 * max_memory
    ]

    # Get device IDs from filtered GPUs
    available_device_ids = [gpu['id'] for gpu in filtered_gpus]

    # Determine how many GPUs to use
    if num_gpus is None:
        if 'SLURM_GPUS_ON_NODE' in os.environ:
            # SLURM has allocated specific number of GPUs
            requested_gpus = int(os.environ['SLURM_GPUS_ON_NODE'])
        else:
            # Use all filtered GPUs
            requested_gpus = len(available_device_ids)

        # Use the minimum of requested and available
        num_gpus = min(requested_gpus, len(available_device_ids))

    # Select the GPUs to use (first N from filtered list)
    device_ids = available_device_ids[:num_gpus]

    if len(device_ids) == 0:
        raise RuntimeError("No suitable GPUs found after memory filtering")

    if verbose:
        print(f"\n{'='*80}")
        print(f"Multi-Dataset Training (Sequential with DistributedDataParallel)")
        print(f"{'='*80}")
        print(f"Program: {program_path}")
        print(f"Datasets: {datasets}")
        print(f"\nGPU Information:")
        print(f"  Total GPUs detected: {total_gpus}")
        for gpu in gpu_memory:
            status = "✓ SELECTED" if gpu['id'] in device_ids else "✗ Filtered (low memory)"
            print(f"    GPU {gpu['id']}: {gpu['name']:30s} {gpu['memory_gb']:5.1f} GB  {status}")
        print(f"  Using GPUs: {device_ids}")
        print(f"\nTraining Configuration:")
        print(f"  Mode: DistributedDataParallel (DDP)")
        print(f"  Epochs per dataset: {epochs}")
        print(f"  Batch size per GPU: {batch_size}")
        print(f"  Effective batch size: {batch_size * len(device_ids)}")
        print(f"  Num workers per GPU: 4")
        print(f"{'='*80}\n")

    # Train each dataset sequentially using DDP
    results = []
    all_histories = {}
    all_predictions = {}  # dataset_key -> {'val': (probs, labels), 'test': (...)}
    world_size = len(device_ids)

    for i, dataset_key in enumerate(datasets):
        if verbose:
            print(f"\n{'='*80}")
            print(f"Training dataset {i+1}/{len(datasets)}: {dataset_key}")
            print(f"{'='*80}\n")

        # Find a free port dynamically to avoid conflicts
        port = str(find_free_port())

        # Shared dictionary for results (using Manager for cross-process communication)
        manager = mp.Manager()
        return_dict = manager.dict()

        # Spawn DDP processes
        try:
            if verbose:
                print(f"[{dataset_key}] Spawning {world_size} DDP processes on GPUs {device_ids}")

            mp.spawn(
                train_single_dataset_ddp_worker,
                args=(
                    world_size,
                    return_dict,
                    program_path,
                    dataset_key,
                    device_ids,
                    epochs,
                    batch_size,
                    learning_rate,
                    weight_decay,
                    seed,
                    port
                ),
                nprocs=world_size,
                join=True
            )

            if verbose:
                print(f"[{dataset_key}] DDP processes completed")

            # Get result from rank 0
            if dataset_key in return_dict:
                result = return_dict[dataset_key]
                if verbose:
                    print(f"[{dataset_key}] Result retrieved from return_dict")
            else:
                if verbose:
                    print(f"[{dataset_key}] WARNING: No result in return_dict")
                result = {
                    'dataset': dataset_key,
                    'auc': 0.0,
                    'accuracy': 0.0,
                    'balanced_accuracy': 0.0,
                    'val_auc': 0.0,
                    'train_auc': 0.0,
                    'epoch_curve': '',
                    'params': 1e9,
                    'error': 'No result returned from training (rank 0 may have crashed silently)'
                }

            # Collect epoch history (train/val/test) before manager shuts down
            history_key = f'{dataset_key}_history'
            if history_key in return_dict:
                all_histories[dataset_key] = list(return_dict[history_key])
            preds_key = f'{dataset_key}_preds'
            if preds_key in return_dict:
                p = return_dict[preds_key]
                all_predictions[dataset_key] = {
                    'val': (np.asarray(p['val_probs']), np.asarray(p['val_labels'])),
                    'test': (np.asarray(p['test_probs']), np.asarray(p['test_labels'])),
                }

            results.append(result)

            if verbose:
                if 'error' in result:
                    print(f"\n[{dataset_key}] Training failed: {result['error']}")
                else:
                    print(f"\n[{dataset_key}] Training completed successfully!")
                    print(f"  AUC: {result['auc']:.4f}")
                    print(f"  Accuracy: {result['accuracy']:.4f}")
                    print(f"  Balanced Accuracy: {result['balanced_accuracy']:.4f}")

        except Exception as e:
            error_msg = f'DDP spawn exception: {str(e)}'
            if verbose:
                print(f"\n[{dataset_key}] {error_msg}")
                traceback.print_exc()

            # Collect any partial history before cleanup
            try:
                history_key = f'{dataset_key}_history'
                if history_key in return_dict:
                    all_histories[dataset_key] = list(return_dict[history_key])
            except Exception:
                pass

            # Check if we got a partial result before the crash
            if dataset_key in return_dict:
                result = return_dict[dataset_key]
                if 'error' not in result:
                    result['error'] = error_msg
                results.append(result)
            else:
                results.append({
                    'dataset': dataset_key,
                    'auc': 0.0,
                    'accuracy': 0.0,
                    'balanced_accuracy': 0.0,
                    'val_auc': 0.0,
                    'train_auc': 0.0,
                    'epoch_curve': '',
                    'params': 1e9,
                    'error': error_msg
                })

        finally:
            # Clean up manager
            manager.shutdown()

            # Aggressive GPU memory cleanup between datasets
            if verbose:
                print(f"[{dataset_key}] Cleaning up GPU memory...")

            # Force CUDA cleanup on all GPUs
            for gpu_id in device_ids:
                torch.cuda.set_device(gpu_id)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            # Additional cleanup
            import gc
            gc.collect()

            # Longer delay to ensure processes fully terminate and release GPU memory
            time.sleep(5)

            if verbose:
                print(f"[{dataset_key}] Cleanup complete\n")

    # Check if we got any results
    if len(results) == 0:
        return {
            'auc': 0.0,
            'accuracy': 0.0,
            'balanced_accuracy': 0.0,
            'val_auc': 0.0,
            'params': 1e9,
            'combined_score': 0.0,
            'error': 'No results from any dataset'
        }

    # Separate successful and failed results
    successful_results = [r for r in results if 'error' not in r]
    failed_results = [r for r in results if 'error' in r]

    # Collect per-dataset errors
    dataset_errors = {r['dataset']: r['error'] for r in failed_results}

    if verbose:
        print(f"\n{'='*80}")
        print("Per-Dataset Results:")
        print(f"{'='*80}")
        for r in results:
            if 'error' in r:
                print(f"  {r['dataset']}: ERROR - {r['error']}")
            else:
                print(f"  {r['dataset']}: AUC={r['auc']:.4f}, Acc={r['accuracy']:.4f}, "
                      f"BalAcc={r['balanced_accuracy']:.4f}")
        print(f"{'='*80}")

    # Compute averaged metrics INCLUDING failed datasets (which have 0.0 values)
    # This ensures failed datasets reduce the overall average
    avg_auc = np.mean([r['auc'] for r in results])
    avg_acc = np.mean([r['accuracy'] for r in results])
    avg_balanced_acc = np.mean([r['balanced_accuracy'] for r in results])
    avg_val_auc = np.mean([r['val_auc'] for r in results])
    avg_train_auc = np.mean([r.get('train_auc', 0.0) for r in results])

    # Get params from first successful result, or 1e9 if all failed
    params = successful_results[0]['params'] if successful_results else 1e9

    efficiency = float(avg_auc / (params / 1e6)) if params > 0 else 0.0
    combined_score = 0.95 * avg_auc + 0.05 * efficiency

    # One-line train/val trace per dataset, joined for the prompt. NEVER
    # contains test_auc — only train and val. Lets the LLM diagnose
    # overfitting on its own (large train-val gap, val plateau while train
    # climbs, etc.).
    epoch_curves = "; ".join(
        f"{r['dataset']}: {r['epoch_curve']}"
        for r in results if r.get('epoch_curve')
    )

    # Note: keep `auc, accuracy, balanced_accuracy, val_auc, params` adjacent
    # at the front of the dict — the plot parser's regex matches that exact
    # sequence in the OE log line. New fields go at the end.
    final_results = {
        'auc': float(avg_auc),
        'accuracy': float(avg_acc),
        'balanced_accuracy': float(avg_balanced_acc),
        'val_auc': float(avg_val_auc),
        'params': params,
        'efficiency': efficiency,
        'combined_score': combined_score,
        'per_dataset': {r['dataset']: {
            'auc': r['auc'],
            'accuracy': r['accuracy'],
            'balanced_accuracy': r['balanced_accuracy'],
            'train_auc': r.get('train_auc', 0.0),
        } for r in results},  # Include all results (successful and failed)
        'train_auc': float(avg_train_auc),
        'epoch_curves': epoch_curves,
    }

    # Add errors if any occurred
    if dataset_errors:
        final_results['errors'] = dataset_errors

    if verbose:
        print(f"\nAveraged Results (across {len(results)} datasets, {len(successful_results)} successful):")
        print(f"  AUC:           {avg_auc:.4f}")
        print(f"  Accuracy:      {avg_acc:.4f}")
        print(f"  Balanced Acc:  {avg_balanced_acc:.4f}")
        print(f"  Parameters:    {params:,}")
        if dataset_errors:
            print(f"\n  Errors encountered on {len(dataset_errors)} dataset(s):")
            for dataset, error in dataset_errors.items():
                print(f"    - {dataset}: {error}")
        print(f"{'='*80}\n")

    # Compute bootstrap AUC per dataset + split, then persist the full
    # per-program artifact bundle (JSON + NPZ with raw predictions).
    if all_histories:
        from metrics_utils import bootstrap_auc_stats, write_artifacts

        bootstrap_bundle = {}
        for ds_key, preds in all_predictions.items():
            bootstrap_bundle[ds_key] = {
                split: bootstrap_auc_stats(
                    preds[split][0], preds[split][1],
                    num_classes=2, task_type='binary', B=500,
                )
                for split in preds
            }

        # Expose averaged bootstrap means on the OpenEvolve-visible result.
        # Use the bootstrap mean as the selection signal — averaging 500
        # resamples is much less noise-bound than the single-shot val AUC,
        # which matters for the small histo val splits (BRCA val=95).
        # IMPORTANT: only val metrics may live in the OpenEvolve-visible
        # `final_results` — anything here ends up in the LLM's prompt via
        # `parent.metrics` → `_format_metrics`. Test bootstrap stats are still
        # written to the artifact JSON via `bootstrap_bundle` below.
        if bootstrap_bundle:
            val_means = [b['val']['mean'] for b in bootstrap_bundle.values() if 'val' in b]
            if val_means:
                final_results['val_auc_bootstrap_mean'] = float(np.mean(val_means))
                final_results['combined_score'] = 0.95 * final_results['val_auc_bootstrap_mean'] + 0.05 * efficiency

        write_artifacts(
            metrics_log_dir=metrics_log_dir,
            program_path=program_path,
            datasets_history=all_histories,
            predictions=all_predictions,
            bootstrap=bootstrap_bundle,
            hparams={
                'epochs': epochs, 'seed': seed, 'batch_size': batch_size,
                'learning_rate': learning_rate, 'weight_decay': weight_decay,
                'optimizer': 'AdamW', 'scheduler': 'CosineAnnealingLR',
                'world_size': world_size,
            },
        )
        if verbose:
            print(f"Artifacts: {metrics_log_dir}/{Path(program_path).stem}.{{json,npz}}")

    return final_results


# Backwards compatibility: single dataset training
def train_and_evaluate_single(
    program_path: str,
    dataset_key: str = 'brca',
    epochs: int = 20,
    device: str = 'cuda',
    verbose: bool = False,
    seed: int = 42,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-4,
    **_
) -> Dict:
    """
    Train and evaluate on a single dataset (backwards compatible).
    """
    gpu_id = 0
    if device.startswith('cuda:'):
        gpu_id = int(device.split(':')[1])

    result = train_single_dataset(
        program_path=program_path,
        dataset_key=dataset_key,
        gpu_id=gpu_id,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        verbose=verbose
    )

    if 'error' in result:
        return {
            'auc': 0.0,
            'accuracy': 0.0,
            'balanced_accuracy': 0.0,
            'val_auc': 0.0,
            'params': 1e9,
            'combined_score': 0.0,
            'error': result['error']
        }

    efficiency = float(result['auc'] / (result['params'] / 1e6)) if result['params'] > 0 else 0.0
    return {
        'auc': result['auc'],
        'accuracy': result['accuracy'],
        'balanced_accuracy': result['balanced_accuracy'],
        'val_auc': result['val_auc'],
        'params': result['params'],
        'efficiency': efficiency,
        'combined_score': 0.95 * result['auc'] + 0.05 * efficiency
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python train_histo.py <model_path> [epochs] [--single <dataset>]")
        print("Example: python train_histo.py initial_program_histo.py 20")
        print("Example: python train_histo.py initial_program_histo.py 20 --single brca")
        sys.exit(1)

    model_path = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 20

    # Check for single dataset mode
    single_dataset = None
    if '--single' in sys.argv:
        idx = sys.argv.index('--single')
        if idx + 1 < len(sys.argv):
            single_dataset = sys.argv[idx + 1]

    print(f"Training model from {model_path} for {epochs} epochs...")
    print("=" * 80)

    if single_dataset:
        print(f"Single dataset mode: {single_dataset}")
        results = train_and_evaluate_single(
            model_path,
            dataset_key=single_dataset,
            epochs=epochs,
            device='cuda:0',
            verbose=True,
            batch_size=16,
        )
    else:
        print("Multi-dataset mode: training on BRCA, NSCLC, CPTAC sequentially")
        print("Using DistributedDataParallel (DDP) for optimal GPU utilization")
        results = train_and_evaluate(
            model_path,
            epochs=epochs,
            verbose=True,
            batch_size=16,
        )

    if "error" in results:
        print(f"\nTraining failed: {results['error']}")
        sys.exit(1)
    else:
        print("\nTraining completed successfully!")
        print(f"Final combined score: {results['combined_score']:.4f}")
