"""Training & evaluation entry point for a single candidate program.

`train_and_evaluate(program_path)` loads the architecture from the given
Python file (which must define `create_model() -> nn.Module`), trains it on
each of the five MedMNIST datasets, and returns a dict of validation metrics
plus per-iteration artifacts (per-epoch history, raw predictions, bootstrap
AUC stats).

This is the function MedEvoNet's evaluator hands a candidate program to.
"""
from __future__ import annotations

import importlib.util
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

from dataloader import DATASETS_CONFIG, get_loaders, load_and_cache_datasets


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Model adaptation
# ---------------------------------------------------------------------------

def adapt_model_for_dataset(base_model: nn.Module, num_classes: int) -> nn.Module:
    """Swap the model's final Linear layer to match the dataset's class count.

    The seed program is written for an arbitrary number of classes; we
    rewrite the head once per dataset rather than asking the LLM to track
    it. Handles both `nn.Sequential` and modules that expose `.fc` or
    `.classifier`.
    """
    if isinstance(base_model, nn.Sequential):
        for i in range(len(base_model) - 1, -1, -1):
            if isinstance(base_model[i], nn.Linear):
                in_features = base_model[i].in_features
                base_model[i] = nn.Linear(in_features, num_classes)
                break
        return base_model

    if hasattr(base_model, 'fc') and isinstance(base_model.fc, nn.Linear):
        base_model.fc = nn.Linear(base_model.fc.in_features, num_classes)
    elif hasattr(base_model, 'classifier'):
        clf = base_model.classifier
        if isinstance(clf, nn.Linear):
            base_model.classifier = nn.Linear(clf.in_features, num_classes)
        elif isinstance(clf, nn.Sequential):
            for i in range(len(clf) - 1, -1, -1):
                if isinstance(clf[i], nn.Linear):
                    clf[i] = nn.Linear(clf[i].in_features, num_classes)
                    break
    return base_model


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _compute_metrics(model, loader, num_classes, task_type, device) -> dict:
    """Compute AUC, accuracy, balanced accuracy on a dataset."""
    model.eval()
    probs_list, preds_list, labels_list = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            if task_type == 'multi-label':
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).long()
            else:
                probs = torch.softmax(outputs, dim=1)
                preds = probs.argmax(dim=1)
            probs_list.append(probs.cpu().numpy())
            preds_list.append(preds.cpu().numpy())
            labels_list.append(labels.numpy())

    all_probs = np.vstack(probs_list)
    all_labels = np.vstack(labels_list)
    all_preds = np.vstack(preds_list) if task_type == 'multi-label' else np.concatenate(preds_list)

    # --- AUC ---
    try:
        if task_type == 'multi-label':
            if all_labels.shape[1] == 1:
                oh = np.zeros((len(all_labels), num_classes))
                oh[np.arange(len(all_labels)), all_labels.squeeze().astype(int)] = 1
                auc = roc_auc_score(oh, all_probs, average='macro', multi_class='ovr')
            else:
                auc = roc_auc_score(all_labels, all_probs, average='macro', multi_class='ovr')
        else:
            labels_flat = all_labels.squeeze()
            if num_classes == 2:
                auc = roc_auc_score(labels_flat, all_probs[:, 1])
            else:
                auc = roc_auc_score(labels_flat, all_probs, average='macro', multi_class='ovr')
    except Exception:
        auc = 0.0

    # --- Accuracy / Balanced accuracy ---
    try:
        if task_type == 'multi-label' and all_labels.shape[1] > 1:
            accs, bas = [], []
            for i in range(all_labels.shape[1]):
                accs.append(accuracy_score(all_labels[:, i].astype(int), all_preds[:, i]))
                try:
                    bas.append(balanced_accuracy_score(all_labels[:, i].astype(int), all_preds[:, i]))
                except ValueError:
                    bas.append(0.0)
            acc, bal = float(np.mean(accs)), float(np.mean(bas))
        else:
            labels_flat = all_labels.squeeze().astype(int)
            acc = float(accuracy_score(labels_flat, all_preds))
            bal = float(balanced_accuracy_score(labels_flat, all_preds))
    except Exception:
        acc, bal = 0.0, 0.0

    return {'auc': float(auc), 'accuracy': acc, 'balanced_accuracy': bal}


def _collect_predictions(model, loader, task_type, device):
    """Return (probs, labels) numpy arrays from a single inference pass.
    Used to persist best-val-epoch predictions for downstream bootstrapping."""
    model.eval()
    probs_list, labels_list = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = (torch.sigmoid(outputs) if task_type == 'multi-label'
                     else torch.softmax(outputs, dim=1))
            probs_list.append(probs.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.vstack(probs_list), np.vstack(labels_list)


# ---------------------------------------------------------------------------
# Per-dataset training loop
# ---------------------------------------------------------------------------

def _evaluate_on_dataset(base_model, dataset_name, num_classes, task_type,
                         epochs, device, verbose) -> dict:
    """Train on one dataset; restore best-val-epoch state; return best metrics
    + epoch history + predictions on val/test for the best state."""
    try:
        model = adapt_model_for_dataset(base_model, num_classes).to(device)
        train_loader, val_loader, test_loader, _, _ = get_loaders(dataset_name)

        if verbose:
            print(f"\n{'='*72}\nTraining on {dataset_name} ({num_classes} cls, {task_type})\n{'='*72}")

        criterion = nn.BCEWithLogitsLoss() if task_type == 'multi-label' else nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        best_auc = 0.0
        best_metrics = {'auc': 0.0, 'accuracy': 0.0, 'balanced_accuracy': 0.0}
        best_state = None
        history: List[dict] = []

        for epoch in range(epochs):
            model.train()
            total_loss, n_batches = 0.0, 0
            t0 = time.time()
            for images, labels in train_loader:
                images = images.to(device); labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                if task_type == 'multi-label':
                    labels = labels.float()
                    if labels.dim() == 2 and labels.size(1) == 1:
                        oh = torch.zeros(labels.size(0), num_classes, device=device)
                        oh.scatter_(1, labels.long(), 1)
                        labels = oh
                    loss = criterion(outputs, labels)
                else:
                    loss = criterion(outputs, labels.squeeze().long())
                loss.backward()
                optimizer.step()
                total_loss += loss.item(); n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            do_eval = ((epoch + 1) % 2 == 0) or ((epoch + 1) == epochs)
            if do_eval:
                val_m  = _compute_metrics(model, val_loader,  num_classes, task_type, device)
                test_m = _compute_metrics(model, test_loader, num_classes, task_type, device)
                if val_m['auc'] > best_auc:
                    best_auc = val_m['auc']
                    best_metrics = {k: val_m[k] for k in ('auc', 'accuracy', 'balanced_accuracy')}
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                history.append({
                    'epoch': epoch + 1, 'train_loss': avg_loss,
                    'val_auc': val_m['auc'], 'val_accuracy': val_m['accuracy'],
                    'val_balanced_accuracy': val_m['balanced_accuracy'],
                    'test_auc': test_m['auc'], 'test_accuracy': test_m['accuracy'],
                    'test_balanced_accuracy': test_m['balanced_accuracy'],
                })
                if verbose:
                    print(f"  ep {epoch+1:>2}/{epochs} loss={avg_loss:.4f} val_auc={val_m['auc']:.4f} "
                          f"(best {best_auc:.4f}) test_auc={test_m['auc']:.4f} t={time.time()-t0:.1f}s")
            elif verbose:
                print(f"  ep {epoch+1:>2}/{epochs} loss={avg_loss:.4f} t={time.time()-t0:.1f}s")

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        val_probs, val_labels   = _collect_predictions(model, val_loader,  task_type, device)
        test_probs, test_labels = _collect_predictions(model, test_loader, task_type, device)

        return {
            **best_metrics,
            'epoch_history': history,
            'predictions': {'val': (val_probs, val_labels), 'test': (test_probs, test_labels)},
            'num_classes': num_classes, 'task_type': task_type, 'error': None,
        }

    except Exception as exc:
        return {
            'auc': 0.0, 'accuracy': 0.0, 'balanced_accuracy': 0.0,
            'epoch_history': [], 'predictions': None,
            'num_classes': num_classes, 'task_type': task_type,
            'error': f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def train_and_evaluate(
    program_path: str,
    epochs: int = 10,
    device: str = 'cuda',
    verbose: bool = False,
    seed: int = 42,
    use_cache: bool = False,
    metrics_log_dir: str = 'metrics_log',
) -> Dict:
    """Train the architecture defined in `program_path` on all five MedMNIST
    datasets and return aggregated metrics.

    Returned keys (consumed by OpenEvolve as the fitness signal):
      - `auc` / `val_auc` / `avg_auc` / `combined_score` — mean macro AUC across
        the five datasets (this is what evolution optimises).
      - `accuracy`, `balanced_accuracy` — averaged similarly.
      - `params` — total parameter count.
      - `per_dataset` — per-dataset val metrics dict.
      - `val_auc_bootstrap_mean` — mean of per-dataset bootstrap AUC means.

    Per-iteration artifacts (per-epoch history JSON + best-val predictions
    NPZ + bootstrap stats) are written under `metrics_log_dir/<program_stem>.{json,npz}`.
    """
    try:
        set_seed(seed)
        load_and_cache_datasets(verbose=verbose, use_cache=use_cache)

        spec = importlib.util.spec_from_file_location('program', program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        model = program.create_model().to(device)
        params = sum(p.numel() for p in model.parameters())
        if verbose:
            print(f"\nLoaded model from {program_path} ({params:,} parameters)")

        per_dataset_results: Dict[str, dict] = {}
        dataset_errors: Dict[str, str] = {}
        all_histories: Dict[str, list] = {}

        for name, _, num_classes, task_type in DATASETS_CONFIG:
            base = program.create_model()
            result = _evaluate_on_dataset(base, name, num_classes, task_type, epochs, device, verbose)
            key = name.lower()
            per_dataset_results[key] = result
            if result['epoch_history']:
                all_histories[key] = result['epoch_history']
            if result['error']:
                dataset_errors[name] = result['error']

        avg_auc = float(np.mean([r['auc'] for r in per_dataset_results.values()]))
        avg_acc = float(np.mean([r['accuracy'] for r in per_dataset_results.values()]))
        avg_bal = float(np.mean([r['balanced_accuracy'] for r in per_dataset_results.values()]))
        params = sum(p.numel() for p in model.parameters())

        per_dataset = {
            n: {'auc': r['auc'], 'accuracy': r['accuracy'], 'balanced_accuracy': r['balanced_accuracy']}
            for n, r in per_dataset_results.items()
        }

        results = {
            'auc': avg_auc, 'accuracy': avg_acc, 'balanced_accuracy': avg_bal,
            'val_auc': avg_auc, 'avg_auc': avg_auc,
            'params': int(params),
            'combined_score': avg_auc,
            'per_dataset': per_dataset,
            **{f'auc_{n}': float(per_dataset_results[n.lower()]['auc'])
               for n, _, _, _ in DATASETS_CONFIG},
        }
        if dataset_errors:
            results['errors'] = dataset_errors

        # Bootstrap + artifact persistence
        from metrics_utils import bootstrap_auc_stats, write_artifacts
        predictions_bundle, bootstrap_bundle = {}, {}
        for ds_key, r in per_dataset_results.items():
            if r.get('predictions') is None:
                continue
            predictions_bundle[ds_key] = r['predictions']
            bootstrap_bundle[ds_key] = {
                split: bootstrap_auc_stats(
                    r['predictions'][split][0], r['predictions'][split][1],
                    num_classes=r['num_classes'], task_type=r['task_type'], B=500,
                )
                for split in r['predictions']
            }

        # Only validation metrics may leak back into OpenEvolve's prompt; test
        # bootstrap stats live in the artifact JSON for downstream analysis.
        if bootstrap_bundle:
            val_means = [b['val']['mean'] for b in bootstrap_bundle.values() if 'val' in b]
            if val_means:
                results['val_auc_bootstrap_mean'] = float(np.mean(val_means))

        if all_histories:
            write_artifacts(
                metrics_log_dir=metrics_log_dir,
                program_path=program_path,
                datasets_history=all_histories,
                predictions=predictions_bundle,
                bootstrap=bootstrap_bundle,
                hparams={'epochs': epochs, 'seed': seed, 'batch_size': 128,
                         'learning_rate': 1e-3, 'optimizer': 'Adam'},
            )

        if verbose:
            print(f"\n{'='*72}\nFinal: avg AUC {avg_auc:.4f} acc {avg_acc:.4f} params {params:,}\n{'='*72}")
            for name, _, _, _ in DATASETS_CONFIG:
                r = per_dataset_results[name.lower()]
                err = f"  (ERROR: {dataset_errors[name]})" if name in dataset_errors else ""
                print(f"  {name:18s} AUC {r['auc']:.4f}  Acc {r['accuracy']:.4f}{err}")

        return results

    except Exception as exc:
        if verbose:
            import traceback
            traceback.print_exc()
        return {
            'auc': 0.0, 'accuracy': 0.0, 'balanced_accuracy': 0.0,
            'val_auc': 0.0, 'avg_auc': 0.0,
            'params': int(1e9), 'combined_score': 0.0,
            'error': str(exc),
        }


if __name__ == '__main__':
    import sys
    program_path = sys.argv[1] if len(sys.argv) > 1 else 'seed_program.py'
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    print(f"Training {program_path} for {epochs} epochs/dataset ...")
    out = train_and_evaluate(program_path, epochs=epochs, device='cuda', verbose=True)
    if 'error' in out:
        print(f"\nFailed: {out['error']}")
        sys.exit(1)
    print("\n✓ done")
