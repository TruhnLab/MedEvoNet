"""Shared helpers for per-iteration metrics artifacts and bootstrap AUC CIs.

Two types of per-program artifact are written under the configured
`metrics_log_dir`:

 1. `<program_stem>.json` — per-epoch scalar metrics per dataset (plus
    bootstrap stats + metadata). Human-readable.
 2. `<program_stem>.npz` — raw best-val-epoch probs + labels per dataset
    and split. Lets us re-bootstrap or run different downstream analyses
    later without retraining.

Rationale for the split: JSON stays small enough to grep/diff; the bulky
arrays go into a compressed binary file next to it. A program's UUID stem
identifies both files together.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_auc_stats(
    probs: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 2,
    task_type: str = 'binary',
    B: int = 500,
    seed: int = 1234,
) -> Dict[str, float]:
    """Bootstrap AUC by resampling prediction indices with replacement.

    `probs` shape:
      - binary (num_classes == 2):   (N,) with positive-class probability,
                                     OR (N, 2) softmax output
      - multi-class:                  (N, C)
      - multi-label:                  (N, C) sigmoid outputs

    `labels` shape:
      - binary / multi-class:         (N,) integer class ids
      - multi-label:                  (N, C) 0/1 matrix

    Returns dict: mean, std, ci_low (2.5%), ci_high (97.5%), n_samples,
    n_bootstraps.
    """
    n = len(labels)
    if n == 0:
        return {'mean': float('nan'), 'std': 0.0, 'ci_low': float('nan'),
                'ci_high': float('nan'), 'n_samples': 0, 'n_bootstraps': 0}

    rng = np.random.default_rng(seed)
    scores: List[float] = []

    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        p = probs[idx]
        y = labels[idx]
        try:
            if task_type == 'multi-label':
                scores.append(float(roc_auc_score(y, p, average='macro', multi_class='ovr')))
            elif num_classes == 2:
                if p.ndim == 2 and p.shape[1] == 2:
                    p = p[:, 1]
                if len(np.unique(y)) < 2:
                    continue
                scores.append(float(roc_auc_score(y, p)))
            else:
                if len(np.unique(y)) < 2:
                    continue
                scores.append(float(roc_auc_score(y, p, average='macro', multi_class='ovr')))
        except ValueError:
            continue

    a = np.asarray(scores, dtype=np.float64)
    if a.size == 0:
        return {'mean': float('nan'), 'std': 0.0, 'ci_low': float('nan'),
                'ci_high': float('nan'), 'n_samples': int(n), 'n_bootstraps': 0}
    return {
        'mean': float(a.mean()),
        'std': float(a.std(ddof=1)) if a.size > 1 else 0.0,
        'ci_low': float(np.percentile(a, 2.5)),
        'ci_high': float(np.percentile(a, 97.5)),
        'n_samples': int(n),
        'n_bootstraps': int(a.size),
    }


# ---------------------------------------------------------------------------
# Environment metadata
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = subprocess.call(
            ['git', 'diff-index', '--quiet', 'HEAD', '--'], stderr=subprocess.DEVNULL
        )
        return f"{out}{'-dirty' if dirty else ''}"
    except Exception:
        return 'unknown'


def environment_info() -> Dict:
    """Return a small dict capturing the current run environment."""
    return {
        'git_sha': _git_sha(),
        'host': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'python': sys.version.split()[0],
        'timestamp': time.strftime('%Y%m%d_%H%M%S'),
    }


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------

def write_artifacts(
    metrics_log_dir: str,
    program_path: str,
    *,
    datasets_history: Dict[str, list],
    predictions: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
    bootstrap: Dict[str, Dict[str, dict]],
    hparams: Dict,
) -> Optional[Tuple[Path, Path]]:
    """Persist the per-program JSON + NPZ artifact bundle.

    Parameters
    ----------
    metrics_log_dir
        Directory to write into (created if missing).
    program_path
        Path to the program being evaluated; its stem names the artifacts.
    datasets_history
        Mapping `dataset_name -> list[epoch_dict]` with per-epoch scalar
        metrics (same format the legacy code wrote).
    predictions
        Mapping `dataset_name -> { split: (probs, labels) }` for 'val' and
        'test' at the best-val epoch.
    bootstrap
        Mapping `dataset_name -> { split: stats_dict }` for the same
        best-val-epoch predictions. `stats_dict` is the output of
        `bootstrap_auc_stats`.
    hparams
        Training hyperparameters (seed, epochs, lr, batch_size, ...).
    """
    try:
        log_dir = Path(metrics_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(program_path).stem
        json_path = log_dir / f'{stem}.json'
        npz_path = log_dir / f'{stem}.npz'

        # Embed the program source so the model is reconstructable even if the
        # OpenEvolve checkpoint/best dirs are lost (SLURM SIGKILL, tempdir wipe).
        program_code = None
        try:
            with open(program_path, 'r') as f:
                program_code = f.read()
        except OSError as e:
            print(f"[metrics_utils] Warning: could not read program source for "
                  f"{program_path}: {e}", flush=True)

        json_data = {
            'program_path': program_path,
            'program_code': program_code,
            'timestamp': time.strftime('%Y%m%d_%H%M%S'),
            'hparams': hparams,
            'environment': environment_info(),
            'datasets': datasets_history,
            'bootstrap': bootstrap,
            'artifact_npz': npz_path.name,
        }
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)

        npz_payload = {}
        for ds, splits in predictions.items():
            for split, (probs, labels) in splits.items():
                npz_payload[f'{ds}__{split}__probs'] = np.asarray(probs, dtype=np.float32)
                npz_payload[f'{ds}__{split}__labels'] = np.asarray(labels, dtype=np.int32)
        np.savez_compressed(npz_path, **npz_payload)

        return json_path, npz_path
    except Exception as e:
        print(f"[metrics_utils] Warning: failed to write artifacts: {e}", flush=True)
        return None


def load_artifact_npz(npz_path: str) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """Load a bundle written by `write_artifacts` back into nested dicts
    `{dataset: {split: {'probs': arr, 'labels': arr}}}`."""
    data = np.load(npz_path)
    out: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for key in data.files:
        ds, split, kind = key.split('__')
        out.setdefault(ds, {}).setdefault(split, {})[kind] = data[key]
    return out
