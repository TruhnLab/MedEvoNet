"""autoresearch HISTO baseline — FROZEN evaluation pipeline.

DO NOT EDIT during the search. Read-only equivalent of autoresearch's
``prepare.py``: it owns the datasets, the fixed training loop, the metric, and
the artifact logging. The agent only edits ``create_model()`` in ``train.py``.

To guarantee this baseline is scored *identically* to OpenEvolve — and produces
artifacts the OpenEvolve plotter reads verbatim — it delegates to OpenEvolve's
own histo evaluator (``train_histo.train_and_evaluate`` + ``metrics_utils``),
with exactly the settings from ``evaluator_histo.py``:

    3 cohorts (TCGA-BRCA, TCGA-NSCLC, CPTAC-NSCLC), frozen UNI embeddings,
    20 epochs, AdamW(lr=1e-5, wd=1e-4), batch 16, seed 42, DDP over all GPUs.

Objective: maximize ``mean_val_auc`` (mean validation AUC across the 3 cohorts).

Each experiment writes an OpenEvolve-style run directory:

    runs/vanilla/<ts>_<jobid>/
        openevolve/logs/openevolve_run.log   # OpenEvolve-format trajectory
        artifacts/<uid>.py                    # snapshot of the candidate train.py
        artifacts/<uid>.json                  # per-cohort metrics + bootstrap
        artifacts/<uid>.npz                   # raw probs/labels for paired bootstrap

so it plots with the OpenEvolve script and ZERO code changes:

    python plot_combined_improvements.py --vanilla-run <that run dir>
"""
import os
import sys
import time
import uuid
import json

# Load the repository's frozen histopathology trainer (<repo-root>/histo/train.py)
# via importlib, under a distinct name, so it does not clash with this
# directory's *editable* candidate `train.py`. Scoring and artifacts are then
# identical to the evolutionary track.
import importlib.util  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_HISTO = os.path.join(_ROOT, 'histo')
for _p in (_ROOT, _HISTO):
    if _p not in sys.path:
        sys.path.insert(0, _p)  # dataloader, metrics_utils, run_utils
_spec = importlib.util.spec_from_file_location(
    '_medevonet_histo_trainer', os.path.join(_HISTO, 'train.py'))
train_histo = importlib.util.module_from_spec(_spec)  # kept name for minimal diff
_spec.loader.exec_module(train_histo)

# --- Fixed experiment configuration (mirrors evaluator_histo.evaluate) -----
EPOCHS = int(os.environ.get('AUTORESEARCH_EPOCHS', '20'))
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
DATASETS = ['brca', 'nsclc', 'cptac']
HERE = os.path.dirname(os.path.abspath(__file__))


def get_run_dir():
    """Resolve (and create) the run dir shared by all experiments in this run.
    Persisted via a `.current_run` pointer so the whole loop (across chained
    SLURM jobs) logs into one OpenEvolve-style run dir."""
    ptr = os.path.join(HERE, '.current_run')
    run_dir = os.environ.get('AUTORESEARCH_RUN_DIR')
    if not run_dir and os.path.exists(ptr):
        run_dir = open(ptr).read().strip()
    if not run_dir:
        ts = time.strftime('%Y%m%d_%H%M%S')
        jid = os.environ.get('SLURM_JOB_ID', 'local')
        run_dir = os.path.join(HERE, 'runs', 'vanilla', f'{ts}_{jid}')
        with open(ptr, 'w') as f:
            f.write(run_dir)

    os.makedirs(os.path.join(run_dir, 'openevolve', 'logs'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'artifacts'), exist_ok=True)
    latest = os.path.join(HERE, 'runs', 'vanilla', 'latest')
    try:
        os.makedirs(os.path.dirname(latest), exist_ok=True)
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(run_dir, latest)
    except OSError:
        pass
    return run_dir


def _next_iteration(run_dir):
    cfile = os.path.join(run_dir, 'openevolve', 'logs', '.counter')
    n = 0
    if os.path.exists(cfile):
        try:
            n = int(open(cfile).read().strip())
        except ValueError:
            n = 0
    with open(cfile, 'w') as f:
        f.write(str(n + 1))
    return n


def _per_dataset_from_artifact(json_path):
    """Per-cohort best-val-epoch val/test AUC — the same selection the
    OpenEvolve plotter makes."""
    with open(json_path) as f:
        data = json.load(f)
    out = {}
    for ds, epochs in data.get('datasets', {}).items():
        if not epochs:
            continue
        best = max(epochs, key=lambda e: e.get('val_auc', 0))
        out[ds] = {'val_auc': best.get('val_auc', 0.0),
                   'test_auc': best.get('test_auc', 0.0)}
    return out


def _append_log(run_dir, iteration, uid, results, per_ds):
    """Append an OpenEvolve-format line so plot_histo_improvements.parse_improvements
    reads this run unchanged.

    NOTE the histo regex requires `params` to come IMMEDIATELY after `val_auc`
    (optionally with train_auc between) — unlike the MedMNIST format. Keep that
    field order.
    """
    log_path = os.path.join(run_dir, 'openevolve', 'logs', 'openevolve_run.log')
    ts = time.strftime('%Y-%m-%d %H:%M:%S,000')
    avg = results.get('avg_auc', results.get('auc', 0.0))
    pd_repr = {ds: {'auc': v['val_auc']} for ds, v in per_ds.items()}
    metrics_str = (
        f"auc={avg:.4f}, accuracy={results.get('accuracy', 0.0):.4f}, "
        f"balanced_accuracy={results.get('balanced_accuracy', 0.0):.4f}, "
        f"val_auc={avg:.4f}, params={results.get('params', 0)}.0000, "
        f"efficiency={results.get('efficiency', 0.0):.4f}, "
        f"combined_score={results.get('combined_score', 0.0):.4f}, "
        f"per_dataset={pd_repr}, "
        f"val_auc_bootstrap_mean={results.get('val_auc_bootstrap_mean', avg):.4f}"
    )
    with open(log_path, 'a') as f:
        if iteration == 0:
            f.write(f"{ts} - openevolve.evaluator - INFO - "
                    f"Evaluated program {uid} in 0.00s: {metrics_str}\n")
        else:
            f.write(f"{ts} - openevolve.process_parallel - INFO - "
                    f"Iteration {iteration}: Program {uid}\n")
            f.write(f"{ts} - openevolve.process_parallel - INFO - "
                    f"Metrics: {metrics_str}\n")


def run_experiment(train_py_path=None, verbose=True):
    """Train+evaluate the current candidate MIL aggregator exactly as OpenEvolve
    does, write OpenEvolve-format artifacts + log, and return metrics."""
    if train_py_path is None:
        train_py_path = os.path.join(HERE, 'train.py')

    run_dir = get_run_dir()
    artifacts_dir = os.path.join(run_dir, 'artifacts')
    uid = uuid.uuid4().hex

    snap = os.path.join(artifacts_dir, f'{uid}.py')
    with open(train_py_path) as src, open(snap, 'w') as dst:
        dst.write(src.read())

    results = train_histo.train_and_evaluate(
        snap,
        epochs=EPOCHS,
        verbose=verbose,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        datasets=DATASETS,
        metrics_log_dir=artifacts_dir,
    )

    # Mirror evaluator_histo's selection signal (bootstrap val AUC + efficiency).
    auc_signal = results.get('val_auc_bootstrap_mean', results.get('auc', 0.0))
    results['combined_score'] = 0.95 * auc_signal + 0.05 * results.get('efficiency', 0.0)

    avg = float(results.get('avg_auc', results.get('auc', 0.0)))
    if avg == 0.0:
        raise RuntimeError(f"training failed: {results.get('error', 'val AUC = 0')}")

    json_path = os.path.join(artifacts_dir, f'{uid}.json')
    per_ds = _per_dataset_from_artifact(json_path) if os.path.exists(json_path) else {}
    if not per_ds:
        per_ds = {ds: {'val_auc': v.get('auc', 0.0), 'test_auc': 0.0}
                  for ds, v in results.get('per_dataset', {}).items()}

    iteration = _next_iteration(run_dir)
    _append_log(run_dir, iteration, uid, results, per_ds)

    test_vals = [v['test_auc'] for v in per_ds.values() if v.get('test_auc')]
    return {
        'mean_val_auc': avg,
        'mean_test_auc': float(sum(test_vals) / len(test_vals)) if test_vals else 0.0,
        'params': int(results.get('params', 0)),
        'per_dataset': per_ds,
        'uid': uid,
        'iteration': iteration,
        'run_dir': run_dir,
    }
