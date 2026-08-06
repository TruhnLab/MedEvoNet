"""autoresearch MedMNIST baseline — FROZEN evaluation pipeline.

DO NOT EDIT during the search. Read-only equivalent of autoresearch's
``prepare.py``: it owns datasets, the fixed training loop, the metric, AND the
artifact logging. The agent only edits ``create_model()`` in ``train.py``.

To guarantee the autoresearch baseline is scored *identically* to OpenEvolve
— and produces artifacts the OpenEvolve plotter can read verbatim — this
delegates to OpenEvolve's own evaluator (``train_2D.train_and_evaluate`` +
``metrics_utils``). That gives, per experiment:

  * mean / per-dataset validation AUC (the objective is ``mean_val_auc``)
  * mean / per-dataset test AUC
  * parameter count
  * per-dataset val & test bootstrap AUC stats (B=500) in the artifact JSON
  * raw best-val-epoch probs + labels (val & test) in the artifact NPZ, so the
    plotter's paired bootstrap (B=1000) + significance markers work unchanged

Each experiment writes, into a per-session run directory laid out exactly like
an OpenEvolve run:

    runs/mnist/<ts>_<jobid>/
        openevolve/logs/openevolve_run.log   # OpenEvolve-format trajectory
        artifacts/<uid>.py                    # snapshot of the candidate train.py
        artifacts/<uid>.json                  # per-dataset metrics + bootstrap
        artifacts/<uid>.npz                   # raw probs/labels for bootstrap

so you can plot it with the OpenEvolve script and ZERO code changes:

    python plot_combined_improvements.py --mnist-run <that run dir>
"""
import os
import sys
import time
import uuid
import json

# --- Load the repository's frozen MedMNIST trainer -------------------------
# The trainer is <repo-root>/train.py. We load it via importlib under a distinct
# module name so it does not clash with this directory's *editable* candidate
# `train.py`. Scoring and artifacts are therefore identical to the evolutionary
# track.
import importlib.util  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)  # dataloader, metrics_utils, run_utils
_spec = importlib.util.spec_from_file_location(
    '_medevonet_medmnist_trainer', os.path.join(_ROOT, 'train.py'))
train_2D = importlib.util.module_from_spec(_spec)  # kept name for minimal diff
_spec.loader.exec_module(train_2D)

# --- Fixed experiment configuration (inherited from OpenEvolve) ------------
EPOCHS = int(os.environ.get('AUTORESEARCH_EPOCHS', '10'))   # 10 = fair setting
DEVICE = os.environ.get('AUTORESEARCH_DEVICE', 'cuda')
DATASETS = ['dermamnist', 'chestmnist', 'octmnist', 'pneumoniamnist', 'breastmnist']
HERE = os.path.dirname(os.path.abspath(__file__))


# --- Per-session OpenEvolve-style run directory ----------------------------

def get_run_dir():
    """Resolve (and create) the run directory shared by all experiments in a
    session. Reused across calls via a `.current_run` pointer so the whole loop
    logs into one OpenEvolve-style run dir. Override/resume with
    AUTORESEARCH_RUN_DIR."""
    ptr = os.path.join(HERE, '.current_run')
    run_dir = os.environ.get('AUTORESEARCH_RUN_DIR')
    if not run_dir and os.path.exists(ptr):
        run_dir = open(ptr).read().strip()
    if not run_dir:
        ts = time.strftime('%Y%m%d_%H%M%S')
        jid = os.environ.get('SLURM_JOB_ID', 'local')
        run_dir = os.path.join(HERE, 'runs', 'mnist', f'{ts}_{jid}')
        with open(ptr, 'w') as f:
            f.write(run_dir)

    os.makedirs(os.path.join(run_dir, 'openevolve', 'logs'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'artifacts'), exist_ok=True)

    # `latest` symlink, matching OpenEvolve's discover_run() convention.
    latest = os.path.join(HERE, 'runs', 'mnist', 'latest')
    try:
        os.makedirs(os.path.dirname(latest), exist_ok=True)
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(run_dir, latest)
    except OSError:
        pass
    return run_dir


def _next_iteration(run_dir):
    """Monotonic experiment counter persisted in the run dir (survives git
    resets and resumes). Returns the iteration index for this experiment."""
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
    """Read per-dataset best-val-epoch val/test AUC from the artifact JSON
    (the same selection the OpenEvolve plotter uses)."""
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
    """Append an OpenEvolve-format line so plot_*_improvements.parse_improvements
    reads this run with no changes. Iteration 0 uses the 'Evaluated program'
    phrasing (the baseline); later experiments use 'Iteration N' + 'Metrics:'.
    per_dataset carries VAL auc under the 'auc' key (signature-matched to the
    artifact JSON for test-metric enrichment + bootstrap)."""
    log_path = os.path.join(run_dir, 'openevolve', 'logs', 'openevolve_run.log')
    ts = time.strftime('%Y-%m-%d %H:%M:%S,000')
    avg = results.get('avg_auc', 0.0)
    pd_repr = {ds: {'auc': v['val_auc']} for ds, v in per_ds.items()}
    metrics_str = (
        f"auc={avg:.4f}, accuracy={results.get('accuracy', 0.0):.4f}, "
        f"balanced_accuracy={results.get('balanced_accuracy', 0.0):.4f}, "
        f"val_auc={avg:.4f}, avg_auc={avg:.4f}, "
        f"params={results.get('params', 0)}.0000, "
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
    """Train+evaluate the current candidate architecture exactly as OpenEvolve
    does, write the OpenEvolve-format artifacts + log, and return metrics.

    Returns dict: mean_val_auc (objective), mean_test_auc, params, per_dataset
    {ds: {val_auc, test_auc}}, uid, iteration, run_dir.
    """
    if train_py_path is None:
        train_py_path = os.path.join(HERE, 'train.py')

    run_dir = get_run_dir()
    artifacts_dir = os.path.join(run_dir, 'artifacts')
    uid = uuid.uuid4().hex

    # Snapshot the candidate source so train_and_evaluate names artifacts by
    # <uid> and embeds this experiment's create_model() in the JSON.
    snap = os.path.join(artifacts_dir, f'{uid}.py')
    with open(train_py_path) as src, open(snap, 'w') as dst:
        dst.write(src.read())

    results = train_2D.train_and_evaluate(
        snap, epochs=EPOCHS, device=DEVICE, verbose=verbose,
        use_cache=False, metrics_log_dir=artifacts_dir,
    )
    if 'error' in results and results.get('avg_auc', 0.0) == 0.0:
        raise RuntimeError(f"training failed: {results.get('error')}")

    json_path = os.path.join(artifacts_dir, f'{uid}.json')
    per_ds = _per_dataset_from_artifact(json_path) if os.path.exists(json_path) else {}
    if not per_ds:  # fall back to val-only from results if artifact missing
        per_ds = {ds: {'val_auc': v.get('auc', 0.0), 'test_auc': 0.0}
                  for ds, v in results.get('per_dataset', {}).items()}

    iteration = _next_iteration(run_dir)
    _append_log(run_dir, iteration, uid, results, per_ds)

    mean_val = float(results.get('avg_auc', 0.0))
    test_vals = [v['test_auc'] for v in per_ds.values() if v.get('test_auc')]
    mean_test = float(sum(test_vals) / len(test_vals)) if test_vals else 0.0

    return {
        'mean_val_auc': mean_val,
        'mean_test_auc': mean_test,
        'params': int(results.get('params', 0)),
        'per_dataset': per_ds,
        'uid': uid,
        'iteration': iteration,
        'run_dir': run_dir,
    }
