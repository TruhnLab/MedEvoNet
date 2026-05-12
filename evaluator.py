"""OpenEvolve evaluator: hands a candidate program to `train.train_and_evaluate`
and returns the metrics dict that the evolution loop consumes as fitness.

Per-iteration artifacts (metrics JSON + raw predictions NPZ + bootstrap stats)
are written into the directory set by `OPENEVOLVE_ARTIFACTS_DIR` (which
`run_evolution.py` configures), falling back to `./metrics_log/` for ad-hoc
manual runs.
"""

from train import train_and_evaluate
from run_utils import get_artifacts_dir


def evaluate(program_path: str) -> dict:
    """Train the candidate on all five MedMNIST datasets and return the
    aggregated metrics. Selection signal is `combined_score` (= mean val AUC).
    """
    artifacts_dir = get_artifacts_dir()
    return train_and_evaluate(
        program_path,
        epochs=10,
        device='cuda',
        verbose=False,
        use_cache=False,
        metrics_log_dir=str(artifacts_dir) if artifacts_dir else 'metrics_log',
    )
