"""OpenEvolve evaluator for multi-dataset histopathology MIL classification.

Trains each candidate on TCGA-BRCA, TCGA-NSCLC, and CPTAC-NSCLC sequentially
using DDP across all available GPUs. Returns average val AUC as fitness.
Test set is reserved for final evaluation only — never informs selection.

Per-iteration artifacts (metrics JSON + prediction NPZ + bootstrap stats) are
written to `OPENEVOLVE_ARTIFACTS_DIR`; falls back to `metrics_log/` if unset.
"""

from train import train_and_evaluate
from run_utils import get_artifacts_dir


def evaluate(program_path: str) -> dict:
    artifacts_dir = get_artifacts_dir()
    metrics = train_and_evaluate(
        program_path,
        epochs=20,
        verbose=False,
        batch_size=16,
        learning_rate=1e-5,
        weight_decay=1e-4,
        datasets=['brca', 'nsclc', 'cptac'],
        metrics_log_dir=str(artifacts_dir) if artifacts_dir else 'metrics_log',
    )
    # Selection signal: prefer the bootstrap-resampled val AUC (mean across
    # 500 resamples per dataset, averaged across datasets) — much more stable
    # than the single-shot val AUC on the small histo val splits (BRCA val=95
    # → ±0.025–0.03 noise floor on raw AUC). Falls back to plain auc if
    # bootstrap stats are absent (e.g. error path).
    if isinstance(metrics, dict):
        auc_signal = metrics.get(
            'val_auc_bootstrap_mean',
            metrics.get('auc', 0.0),
        )
        efficiency = metrics.get('efficiency', 0.0)
        metrics['combined_score'] = 0.95 * auc_signal + 0.05 * efficiency
    return metrics
