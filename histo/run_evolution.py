#!/usr/bin/env python3
"""Run MedEvoNet's histopathology evolution loop.

Evolves the multiple-instance-learning (MIL) aggregation module on top of
frozen UNI patch embeddings for whole-slide cancer subtyping across TCGA-BRCA,
TCGA-NSCLC and CPTAC-NSCLC. Fitness is the mean validation AUC over the three
cohorts; the held-out test set is reported for monitoring only.

Run this from the `histo/` directory:

    python run_evolution.py vanilla     # vanilla self-attention seed
    python run_evolution.py meanpool    # mean-pooling seed (shared baseline)

Prerequisite: pre-extracted UNI features must be available and reachable via
the MEDEVONET_HISTO_FEATURES environment variable (see DATA.md). The cohort
train/validation/test folds are bundled in `labels/`.

Provider selection mirrors the MedMNIST track (see `.env.example`):
  * Azure OpenAI when AZURE_OPENAI_API_KEY is set (uses AzureLLM);
  * otherwise an OpenAI-compatible endpoint via `config.yaml`.

Output: `runs/<seed>/<timestamp>_<jobid>/`, with the OpenEvolve database under
`openevolve/` and per-iteration artifacts (metrics JSON + prediction NPZ) under
`artifacts/`.
"""

import json
import multiprocessing
import os
import sys

# The shared modules (azure_llm, run_utils, metrics_utils) live at the repo
# root, one level above this track. Put both directories on the path so the
# spawned evaluation workers can import them too.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ['PYTHONPATH'] = os.pathsep.join(
    [_HERE, _ROOT, os.environ.get('PYTHONPATH', '')]
).rstrip(os.pathsep)

from dotenv import load_dotenv
from openevolve import run_evolution
from openevolve.config import Config, LLMConfig, LLMModelConfig

from run_utils import make_run_dir, set_artifacts_dir, write_run_info


SEEDS = {
    'vanilla':  ('seeds/vanilla_attention.py', 'Vanilla self-attention (O(N^2))'),
    'meanpool': ('seeds/mean_pooling.py',      'Mean-pooling MIL (shared baseline)'),
}


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    load_dotenv()

    seed_key = sys.argv[1] if len(sys.argv) > 1 else 'vanilla'
    if seed_key not in SEEDS:
        print(f"Usage: python run_evolution.py <{'|'.join(SEEDS)}>")
        sys.exit(1)
    seed_program, seed_label = SEEDS[seed_key]

    config = Config.from_yaml('config.yaml')

    if os.getenv('AZURE_OPENAI_API_KEY'):
        from azure_llm import AzureLLM

        def init_azure_llm(model_config):
            return AzureLLM(model_config)

        config.llm = LLMConfig(
            models=[
                LLMModelConfig(
                    name='azure-medevonet',
                    init_client=init_azure_llm,
                    weight=1.0,
                    temperature=0.7,
                    system_message=config.prompt.system_message,
                )
            ]
        )
        print("LLM provider: Azure OpenAI (AzureLLM)")
    else:
        print(f"LLM provider: OpenAI compatible (model={config.llm.primary_model}, "
              f"api_base={config.llm.api_base})")

    run_dir = make_run_dir(task=seed_key)
    artifacts_dir = run_dir / 'artifacts'
    set_artifacts_dir(artifacts_dir)

    hparams = {
        'initial_program': seed_program,
        'evaluator': 'evaluator.py',
        'config': 'config.yaml',
        'iterations': 70,
    }
    write_run_info(run_dir, hparams, extra={'seed': seed_key, 'label': seed_label})
    print("=" * 72)
    print(f"MedEvoNet histopathology evolution  -  seed: {seed_label}")
    print(f"Run dir: {run_dir}")
    print("=" * 72, flush=True)

    result = run_evolution(
        initial_program=seed_program,
        evaluator='evaluator.py',
        config=config,
        iterations=hparams['iterations'],
        output_dir=str(run_dir / 'openevolve'),
    )

    print("\nEvolution completed.")
    print(f"  Val AUC:    {result.metrics.get('auc', 0):.4f}")
    print(f"  Parameters: {result.metrics.get('params', 0):,}")

    best_model_path = str(run_dir / 'openevolve' / 'best' / 'best_program.py')
    if not os.path.exists(best_model_path):
        print(f"Warning: best program not found at {best_model_path}")
        sys.exit(0)

    print("\nFinal training on best model (20 epochs)...")
    from train import train_and_evaluate
    final = train_and_evaluate(
        best_model_path, epochs=20, device='cuda', verbose=True,
        batch_size=8, datasets=['brca', 'nsclc', 'cptac'],
        metrics_log_dir=str(artifacts_dir),
    )
    if 'error' not in final:
        print(f"\nFinal: val AUC {final.get('auc', 0):.4f}, params {final.get('params', 0):,}")
        with open(run_dir / 'final_results.json', 'w') as f:
            json.dump(final, f, indent=2)
        print(f"Saved: {run_dir / 'final_results.json'}")
    else:
        print(f"\nFinal training failed: {final['error']}")
