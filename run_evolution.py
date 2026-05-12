#!/usr/bin/env python3
"""Run MedEvoNet's MedMNIST evolution loop.

Output is written to `runs/mnist/<timestamp>_<jobid>/`. A `runs/mnist/latest`
symlink is updated to point at the most recent run. Per-iteration artifacts
(metrics JSON + prediction NPZ) land in that run's `artifacts/` directory.

Provider selection (set in `.env`; see `.env.example`):
  * Azure OpenAI: set `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`,
    `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT` — `AzureLLM` is used.
  * Standard OpenAI / OpenAI-compatible endpoint: set `OPENAI_API_KEY` (and
    optionally `OPENAI_API_BASE`); the upstream openevolve `OpenAILLM` is used
    via the `primary_model` declared in `config.yaml`.

Optional: `MEDMNIST_ROOT` to override the medmnist cache location (default
`~/.medmnist`).
"""

import json
import multiprocessing
import os
import sys

from dotenv import load_dotenv
from openevolve import run_evolution
from openevolve.config import Config, LLMConfig, LLMModelConfig

from run_utils import make_run_dir, set_artifacts_dir, write_run_info


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    load_dotenv()

    config = Config.from_yaml('config.yaml')

    # Provider: Azure OpenAI when AZURE_OPENAI_API_KEY is present, otherwise
    # standard OpenAI via the api_base/model declared in config.yaml.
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
        # Standard OpenAI / OpenAI-compatible endpoint — openevolve reads
        # OPENAI_API_KEY and OPENAI_API_BASE from the environment.
        print(f"LLM provider: OpenAI compatible (model={config.llm.primary_model}, "
              f"api_base={config.llm.api_base})")

    run_dir = make_run_dir(task='mnist')
    artifacts_dir = run_dir / 'artifacts'
    set_artifacts_dir(artifacts_dir)

    hparams = {
        'initial_program': 'seed_program.py',
        'evaluator': 'evaluator.py',
        'config': 'config.yaml',
        'iterations': 70,
    }
    write_run_info(run_dir, hparams)
    print(f"Run directory: {run_dir}")
    print(f"Artifacts:     {artifacts_dir}")

    result = run_evolution(
        initial_program=hparams['initial_program'],
        evaluator=hparams['evaluator'],
        config=config,
        iterations=hparams['iterations'],
        output_dir=str(run_dir / 'openevolve'),
    )

    print("\nEvolution completed.")
    print(f"  Avg AUC:    {result.metrics.get('avg_auc', 0):.4f}")
    print(f"  Parameters: {result.metrics.get('params', 0):,}")

    best_model_path = str(run_dir / 'openevolve' / 'best' / 'best_program.py')
    if not os.path.exists(best_model_path):
        print(f"Warning: best program not found at {best_model_path}")
        sys.exit(0)

    print("\nFinal training on best model (20 epochs/dataset)...")
    from train import train_and_evaluate
    final = train_and_evaluate(
        best_model_path, epochs=20, device='cuda', verbose=True,
        use_cache=True, metrics_log_dir=str(artifacts_dir),
    )

    if 'error' not in final:
        print(f"\nFinal: avg AUC {final['avg_auc']:.4f}, params {final['params']:,}")
        for name, m in final.get('per_dataset', {}).items():
            print(f"  {name:18s} AUC {m['auc']:.4f}  Acc {m['accuracy']:.4f}")
        with open(run_dir / 'final_results.json', 'w') as f:
            json.dump(final, f, indent=2)
        print(f"\nSaved: {run_dir / 'final_results.json'}")
    else:
        print(f"\nFinal training failed: {final['error']}")
