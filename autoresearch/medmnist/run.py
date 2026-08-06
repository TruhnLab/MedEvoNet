#!/usr/bin/env python3
"""autoresearch MedMNIST baseline — FROZEN experiment runner.

DO NOT EDIT. Run via ``bash run.sh <tag>`` (which activates the env). It imports
``create_model`` from the editable ``train.py`` via the frozen pipeline in
``prepare.py``, trains+evaluates it identically to OpenEvolve, writes the
OpenEvolve-format artifacts (JSON + NPZ with bootstrap-ready probs/labels) and
log into a per-session run dir, prints a parseable RESULT block, and appends a
row to ``results.tsv`` (git-ignored; survives ``git reset`` on discards).

Objective: MAXIMIZE ``mean_val_auc`` (higher is better).
Plot exactly like OpenEvolve:
    python plot_combined_improvements.py --mnist-run <printed run_dir>
"""
import os
import sys
import time
import traceback
import importlib

import prepare

RESULTS_TSV = "results.tsv"
HEADER = ("timestamp\ttag\titeration\tuid\tmean_val_auc\tmean_test_auc\tparams\tstatus\t"
          "derma_val\tchest_val\toct_val\tpneumonia_val\tbreast_val\n")
_ORDER = ['dermamnist', 'chestmnist', 'octmnist', 'pneumoniamnist', 'breastmnist']


def _append_row(row):
    write_header = not os.path.exists(RESULTS_TSV)
    with open(RESULTS_TSV, "a") as f:
        if write_header:
            f.write(HEADER)
        f.write(row + "\n")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "exp"
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    import train
    importlib.reload(train)  # always pick up the latest edit to create_model

    try:
        m = prepare.run_experiment(verbose=True)
    except Exception:
        traceback.print_exc()
        _append_row(f"{ts}\t{tag}\t-\t-\t0.0\t0.0\t0\tCRASH\t0\t0\t0\t0\t0")
        print("\n=== RESULT ===")
        print("status=CRASH")
        print("mean_val_auc=0.0")
        sys.exit(1)

    pd = m["per_dataset"]
    vget = lambda k: f"{pd.get(k, {}).get('val_auc', 0.0):.4f}"
    _append_row(
        f"{ts}\t{tag}\t{m['iteration']}\t{m['uid']}\t{m['mean_val_auc']:.4f}\t"
        f"{m['mean_test_auc']:.4f}\t{m['params']}\tOK\t" +
        "\t".join(vget(k) for k in _ORDER)
    )

    print("\n=== RESULT ===")
    print(f"mean_val_auc={m['mean_val_auc']:.4f}")     # <-- objective (maximize)
    print(f"mean_test_auc={m['mean_test_auc']:.4f}")   # held-out, do NOT optimize on this
    print(f"params={m['params']}")
    print(f"iteration={m['iteration']}  uid={m['uid']}")
    print("per_dataset_val: " + " ".join(
        f"{k}={v['val_auc']:.4f}" for k, v in pd.items()))
    print(f"run_dir={m['run_dir']}")


if __name__ == "__main__":
    main()
