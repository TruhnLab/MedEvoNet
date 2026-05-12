"""
Run management helpers.

Goal: every evolution launch goes into its own immutable directory under
`runs/<task>/<timestamp>_<jobid>/`. A `runs/<task>/latest` symlink points to
the most recent run for convenience. Old runs are never overwritten.

Environment variable `OPENEVOLVE_ARTIFACTS_DIR` is set by run_evolution*.py
so evaluators/training scripts can locate the per-iteration artifacts dir
without plumbing it through every function signature.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


ARTIFACTS_ENV = 'OPENEVOLVE_ARTIFACTS_DIR'


def git_sha(repo_dir: Optional[str] = None) -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=repo_dir or os.getcwd(),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty = subprocess.call(
            ['git', 'diff-index', '--quiet', 'HEAD', '--'],
            cwd=repo_dir or os.getcwd(),
            stderr=subprocess.DEVNULL,
        )
        return f"{out}{'-dirty' if dirty else ''}"
    except Exception:
        return 'unknown'


def slurm_job_id() -> str:
    return os.environ.get('SLURM_JOB_ID', f'pid{os.getpid()}')


def make_run_dir(task: str, base: str = 'runs', tag: str = '') -> Path:
    """Create a unique `runs/<task>/<timestamp>_<jobid>[_<tag>]/` directory,
    update `runs/<task>/latest` symlink, and return the Path.
    Subdirs created: artifacts/, logs/, openevolve/ (for OpenEvolve's own
    best/checkpoints/logs)."""
    ts = time.strftime('%Y%m%d_%H%M%S')
    parts = [ts, slurm_job_id()]
    if tag:
        parts.append(tag)
    run_dir = Path(base) / task / '_'.join(parts)
    (run_dir / 'artifacts').mkdir(parents=True, exist_ok=False)
    (run_dir / 'logs').mkdir(parents=True, exist_ok=True)
    (run_dir / 'openevolve').mkdir(parents=True, exist_ok=True)

    latest = run_dir.parent / 'latest'
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir.name)
    except OSError:
        pass  # symlinks not supported here; harmless
    return run_dir


def write_run_info(run_dir: Path, hparams: dict, extra: Optional[dict] = None) -> Path:
    info = {
        'task': run_dir.parent.name,
        'run_dir': str(run_dir.resolve()),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'git_sha': git_sha(),
        'host': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_gpus': os.environ.get('SLURM_GPUS_ON_NODE'),
        'python': sys.version.split()[0],
        'argv': sys.argv,
        'hparams': hparams,
    }
    if extra:
        info.update(extra)
    path = run_dir / 'run_info.json'
    with open(path, 'w') as f:
        json.dump(info, f, indent=2)
    return path


def get_artifacts_dir() -> Optional[Path]:
    """Return the active per-iteration artifacts dir, or None if not set.
    Evaluators/training scripts use this to decide where to persist
    per-program metrics JSON and prediction bundles."""
    p = os.environ.get(ARTIFACTS_ENV)
    return Path(p) if p else None


def set_artifacts_dir(path: Path) -> None:
    os.environ[ARTIFACTS_ENV] = str(path)
