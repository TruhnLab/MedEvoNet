# autoresearch — greedy agentic baseline

A second, deliberately simpler realization of LLM-guided code-level design,
used in the paper as a head-to-head comparison against the evolutionary search.
Instead of a MAP-Elites population, it is a **greedy single-thread keep/discard
loop**: at each step a code agent (Claude Code) proposes one edit to the model,
the candidate is trained, and the edit is kept only if it beats the current
best — otherwise it is reverted.

Both baselines are scored **identically**: each candidate is trained and
evaluated by the *same* frozen trainer as the evolutionary track
(`../train.py` for MedMNIST, `../histo/train.py` for histopathology) and writes
the same OpenEvolve-format artifacts (per-iteration metrics JSON + raw
prediction NPZ), so the two can be compared and plotted with no code changes.

```
autoresearch/
├── medmnist/          # MedMNIST track
└── histo/             # histopathology track (MIL on UNI features)
    ├── train.py             # the ONLY file the search edits (EVOLVE-BLOCK seed)
    ├── prepare.py           # frozen: snapshots train.py, delegates to the repo trainer
    ├── run.py, run.sh       # frozen: run one experiment, append results.tsv
    ├── run_autoresearch.sh  # the driver — Claude keep/discard loop
    └── run_autoresearch.sbatch
```

## Why a driver (and not one agent session)

Each candidate trains for minutes to hours, but Claude Code's Bash tool is
capped at ~10 minutes and tends to background long commands then end its turn,
which kills training. So the LLM is used **only as the mutation operator** — it
edits `create_model()` in `train.py` between the `# === EVOLVE-BLOCK START ===`
/ `# === EVOLVE-BLOCK END ===` markers — while the plain-bash driver runs the
(long) training and does keep/discard. Reliable, still LLM-guided.

Keep/discard is tracked in a **private git history** under `.ar_git/` (created
automatically), so candidate mutations never touch this repository's own git.

## Authentication

The driver uses the **claude.ai `/login` session** (credentials in `~/.claude`),
not an API key. Establish it once (`claude`, then `/login`); the driver
`unset`s `ANTHROPIC_API_KEY` so the session is used. See the Claude Code docs
for headless usage.

## Run it

MedMNIST:

```bash
cd autoresearch/medmnist
nohup bash run_autoresearch.sh 70 > autoresearch_driver.log 2>&1 &
tail -f run.log            # current experiment
column -t results.tsv     # trajectory (one row per experiment)
```

Histopathology (needs UNI features — see [`../histo/DATA.md`](../histo/DATA.md)):

```bash
export MEDEVONET_HISTO_FEATURES=/path/to/features
cd autoresearch/histo
nohup bash run_autoresearch.sh 70 > autoresearch_driver.log 2>&1 &
```

On a cluster, submit `run_autoresearch.sbatch` instead (fill in the
`--account` / `--partition` placeholders first); it chains 12 h jobs via a
pre-walltime `SIGUSR1` until all experiments are done, resuming from
`results.tsv`.

## Caveat (as stated in the paper)

autoresearch is driven by Claude while the evolutionary track uses GPT-5, so the
comparison confounds the search strategy with the underlying language model and
should be read as a comparison of two complete systems, not of search
strategies in isolation.
