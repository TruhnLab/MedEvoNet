#!/usr/bin/env bash
#SBATCH --account=YOUR_ACCOUNT          # <-- fill in
#SBATCH --partition=YOUR_PARTITION      # <-- fill in
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --job-name=autoresearch_mnist
#SBATCH --output=slurm_logs/autoresearch_%j.out
#SBATCH --error=slurm_logs/autoresearch_%j.err
#SBATCH --time=0-12:00:00
#SBATCH --signal=B:USR1@300   # SIGUSR1 to this script 5 min before walltime
#
# All-in-one launcher for the greedy agentic baseline. The SIGUSR1 trap chains
# 12 h jobs (resubmitting itself) until all TARGET experiments are done, so it
# survives short walltime windows. Claude Code credentials are read from
# ~/.claude (shared home; establish once with `claude` /login).
#
# Submit:                sbatch run_autoresearch.sbatch
# Quick end-to-end test: sbatch --export=ALL,AUTORESEARCH_EPOCHS=1,AUTORESEARCH_TARGET=2 run_autoresearch.sbatch
# Resume: just sbatch again -- the driver continues from results.tsv.

cd "$(dirname "$0")"
mkdir -p slurm_logs

export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"   # claude on PATH
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN                 # use /login session
export MEDMNIST_ROOT="${MEDMNIST_ROOT:-$HOME/.medmnist}"

TARGET="${AUTORESEARCH_TARGET:-70}"
attempts(){ awk 'END{print (NR>0?NR-1:0)}' results.tsv 2>/dev/null || echo 0; }
resubmit_if_needed(){
  local n; n=$(attempts)
  if [ "$n" -lt "$TARGET" ]; then
    echo "[sbatch] $n/$TARGET done -- submitting continuation job"; sbatch run_autoresearch.sbatch
  else
    echo "[sbatch] $n/$TARGET done -- target reached, no resubmit"
  fi
}
trap 'echo "[sbatch] walltime approaching (SIGUSR1)"; resubmit_if_needed; exit 0' USR1

echo "autoresearch MedMNIST baseline -- job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "target=$TARGET  epochs=${AUTORESEARCH_EPOCHS:-10}  claude=$(command -v claude || echo NOT-FOUND)"

bash run_autoresearch.sh "$TARGET" &
wait $!; rc=$?
echo "[sbatch] driver exited (rc=$rc). Completed: $(attempts)/$TARGET"
[ "$rc" -eq 0 ] && resubmit_if_needed || echo "[sbatch] non-zero exit -- NOT resubmitting; check run.log"
