#!/usr/bin/env bash
#SBATCH --account=YOUR_ACCOUNT          # <-- fill in
#SBATCH --partition=YOUR_PARTITION      # <-- fill in
#SBATCH --cpus-per-task=16
#SBATCH --mem=480G
#SBATCH --gres=gpu:4
#SBATCH --job-name=autoresearch_histo
#SBATCH --output=slurm_logs/autoresearch_%j.out
#SBATCH --error=slurm_logs/autoresearch_%j.err
#SBATCH --time=0-12:00:00
#SBATCH --signal=B:USR1@300
#
# Greedy agentic baseline on the histopathology track (4-GPU DDP training per
# candidate). Point MEDEVONET_HISTO_FEATURES at your extracted UNI features
# first (see ../../histo/DATA.md). The SIGUSR1 trap chains 12 h jobs until all
# TARGET experiments are done. Credentials come from ~/.claude.
#
# Submit: sbatch run_autoresearch.sbatch
# Resume: sbatch again -- the driver continues from results.tsv.

cd "$(dirname "$0")"
mkdir -p slurm_logs

export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
: "${MEDEVONET_HISTO_FEATURES:?set MEDEVONET_HISTO_FEATURES to your UNI feature root (see ../../histo/DATA.md)}"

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

echo "autoresearch histo baseline -- job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "target=$TARGET  features=$MEDEVONET_HISTO_FEATURES  claude=$(command -v claude || echo NOT-FOUND)"

bash run_autoresearch.sh "$TARGET" &
wait $!; rc=$?
echo "[sbatch] driver exited (rc=$rc). Completed: $(attempts)/$TARGET"
[ "$rc" -eq 0 ] && resubmit_if_needed || echo "[sbatch] non-zero exit -- NOT resubmitting; check run.log"
