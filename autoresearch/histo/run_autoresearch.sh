#!/usr/bin/env bash
# Greedy agentic baseline (autoresearch-style) for the histopathology track.
#
# The LLM is the *mutation operator* (it proposes each MIL architecture from the
# full history); this plain-bash driver runs the training (no timeout) and does
# keep/discard, writing the same OpenEvolve-format artifacts as the evolutionary
# track. See ../medmnist/run_autoresearch.sh for the rationale.
#
# Prerequisites:
#   * pre-extracted UNI features reachable via MEDEVONET_HISTO_FEATURES
#     (see ../../histo/DATA.md);
#   * a claude.ai /login session (creds in ~/.claude), NOT an API key.
#
#   export MEDEVONET_HISTO_FEATURES=/path/to/features
#   nohup bash run_autoresearch.sh 70 > autoresearch_driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
TARGET=${1:-70}                                 # total experiments incl. the seed
unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN    # use the claude.ai /login session

# Isolated git history for keep/discard, so candidate mutations to train.py
# never touch the parent repository. Lives in ./.ar_git (git-ignored).
export GIT_DIR="$PWD/.ar_git" GIT_WORK_TREE="$PWD"
[ -d "$GIT_DIR" ] || git init -q
GIT="git -c user.name=autoresearch -c user.email=autoresearch@local"
SESS=autoresearch_session.log
log(){ echo "[autoresearch] $(date '+%F %T') $*"; }
attempts(){ awk 'END{print (NR>0?NR-1:0)}' results.tsv 2>/dev/null || echo 0; }
last_val(){ awk -F'\t' 'END{print ($5==""?0:$5)}' results.tsv 2>/dev/null || echo 0; }
last_status(){ awk -F'\t' 'END{print $8}' results.tsv 2>/dev/null || echo NONE; }
best_val(){ awk -F'\t' 'NR>1 && $8=="OK"{if($5>m)m=$5} END{print m+0}' results.tsv 2>/dev/null || echo 0; }
gt(){ awk -v a="$1" -v b="$2" 'BEGIN{exit !(a>b)}'; }

log "checking Claude Code auth ..."
pre=$(claude -p "reply with the single word READY" --dangerously-skip-permissions < /dev/null 2>&1 | head -30)
if echo "$pre" | grep -qiE "invalid api key|fix external api key|not authenticated|please run .*login|unauthorized|401"; then
  log "AUTH FAILED:"; echo "$pre" | sed 's/^/    /'
  log "Fix: unset ANTHROPIC_API_KEY and run 'claude' once to /login."
  exit 1
fi
log "auth OK."

$GIT add -A train.py 2>/dev/null || true
$GIT commit -q -m "autoresearch: seed train.py" 2>/dev/null || true

stall=0
while [ "$(attempts)" -lt "$TARGET" ]; do
  before=$(attempts)
  idx=$before
  best=$(best_val)

  if [ "$idx" -eq 0 ]; then
    log "experiment 0: SEED (no mutation)"
    tag=seed
  else
    tag="exp${idx}"
    errnote=""
    if [ "$(last_status)" = "CRASH" ] && [ -f run.log ]; then
      errnote="The PREVIOUS attempt CRASHED. Tail of its log:
$(tail -n 25 run.log)
Diagnose and fix the cause in this edit."
    fi
    log "experiment $idx: asking the LLM to mutate the MIL model (best so far=$best) ..."
    prompt="You are the mutation operator in a neural-architecture search over three histopathology cohorts (TCGA-BRCA, TCGA-NSCLC, CPTAC-NSCLC). Each model aggregates a variable-length bag of frozen UNI patch embeddings into a slide-level prediction. Objective: maximize mean validation AUC. Current best mean_val_auc=$best.

Edit ONLY the model definition in train.py, between the '# === EVOLVE-BLOCK START ===' and '# === EVOLVE-BLOCK END ===' markers. Keep a module-level create_model() returning an nn.Module whose forward is forward(self, x, mask=None) -> [B, 2], where x is [B, num_patches, 1024] UNI embeddings and mask is [B, num_patches] (True = real patch). num_patches varies from ~200 to ~46000, so full pairwise self-attention is O(N^2) and can exceed GPU memory -- prefer linear / sub-quadratic aggregation (gated attention pooling, Perceiver-style latent cross-attention, top-k patch selection, Nystrom/ISAB). The current train.py already contains the best architecture so far; make exactly ONE focused, well-motivated change to try to beat it. Use only torch -- add NO new dependencies. Edit the file in place now with your editing tools; do NOT run anything and do NOT background tasks; then reply with a one-line description of the change.
${errnote}

Experiment history so far (results.tsv):
$( [ -f results.tsv ] && cat results.tsv || echo 'none yet' )

Current train.py:
$(cat train.py)"
    echo "===== mutation for experiment $idx @ $(date) =====" >> "$SESS"
    claude -p "$prompt" --dangerously-skip-permissions < /dev/null >> "$SESS" 2>&1 \
      || log "warn: claude mutation call returned nonzero (continuing)"
  fi

  log "experiment $idx: training (long step, no timeout) ..."
  bash run.sh "$tag" > run.log 2>&1 || true

  val=$(last_val); st=$(last_status)
  log "experiment $idx: status=$st mean_val_auc=$val (best=$best)"
  if [ "$st" = "OK" ] && gt "$val" "$best"; then
    $GIT add -A train.py; $GIT commit -q -m "autoresearch $tag: KEEP val=$val" || true
    log "experiment $idx: KEEP -- new best $val"
  else
    $GIT checkout -- train.py 2>/dev/null || true
    log "experiment $idx: DISCARD -- reverted train.py to best"
  fi

  if [ "$(attempts)" -le "$before" ]; then
    stall=$((stall+1))
    log "warn: no results.tsv row written (stall $stall/3)"
    [ "$stall" -ge 3 ] && { log "stopping: 3 consecutive runs produced no result -- check run.log"; exit 1; }
  else
    stall=0
  fi
done

log "DONE -- $(attempts) experiments completed. Best mean_val_auc=$(best_val)"
