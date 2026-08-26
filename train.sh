#!/bin/bash
# Full training + evaluation pipeline: UTrustDABSA (self-training + MC-dropout)
# + 2 baselines (SemEval-2014, UEHmultitask), swept across 3 backbones
# (PhoBERT/ViSoBERT/BamiBERT). This is the exact command sequence run on the
# rented GPU server to produce the results in outputs_from_server/.
#
# --max-length/--batch-size per backbone are NOT arbitrary: chosen from each
# backbone's real max_position_embeddings (HF config.json) plus the actual
# gold/unlabeled token-length distribution (see models/README.md). PhoBERT is
# hard-capped at 256 by its own architecture (max_position_embeddings=258).
# ViSoBERT/BamiBERT could go higher (514/2050) but 512 already covers ~all
# real content -- going further only adds O(seq_len^2) attention cost for a
# vanishingly rare long tail. batch-size is halved (64->32) at max_length=512
# to keep VRAM usage comparable (RTX 5060 Ti, 16GB) given bf16 autocast.
#
# Usage:
#   bash src/train.sh                          # all 3 backbones, in order
#   bash src/train.sh phobert                  # just one backbone
#   GEMINI_API_KEY=... bash src/train.sh llm-zeroshot   # baseline 3, separate phase (see below)
#
# Override PY/ROOT for a non-default python/working dir, e.g. on the rented server:
#   PY=/venv/py13/bin/python3 ROOT=/workspace/ueh_absa/src bash src/train.sh
#
# UTrustDABSA's self-training loop runs until real convergence, not a fixed
# round count: --self-training-rounds defaults to 15 (just a safety cap) and
# --self-training-patience defaults to 2 (stop only after 2 CONSECUTIVE
# rounds with no val improvement -- val is 314 rows, so a single flat round
# can be noise). Each round re-scores the FULL unlabeled_pool with the
# latest model (Noisy-Student-style), so a row rejected in an early round
# can still pass later as the model improves -- coverage keeps growing round
# to round, it doesn't get stuck at whatever a weak early round accepted.
#
# Known quirk: on the rented GPU (no ECC memory) an `evaluate` step has
# transiently crashed twice after 1+ hour of sustained 99-100% GPU load, with
# a CUDA "vectorized_gather_kernel index out of bounds" assertion. Confirmed
# both times (via CUDA_LAUNCH_BLOCKING=1 repro) to be a driver/hardware
# glitch, not a code bug -- the checkpoint is unaffected, only the evaluate
# process dies. If it recurs, just re-run the same `evaluate`/`baseline ...
# evaluate` command by hand; no code change needed.
set -uo pipefail

PY="${PY:-python3}"
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
mkdir -p logs outputs checkpoints

log() { echo "[$(date +%H:%M:%S)] $*"; }

# run_backbone <name> <hf_model_id> <max_length> <batch_size> [epochs]
# epochs (default 3, matching cli_args.py) applies uniformly to --epochs
# (gold-only round) AND --self-training-epochs (every self-training round
# gets the same count -- no principled reason found for round-to-round
# variation) AND both baselines' single training pass, so all 3 models get
# an equal training budget for a fair comparison. UTrustDABSA's train also
# gets --epoch-patience 2: PhoBERT's gold-only round was still improving at
# a fixed epochs=5 (val macro climbing every epoch, never plateaued), which
# in turn meant 0/57633 unlabeled rows ever passed the self-training
# confidence filter (MC-dropout variance stayed high on an under-converged
# model, not a tau-threshold problem -- confirmed by tau relaxing 0.5->0.35
# with still 0 rows). epochs=10 gives more room to actually converge;
# --epoch-patience 2 stops a phase once it genuinely plateaus instead of
# always burning the full 10 epochs on phases that converge sooner.
run_backbone() {
  local NAME="$1" MODEL_ID="$2" MAXLEN="$3" BATCH="$4" EPOCHS="${5:-3}"

  log "=== Backbone: $NAME ($MODEL_ID) max_length=$MAXLEN batch_size=$BATCH epochs=$EPOCHS ==="

  log "-- UTrustDABSA: train (self-training + MC-dropout) --"
  $PY main.py cold_start train --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --epoch-patience 2 \
    --self-training --self-training-epochs "$EPOCHS" --tau-thresh 0.5 \
    --mc-dropout-passes 5 --uncertainty-thresh 0.1 \
    --checkpoint-dir "checkpoints/joint_${NAME}" \
    > "logs/joint_${NAME}_train.log" 2>&1
  log "-- UTrustDABSA: evaluate --"
  $PY main.py cold_start evaluate --checkpoint "checkpoints/joint_${NAME}/best.pt" \
    --max-length "$MAXLEN" \
    --output-dir "outputs/joint_${NAME}" \
    >> "logs/joint_${NAME}_train.log" 2>&1
  log "joint_${NAME}: $(cat "outputs/joint_${NAME}/evaluate.json" 2>/dev/null | tr -d '\n')"

  log "-- SemEval-2014: train-ate --"
  $PY main.py cold_start baseline semeval train-ate --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --checkpoint-dir "checkpoints/semeval_${NAME}" \
    > "logs/semeval_${NAME}_train.log" 2>&1
  log "-- SemEval-2014: train-classifier --"
  $PY main.py cold_start baseline semeval train-classifier --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --checkpoint-dir "checkpoints/semeval_${NAME}" \
    >> "logs/semeval_${NAME}_train.log" 2>&1
  log "-- SemEval-2014: evaluate --"
  $PY main.py cold_start baseline semeval evaluate --max-length "$MAXLEN" --checkpoint-dir "checkpoints/semeval_${NAME}" \
    --output-dir "outputs/semeval_${NAME}" \
    >> "logs/semeval_${NAME}_train.log" 2>&1
  log "semeval_${NAME}: $(cat "outputs/semeval_${NAME}/evaluate.json" 2>/dev/null | tr -d '\n')"

  log "-- UEHmultitask: train --"
  $PY main.py cold_start baseline ueh-multitask train --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --checkpoint-dir "checkpoints/uehmt_${NAME}" \
    > "logs/uehmt_${NAME}_train.log" 2>&1
  log "-- UEHmultitask: evaluate --"
  $PY main.py cold_start baseline ueh-multitask evaluate --max-length "$MAXLEN" --checkpoint-dir "checkpoints/uehmt_${NAME}" \
    --output-dir "outputs/uehmt_${NAME}" \
    >> "logs/uehmt_${NAME}_train.log" 2>&1
  log "uehmt_${NAME}: $(cat "outputs/uehmt_${NAME}/evaluate.json" 2>/dev/null | tr -d '\n')"

  log "=== Backbone $NAME complete ==="
}

# run_llm_zeroshot -- baseline 3, via the Gemini API by default (see
# models/baselines/llm_zeroshot.py's module docstring for the --local
# alternative and why a 31B Ollama model wasn't practical on this GPU).
# --api-key is required and never hardcoded here -- GEMINI_API_KEY must be
# set in the environment before calling this. gemini-3.5-flash-lite's free
# tier is 15 RPM / 500 RPD -- enough for one 314-row run in a single day;
# check Google AI Studio's quota page before picking a different --model,
# some are as low as 20 RPD. Pass LOCAL=1 (and OLLAMA_MODEL) to use --local
# instead, e.g. `LOCAL=1 OLLAMA_MODEL=qwen3:8b bash src/train.sh llm-zeroshot`.
run_llm_zeroshot() {
  log "=== LLM zero-shot baseline ==="
  if [ "${LOCAL:-}" = "1" ]; then
    : "${OLLAMA_MODEL:?Set OLLAMA_MODEL before calling run_llm_zeroshot with LOCAL=1}"
    $PY main.py cold_start baseline llm-zeroshot --local --model "$OLLAMA_MODEL" \
      --output-dir outputs/baseline_llm_zeroshot \
      > logs/llm_zeroshot.log 2>&1
  else
    : "${GEMINI_API_KEY:?Set GEMINI_API_KEY before calling run_llm_zeroshot (or LOCAL=1 OLLAMA_MODEL=... for local)}"
    $PY main.py cold_start baseline llm-zeroshot --model gemini-3.5-flash-lite --api-key "$GEMINI_API_KEY" \
      --output-dir outputs/baseline_llm_zeroshot \
      > logs/llm_zeroshot.log 2>&1
  fi
  log "llm_zeroshot: $(cat outputs/baseline_llm_zeroshot/evaluate.json 2>/dev/null | tr -d '\n')"
  log "=== LLM zero-shot baseline complete ==="
}

BACKBONES=(
  "phobert vinai/phobert-base 256 64 10"
  "visobert uitnlp/visobert 512 32 10"
  "bamibert Qualcomm-AI-Research/BamiBERT 512 32 10"
)

TARGET="${1:-}"

if [ "$TARGET" = "llm-zeroshot" ]; then
  run_llm_zeroshot
  exit 0
fi

for spec in "${BACKBONES[@]}"; do
  read -r NAME MODEL_ID MAXLEN BATCH EPOCHS <<< "$spec"
  if [ -z "$TARGET" ] || [ "$TARGET" = "$NAME" ]; then
    run_backbone "$NAME" "$MODEL_ID" "$MAXLEN" "$BATCH" "$EPOCHS"
  fi
done
